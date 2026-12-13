# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# Shared B-Line UI library: Prometheus text parser, rolling MetricsTracker,
# Intel "xe" hwmon reader, /ui/api/status payload builder, UI HTML loader, and
# the GET /ui security headers from the B-Line UX spec (section 2.4).
#
# Python stdlib only. Works under `python3 -I` (isolated mode): consumers load
# this file with importlib.util.spec_from_file_location rooted at
# os.path.dirname(os.path.abspath(__file__)) -- see load_sibling(), which does
# exactly that for repo-local siblings.
#
# Parity references (same repo, branch ux-2):
#   * parse_prometheus  <-> tools/launch/proc.cpp:331-348 (parse_metrics)
#   * MetricsTracker    <-> tools/launch/app.cpp:455-466 (counter-reset + rolling rate + peak)
#   * read_gpu_hwmon    <-> tools/launch/gpu.cpp:32-76 (read_gpus) + gpu.cpp:78-81 (power_between)
#
# API:
#   parse_prometheus(text) -> dict[str, float]
#   MetricsTracker: update(copy_id, metrics, now), decode_tps(copy_id),
#                   peak_tps(copy_id), total_decode_tps(),
#                   gpu_power(card, energy_uj, now)
#   power_between(energy0_uj, energy1_uj, seconds) -> float  (-1.0 = invalid)
#   read_gpu_hwmon(sysfs_root="/sys", tracker=None, now=None) -> list[dict]
#   scrape_copy_metrics(host, port, timeout=1.5) -> tuple[bool, dict]
#   build_status_payload(mode, api_base, key_file_path, copies, waiting,
#                        tracker=None, sysfs_root="/sys") -> dict
#   load_ui_html(path) -> bytes
#   load_sibling(module_name) -> module | None
#   UI_SECURITY_HEADERS  (exact CSP from section 2.4)

import collections
import http.client
import importlib.util
import math
import os
import re
import sys
import time

__all__ = [
    "parse_prometheus",
    "MetricsTracker",
    "power_between",
    "read_gpu_hwmon",
    "scrape_copy_metrics",
    "build_status_payload",
    "load_ui_html",
    "load_sibling",
    "UI_SECURITY_HEADERS",
    "CSP",
    "WINDOW_S",
    "GENERATION_METRIC",
]

# --- section 2.4: GET /ui static shell headers (exact strings from the spec) ---
CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
)
UI_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": CSP,
}

# 6 s sliding window (parent spec: "6 s sliding window of (monotonic_ts,
# generation_tokens_total) per backend").
WINDOW_S = 6.0

# The counter the decode rate is computed from (src/server/server.cpp emits it).
GENERATION_METRIC = "vllm:generation_tokens_total"
PROMPT_METRIC = "vllm:prompt_tokens_total"

# C strtod()-style numeric prefix: optional sign, inf/nan words, or a decimal
# significand with optional exponent. Matching at position 0 mirrors strtod's
# "parse the longest numeric prefix, reject if none" contract. C strtod skips
# leading isspace() characters first; _strtod_prefix() does that with _C_WS
# before matching. Hex floats (0x1p3) are intentionally unsupported: Prometheus
# exposition never emits them.
_NUM_RE = re.compile(
    r"[-+]?(?:inf(?:inity)?|nan|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)

# The characters C isspace() accepts and strtod() skips before parsing; kept
# ASCII-only so a Unicode space is NOT treated as skippable (C locale).
_C_WS = " \t\n\v\f\r"


def _strtod_prefix(token):
    """Parse a C strtod()-style numeric prefix of `token`.

    Returns the float value, or None when nothing numeric parses (leading
    garbage). Mirrors proc.cpp:343-344: strtod("42abc") -> 42.0 accepted,
    strtod("abc") -> e == start -> rejected. Leading C whitespace is skipped
    first, exactly as C strtod does, so " \t42" -> 42.0 and a whitespace-only
    token is rejected (gpu.cpp:24 rejects an empty line the same way).
    """
    m = _NUM_RE.match(token.lstrip(_C_WS))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def parse_prometheus(text):
    """Parse Prometheus text exposition into {metric_name: summed_value}.

    Exact parity with tools/launch/proc.cpp:331-348:
      * empty lines and lines starting with '#' (HELP/TYPE) are skipped;
      * the metric name is everything up to the first '{' or space;
      * the value is the numeric prefix of the text after the LAST space on
        the line -- so label sets containing spaces inside quoted values still
        parse; a line with no space, or whose last space sits inside the name
        region, is skipped;
      * label variants of the same metric name are summed.
    """
    out = {}
    if text is None:
        return out
    for line in text.split("\n"):
        if not line or line[0] == "#":
            continue
        end = 0
        n = len(line)
        while end < n and line[end] != "{" and line[end] != " ":
            end += 1
        name = line[:end]
        v = line.rfind(" ")
        if v == -1 or v < end:
            continue
        x = _strtod_prefix(line[v + 1:])
        if x is None:
            continue
        out[name] = out.get(name, 0.0) + x
    return out


def power_between(energy0_uj, energy1_uj, seconds):
    """Watts between two energy counters (uJ) over `seconds`.

    Parity with power_between() in tools/launch/gpu.cpp: non-positive elapsed
    time or a decreasing counter -> -1.0 (the sentinel; the payload maps it to
    null).
    """
    if seconds <= 0.0 or energy1_uj < energy0_uj:
        return -1.0
    return float(energy1_uj - energy0_uj) / 1e6 / seconds


class MetricsTracker:
    """Rolling decode-rate tracker for router copies + per-GPU-card energy.

    One 6 s sliding window of (monotonic_ts, generation_tokens_total) per
    backend id. Timestamps are injected by the caller -- no sleeps anywhere.

    * Counter-reset parity with tools/launch/app.cpp:455-466: when the incoming
      generation_tokens_total is lower than the last recorded sample, the
      backend restarted its counter and the window is cleared.
    * Window trim: samples older than window_s relative to the newest injected
      timestamp are dropped, so a fully expired window yields 0.0 -- the strict
      reading of the spec's "6 s sliding window ... window expiry -> 0".
      (app.cpp keeps its last two samples instead; that is the one intentional
      divergence here, called out because the acceptance criterion demands it.)
    """

    def __init__(self, window_s=WINDOW_S):
        self.window_s = float(window_s)
        self._samples = {}  # copy_id -> deque[(ts, generation_tokens_total, prompt_tokens_total)]
        self._tps = {}      # copy_id -> last computed decode rate
        self._prompt_tps = {}  # copy_id -> last computed prefill rate
        self._peak = {}     # copy_id -> max decode rate ever seen
        self._prompt_peak = {}  # copy_id -> max prefill rate ever seen
        # Session stats over positive-rate samples only, so the averages/min/max
        # stay meaningful while idle (the windowed rates themselves decay to 0).
        self._decode_sum = {}   # copy_id -> sum of positive decode rates sampled
        self._decode_n = {}     # copy_id -> count of positive decode samples
        self._decode_min = {}   # copy_id -> min positive decode rate sampled
        self._prompt_sum = {}   # copy_id -> sum of positive prefill rates sampled
        self._prompt_n = {}     # copy_id -> count of positive prefill samples
        self._prompt_min = {}   # copy_id -> min positive prefill rate sampled
        self._energy = {}   # card -> (ts, energy_uj)

    def update(self, copy_id, metrics, now):
        """Record one scrape for `copy_id` at monotonic timestamp `now`.

        Returns the decode_tps computed from the window after this sample
        (the prefill rate from the same window is available via prompt_tps(),
        computed over vllm:prompt_tokens_total).
        """
        gen = float(metrics.get(GENERATION_METRIC, 0.0)) if metrics else 0.0
        prompt = float(metrics.get(PROMPT_METRIC, 0.0)) if metrics else 0.0
        now = float(now)
        dq = self._samples.setdefault(copy_id, collections.deque())
        if dq and (gen < dq[-1][1] or prompt < dq[-1][2]):
            dq.clear()  # the backend restarted: its counters began again (app.cpp:458)
        dq.append((now, gen, prompt))
        while len(dq) > 1 and now - dq[0][0] > self.window_s:
            dq.popleft()
        tps = 0.0
        prompt_tps = 0.0
        if len(dq) > 1:
            dt = dq[-1][0] - dq[0][0]
            if dt > 0.0:
                tps = (dq[-1][1] - dq[0][1]) / dt
                prompt_tps = (dq[-1][2] - dq[0][2]) / dt
        self._tps[copy_id] = tps
        self._prompt_tps[copy_id] = prompt_tps
        self._peak[copy_id] = max(self._peak.get(copy_id, 0.0), tps)
        self._prompt_peak[copy_id] = max(self._prompt_peak.get(copy_id, 0.0), prompt_tps)
        if tps > 0.0:
            self._decode_sum[copy_id] = self._decode_sum.get(copy_id, 0.0) + tps
            self._decode_n[copy_id] = self._decode_n.get(copy_id, 0) + 1
            self._decode_min[copy_id] = min(self._decode_min.get(copy_id, tps), tps)
        if prompt_tps > 0.0:
            self._prompt_sum[copy_id] = self._prompt_sum.get(copy_id, 0.0) + prompt_tps
            self._prompt_n[copy_id] = self._prompt_n.get(copy_id, 0) + 1
            self._prompt_min[copy_id] = min(self._prompt_min.get(copy_id, prompt_tps), prompt_tps)
        return tps

    def decode_tps(self, copy_id):
        """Last computed decode tokens/s for `copy_id` (0.0 if never updated)."""
        return self._tps.get(copy_id, 0.0)

    def peak_tps(self, copy_id):
        """Highest decode tokens/s ever seen for `copy_id`."""
        return self._peak.get(copy_id, 0.0)

    def total_decode_tps(self):
        """Sum of the last computed decode rates across all backends."""
        return sum(self._tps.values())

    def prompt_tps(self, copy_id):
        """Last computed prefill (prompt-processing) tokens/s for `copy_id`."""
        return self._prompt_tps.get(copy_id, 0.0)

    def peak_prompt_tps(self, copy_id):
        """Highest prefill tokens/s ever seen for `copy_id`."""
        return self._prompt_peak.get(copy_id, 0.0)

    def total_prompt_tps(self):
        """Sum of the last computed prefill rates across all backends."""
        return sum(self._prompt_tps.values())

    def decode_avg(self, copy_id):
        """Mean of positive decode-rate samples for `copy_id`, or None if none yet."""
        n = self._decode_n.get(copy_id, 0)
        return self._decode_sum[copy_id] / n if n else None

    def decode_min(self, copy_id):
        """Minimum positive decode rate sampled for `copy_id`, or None if none yet."""
        return self._decode_min.get(copy_id)

    def decode_max(self, copy_id):
        """Maximum decode rate sampled for `copy_id`, or None if none yet."""
        return self._peak.get(copy_id, 0.0) if self._decode_n.get(copy_id, 0) else None

    def prompt_avg(self, copy_id):
        """Mean of positive prefill-rate samples for `copy_id`, or None if none yet."""
        n = self._prompt_n.get(copy_id, 0)
        return self._prompt_sum[copy_id] / n if n else None

    def prompt_min(self, copy_id):
        """Minimum positive prefill rate sampled for `copy_id`, or None if none yet."""
        return self._prompt_min.get(copy_id)

    def prompt_max(self, copy_id):
        """Maximum prefill rate sampled for `copy_id`, or None if none yet."""
        return self._prompt_peak.get(copy_id, 0.0) if self._prompt_n.get(copy_id, 0) else None

    def total_decode_avg(self):
        """Sum of per-copy decode averages (None when no copy has a positive sample)."""
        vals = [self.decode_avg(c) for c in self._decode_n]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None

    def total_decode_min(self):
        """Minimum per-copy decode minimum across copies (None when no data)."""
        vals = [self._decode_min[c] for c in self._decode_n if c in self._decode_min]
        return min(vals) if vals else None

    def total_decode_max(self):
        """Maximum per-copy decode maximum across copies (None when no data)."""
        vals = [self.decode_max(c) for c in self._decode_n]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def total_prompt_avg(self):
        """Sum of per-copy prefill averages (None when no copy has a positive sample)."""
        vals = [self.prompt_avg(c) for c in self._prompt_n]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None

    def total_prompt_min(self):
        """Minimum per-copy prefill minimum across copies (None when no data)."""
        vals = [self._prompt_min[c] for c in self._prompt_n if c in self._prompt_min]
        return min(vals) if vals else None

    def total_prompt_max(self):
        """Maximum per-copy prefill maximum across copies (None when no data)."""
        vals = [self.prompt_max(c) for c in self._prompt_n]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def gpu_power(self, card, energy_uj, now):
        """Feed one energy_uj sample for GPU `card` at monotonic `now`.

        Returns live watts, or None when no delta can be computed yet (first
        poll for that card, or power_between()'s invalid-interval sentinel).
        """
        prev = self._energy.get(card)
        self._energy[card] = (float(now), int(energy_uj))
        if prev is None:
            return None
        w = power_between(prev[1], int(energy_uj), float(now) - prev[0])
        return None if w < 0.0 else w


def _read_line(dirname, filename):
    """First line of a sysfs file, trailing whitespace trimmed (parity with
    read_line() in tools/launch/gpu.cpp); None when the file is unreadable."""
    try:
        with open(os.path.join(dirname, filename), "r", encoding="utf-8",
                  errors="replace") as f:
            line = f.readline()
    except OSError:
        return None
    return line.rstrip("\r\n ")


def _read_num(dirname, filename):
    """Numeric value of a sysfs file with strtod() prefix semantics (parity
    with read_num() in tools/launch/gpu.cpp); None when unreadable, empty, or
    leading garbage."""
    s = _read_line(dirname, filename)
    if not s:
        return None
    return _strtod_prefix(s)


def read_gpu_hwmon(sysfs_root="/sys", tracker=None, now=None):
    """Scan <sysfs_root>/class/drm/card*/device/hwmon/hwmon* for Intel 'xe'
    GPU sensors. Parity with read_gpus() in tools/launch/gpu.cpp:32-76.

    * only `card<digits>` entries are considered (renderD*, card0-DP-1, and a
      bare "card" are skipped, exactly like the C++ card-name filter);
    * the hwmon `name` file must read exactly "xe" -- non-xe sensors (i915,
      coretemp, ...) are skipped;
    * the FIRST matching hwmon per card wins (break, like gpu.cpp);
    * bdf is basename(realpath(<card>/device)) -- the symlink target on real
      sysfs ("" if realpath fails);
    * temp*_label "pkg"/"vram" -> temp*_input / 1000.0; power1_cap / 1e6;
      fan1_input -> int; energy*_label == "card" (i = 1..4) -> energy*_input;
    * when `tracker` is a MetricsTracker and the card exposes a card-energy
      counter, live power_w comes from the tracker's previous
      (energy_uj, monotonic_ts) for that card -- the first poll yields None;
    * returns [] cleanly when any path is missing or unreadable.
    """
    gpus = []
    if now is None:
        now = time.monotonic()
    now = float(now)
    drm_root = os.path.join(sysfs_root, "class", "drm")
    try:
        names = sorted(os.listdir(drm_root))
    except OSError:
        return []
    for name in names:
        # gpu.cpp filter: name.size() >= 5, starts with "card", and every char
        # from index 4 on is an ASCII digit.
        if not name.startswith("card") or len(name) < 5:
            continue
        suffix = name[4:]
        if not suffix or any(c not in "0123456789" for c in suffix):
            continue
        card = int(suffix)
        dev = os.path.join(drm_root, name, "device")
        hwmon_root = os.path.join(dev, "hwmon")
        try:
            hwmon_names = sorted(os.listdir(hwmon_root))
        except OSError:
            continue
        for hwmon_name in hwmon_names:
            hw = os.path.join(hwmon_root, hwmon_name)
            if _read_line(hw, "name") != "xe":
                continue
            try:
                bdf = os.path.basename(os.path.realpath(dev))
            except OSError:
                bdf = ""
            cap = _read_num(hw, "power1_cap")
            fan = _read_num(hw, "fan1_input")
            temp_pkg = None
            temp_vram = None
            try:
                hw_files = sorted(os.listdir(hw))
            except OSError:
                hw_files = []
            for fn in hw_files:
                # gpu.cpp: prefix "temp", size >= 7, suffix "_label".
                if not fn.startswith("temp") or len(fn) < 7 or not fn.endswith("_label"):
                    continue
                label = _read_line(hw, fn)
                if label not in ("pkg", "vram"):
                    continue
                v = _read_num(hw, fn[:-len("_label")] + "_input")
                if v is None:
                    continue
                if label == "pkg":
                    temp_pkg = v / 1000.0
                else:
                    temp_vram = v / 1000.0
            energy_uj = None
            for i in range(1, 5):  # energy1..energy4, like gpu.cpp
                if _read_line(hw, "energy%d_label" % i) != "card":
                    continue
                v = _read_num(hw, "energy%d_input" % i)
                if v is not None and v >= 0:
                    energy_uj = int(v)
                break
            power_w = None
            if tracker is not None and energy_uj is not None:
                power_w = tracker.gpu_power(card, energy_uj, now)
            gpus.append({
                "card": card,
                "bdf": bdf,
                "temp_pkg_c": temp_pkg,
                "temp_vram_c": temp_vram,
                "power_w": power_w,
                "cap_w": cap / 1e6 if cap is not None else None,
                "fan_rpm": int(fan) if fan is not None else None,
            })
            break  # first matching hwmon per card wins (gpu.cpp)
    gpus.sort(key=lambda g: g["card"])
    return gpus


def scrape_copy_metrics(host, port, timeout=1.5):
    """GET http://host:port/metrics via http.client.

    Returns (True, {metric: value}) on HTTP 200, (False, {}) on any other
    status or any socket/HTTP failure -- never raises, so the router's health
    loop can treat a metrics scrape as non-fatal.
    """
    conn = None
    try:
        conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return (False, {})
        return (True, parse_prometheus(body.decode("utf-8", "replace")))
    except (OSError, http.client.HTTPException, ValueError):
        return (False, {})
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _finite(v):
    """Return v as a float only when it is a finite number, else None (keeps
    NaN / Infinity out of the JSON payload)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _as_int(v):
    """Render a parsed numeric value as int when it is integral (the section
    2.4 schema shows counters as integers); non-integral floats pass through
    unchanged; None / non-numeric / non-finite -> None."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    i = int(f)
    return i if f == i else f


def build_status_payload(mode, api_base, key_file_path, copies, waiting,
                         tracker=None, sysfs_root="/sys"):
    """Assemble the section 2.4 GET /ui/api/status dict.

    `copies`: iterable of dicts with the router's per-copy state:
        {"name", "url", "up", "inflight", "served", "last_error",
         "metrics": dict | None}
    Unavailable values are null; `gpus` is [] when no 'xe' hwmon entries exist
    (or sysfs_root is falsy). key_file_path is a PATH STRING ONLY -- key
    content never appears in this payload and is never printed.
    """
    out_copies = []
    for c in copies or []:
        metrics = c.get("metrics") if isinstance(c, dict) else None
        m = metrics if isinstance(metrics, dict) else {}
        name = c.get("name", "")
        tps = tracker.decode_tps(name) if tracker is not None else None
        ptps = tracker.prompt_tps(name) if tracker is not None else None
        davg = tracker.decode_avg(name) if tracker is not None else None
        dmin = tracker.decode_min(name) if tracker is not None else None
        dmax = tracker.decode_max(name) if tracker is not None else None
        pavg = tracker.prompt_avg(name) if tracker is not None else None
        pmin = tracker.prompt_min(name) if tracker is not None else None
        pmax = tracker.prompt_max(name) if tracker is not None else None
        queries = m.get("vllm:prefix_cache_queries_total")
        hits = m.get("vllm:prefix_cache_hits_total")
        hit_rate = None
        if queries is not None and hits is not None and queries > 0:
            hit_rate = hits / queries
        rss = m.get("process_resident_memory_bytes")
        out_copies.append({
            "name": name,
            "url": c.get("url", ""),
            "up": bool(c.get("up", False)),
            "inflight": _as_int(c.get("inflight", 0)),
            "served": _as_int(c.get("served", 0)),
            "last_error": c.get("last_error", ""),
            "metrics_ok": metrics is not None,
            "running": _as_int(m.get("vllm:num_requests_running")),
            "waiting": _as_int(m.get("vllm:num_requests_waiting")),
            "slots": _as_int(m.get("xenithium:request_slots")),
            "decode_tps": tps,
            "prompt_tps": ptps,
            "decode_tps_avg": davg,
            "decode_tps_min": dmin,
            "decode_tps_max": dmax,
            "prompt_tps_avg": pavg,
            "prompt_tps_min": pmin,
            "prompt_tps_max": pmax,
            "kv_used_perc": _finite(m.get("vllm:kv_cache_usage_perc")),
            "kv_used_tokens": _as_int(m.get("xenithium:kv_used_tokens")),
            "kv_pool_tokens": _as_int(m.get("xenithium:kv_pool_tokens")),
            "prefix_hit_rate": hit_rate,
            "prompt_tokens_total": _as_int(m.get("vllm:prompt_tokens_total")),
            "generation_tokens_total": _as_int(m.get(GENERATION_METRIC)),
            "rss_gib": rss / (1024.0 ** 3) if rss is not None else None,
        })
    gpus = read_gpu_hwmon(sysfs_root, tracker=tracker) if sysfs_root else []
    return {
        "schema_version": 1,
        "mode": mode,
        "credit": "B-Line, built on Niluthon's Xenithium",
        "api_base_url": api_base,
        "key_file_path": key_file_path,
        "waiting": _as_int(waiting),
        "total_decode_tps": tracker.total_decode_tps() if tracker is not None else None,
        "total_prompt_tps": tracker.total_prompt_tps() if tracker is not None else None,
        "total_decode_tps_avg": tracker.total_decode_avg() if tracker is not None else None,
        "total_decode_tps_min": tracker.total_decode_min() if tracker is not None else None,
        "total_decode_tps_max": tracker.total_decode_max() if tracker is not None else None,
        "total_prompt_tps_avg": tracker.total_prompt_avg() if tracker is not None else None,
        "total_prompt_tps_min": tracker.total_prompt_min() if tracker is not None else None,
        "total_prompt_tps_max": tracker.total_prompt_max() if tracker is not None else None,
        "copies": out_copies,
        "gpus": gpus,
    }


def build_models_payload(repo_dir, sysfs_root="/sys", meminfo_path=None, models_root=None, bline_home=None):
    """Assemble the GET /ui/api/models dict: {"hardware": {...}, "models": [...]}.

    Loads scripts/bline-models.py (the picker CLI) from repo_dir with
    importlib.util.spec_from_file_location and reuses its catalog/fit helpers
    (sys.dont_write_bytecode = True, the repo rule for sibling scripts under
    `python3 -I`), so the API answers with the same verdicts the CLI gives. The
    hardware dict is whitelisted to its non-path fields plus the $MODELS_DIR
    basename: the payload never carries an absolute local path beyond that
    basename, and never an API key or the key file path. Raises RuntimeError
    when the picker, its library or the catalog cannot be loaded; the route
    answers 503 then.
    """
    sys.dont_write_bytecode = True
    cli_path = os.path.join(repo_dir, "scripts", "bline-models.py")
    if not os.path.isfile(cli_path):
        raise RuntimeError("bline-models.py is not next to bline_ui_lib.py")
    spec = importlib.util.spec_from_file_location("bline_models_cli", cli_path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    try:
        lib = cli.load_lib()
        _catalog, entries = cli.load_catalog()
    except SystemExit as exc:   # the CLI exits 2 with a message on stderr; the server answers 503 instead
        raise RuntimeError("the model picker could not load its library or catalog") from exc
    hw = cli.call(lib.detect_hardware, sysfs=sysfs_root, meminfo=meminfo_path,
                  models_root=models_root, bline_home=bline_home)
    view = cli.installed_map(lib, models_root)
    models = []
    for entry in entries:
        state = cli.state_of(entry, view)
        models.append(cli.payload(entry, state, cli.fit_of(lib, entry, hw, state)))
    hardware = {k: hw.get(k) for k in ("cards", "card_count", "ram_total_gib",
                                       "ram_available_gib", "disk_free_gib", "layout_running")}
    root = str(hw.get("models_root") or "")
    hardware["models_dir"] = os.path.basename(root.rstrip("/")) or None
    return {"hardware": hardware, "models": models}


def load_ui_html(path):
    """Read the UI shell as bytes (for GET /ui). Raises OSError on missing
    files; the serving route decides how to degrade (404)."""
    with open(path, "rb") as f:
        return f.read()


def load_sibling(module_name):
    """Load a sibling .py file from THIS library's own directory via
    importlib.util -- the pattern that works under `python3 -I`, where
    sys.path cannot find repo-local modules.

    load_sibling("bline-router") -> module, or None when the file is absent.
    """
    sys.dont_write_bytecode = True
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, module_name + ".py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
