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
#   read_gpu_hwmon(sysfs_root="/sys", tracker=None, now=None, skip_suspended=False,
#                  suspended_out=None) -> list[dict]
#   scrape_copy_metrics(host, port, timeout=1.5) -> tuple[bool, dict]
#   build_status_payload(mode, api_base, key_file_path, copies, waiting,
#                        tracker=None, sysfs_root="/sys") -> dict
#   load_ui_html(path) -> bytes
#   load_sibling(module_name) -> module | None
#   UI_SECURITY_HEADERS  (exact CSP from section 2.4)
#   DrmVram(proc_root, rescan_s=30.0, uid=None, read_s=6.0): VRAM held per card by this user's programs (DRM fdinfo)
#   GpuLive(sysfs_root, proc_root): per-card power, busy %, clock, VRAM between two reads
#   MetricsHistory(source, ...): the Metrics tab's ring buffer (GET /ui/api/metrics), sampled
#                                only while someone reads it

import collections
import errno
import http.client
import importlib.util
import ipaddress
import json
import math
import os
import re
import stat
import subprocess
import sys
import threading
import time

__all__ = [
    "BenchRunner",
    "bench_summary",
    "parse_prometheus",
    "MetricsTracker",
    "power_between",
    "read_gpu_hwmon",
    "scrape_copy_metrics",
    "build_status_payload",
    "load_ui_html",
    "load_ui_asset",
    "load_sibling",
    "is_loopback_host",
    "sniff_image_bytes",
    "media_security_headers",
    "UI_ASSET_ALLOWLIST",
    "UI_SECURITY_HEADERS",
    "MAX_IMAGE_BYTES",
    "MAX_TEXT_ATTACHMENT_BYTES",
    "MAX_IMAGES_PER_MSG",
    "MEDIA_EXT_TO_MIME",
    "MEDIA_MIME_TO_EXT",
    "CSP",
    "WINDOW_S",
    "GENERATION_METRIC",
    "DrmVram",
    "GpuLive",
    "MetricsHistory",
    "parse_since",
    "parse_view",
    "parse_prometheus_ext",
    "scrape_copy_full",
    "hist_quantile",
]

# --- Split-asset CSP: no 'unsafe-inline' in script-src (all JS served via /ui/assets/<name>.js) ---
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; "
    "base-uri 'none'; form-action 'none'"
)
UI_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": CSP,
}
UI_ASSET_ALLOWLIST = ("theme.js", "app.js", "chat.js", "agent.js", "agent-web.js")
MAX_UI_ASSET_BYTES = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 6 * 1024 * 1024
MAX_TEXT_ATTACHMENT_BYTES = 512 * 1024
MAX_IMAGES_PER_MSG = 4
MEDIA_EXT_TO_MIME = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}
MEDIA_MIME_TO_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}
_MEDIA_FILENAME_RE = re.compile(r"^[0-9a-f]{64}\.(png|jpg|jpeg|webp)$")

# 6 s sliding window (parent spec: "6 s sliding window of (monotonic_ts,
# generation_tokens_total) per backend").
WINDOW_S = 6.0

# The counter the decode rate is computed from (src/server/server.cpp emits it).
GENERATION_METRIC = "vllm:generation_tokens_total"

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
        self._samples = {}  # copy_id -> deque[(ts, generation_tokens_total)]
        self._tps = {}      # copy_id -> last computed rate
        self._peak = {}     # copy_id -> max rate ever seen
        self._energy = {}   # card -> (ts, energy_uj)

    def update(self, copy_id, metrics, now):
        """Record one scrape for `copy_id` at monotonic timestamp `now`.

        Returns the decode_tps computed from the window after this sample.
        """
        gen = float(metrics.get(GENERATION_METRIC, 0.0)) if metrics else 0.0
        now = float(now)
        dq = self._samples.setdefault(copy_id, collections.deque())
        if dq and gen < dq[-1][1]:
            dq.clear()  # the backend restarted: its counter began again (app.cpp:458)
        dq.append((now, gen))
        while len(dq) > 1 and now - dq[0][0] > self.window_s:
            dq.popleft()
        tps = 0.0
        if len(dq) > 1:
            dt = dq[-1][0] - dq[0][0]
            if dt > 0.0:
                tps = (dq[-1][1] - dq[0][1]) / dt
        self._tps[copy_id] = tps
        self._peak[copy_id] = max(self._peak.get(copy_id, 0.0), tps)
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


# c636: the hwmon layout of a sysfs root does not change while the machine runs -- which card<N> dirs exist, which
# hwmon* dir under each card's device is the "xe" one, which temp*_label names pkg / vram, which energy*_label names
# "card", and each card's bdf. Re-discovering it costs ~390 file opens per call on a 12-card box (20+ temp*_label per
# card), and on a card sitting in PCIe D3 every one of those opens wakes it. So the STATIC plan is cached per
# sysfs_root for HWMON_PLAN_S and rebuilt when `now` goes backwards, when the 60 s are up, when a cached card (or its
# hwmon dir) is gone, or when a dynamic file the plan recorded disappears. Only paths are cached: every value is
# still read live on every call, and the returned card dicts keep exactly the same seven keys.
HWMON_PLAN_S = 60.0
_gpu_hwmon_plans = {}   # sysfs_root -> (cached_at, {card: entry}); a rebuild replaces the whole entry


def _hwmon_plan_card(drm_root, name):
    """The static plan entry of one <drm_root>/<name> card, or None when it has no "xe" hwmon dir (gpu.cpp's filters).

    `pkg_files` / `vram_files` keep every labelled temp input in listdir order, so the live read can stay byte-for-byte
    the old "last readable label wins" behaviour; `existed` is the set of dynamic files that were readable-as-a-path
    when the plan was built, which is what makes a disappearing file rebuild the plan."""
    dev = os.path.join(drm_root, name, "device")
    hwmon_root = os.path.join(dev, "hwmon")
    try:
        hwmon_names = sorted(os.listdir(hwmon_root))
    except OSError:
        return None
    for hwmon_name in hwmon_names:
        hw = os.path.join(hwmon_root, hwmon_name)
        if _read_line(hw, "name") != "xe":
            continue
        try:
            bdf = os.path.basename(os.path.realpath(dev))
        except OSError:
            bdf = ""
        pkg_files, vram_files, energy_file = [], [], None
        try:
            hw_files = sorted(os.listdir(hw))
        except OSError:
            hw_files = []
        for fn in hw_files:
            # gpu.cpp: prefix "temp", size >= 7, suffix "_label".
            if not fn.startswith("temp") or len(fn) < 7 or not fn.endswith("_label"):
                continue
            label = _read_line(hw, fn)
            if label == "pkg":
                pkg_files.append(fn[:-len("_label")] + "_input")
            elif label == "vram":
                vram_files.append(fn[:-len("_label")] + "_input")
        for i in range(1, 5):  # energy1..energy4, like gpu.cpp: the first "card" label wins
            if _read_line(hw, "energy%d_label" % i) == "card":
                energy_file = "energy%d_input" % i
                break
        dynamic = ["power1_cap", "fan1_input"] + pkg_files + vram_files + ([energy_file] if energy_file else [])
        existed = frozenset(f for f in dynamic if os.path.exists(os.path.join(hw, f)))
        return {"card": int(name[4:]), "dev_path": dev, "hw_path": hw, "bdf": bdf, "pkg_files": pkg_files,
                "vram_files": vram_files, "energy_file": energy_file, "existed": existed, "cap_w": None}
    return None   # no hwmon dir of this card reads "xe"


def _build_hwmon_plan(drm_root):
    """{card: entry} for every card<digits> with an "xe" hwmon dir; {} when the tree is missing or unreadable."""
    try:
        names = sorted(os.listdir(drm_root))
    except OSError:
        return {}
    plan = {}
    for name in names:
        # gpu.cpp filter: name.size() >= 5, starts with "card", and every char from index 4 on is an ASCII digit.
        if not name.startswith("card") or len(name) < 5:
            continue
        suffix = name[4:]
        if not suffix or any(c not in "0123456789" for c in suffix):
            continue
        entry = _hwmon_plan_card(drm_root, name)
        if entry is not None:
            plan[entry["card"]] = entry
    return plan


def _inherit_caps(plan, old):
    """Carry each card's last known cap_w into a rebuilt plan: the power cap is static hardware, so a rebuild (60 s,
    a clock jump, a disappeared file) must not blank it -- that is the value a suspended card keeps reporting."""
    if old is None:
        return plan
    old_plan = old[1]
    for entry in plan.values():
        prev = old_plan.get(entry["card"])
        if prev is not None and entry["cap_w"] is None:
            entry["cap_w"] = prev["cap_w"]
    return plan


def _hwmon_read_plan(plan, tracker, now, skip_suspended, suspended_out):
    """(gpus, invalidated): one live reading pass over a cached plan.

    `invalidated` is True when a dynamic file the plan recorded has gone, so the caller rebuilds the plan and reads
    once more with it. Suspended cards (skip_suspended) are decided by power/runtime_status alone -- reading it is
    zero-wake -- and open nothing else on that card."""
    gpus, invalidated = [], False
    for card in sorted(plan):
        entry = plan[card]
        dev, hw = entry["dev_path"], entry["hw_path"]
        if skip_suspended and _read_line(dev, "power/runtime_status") == "suspended":
            if suspended_out is not None:
                suspended_out.add(card)
            if tracker is not None:
                tracker._energy.pop(card, None)   # no power average across a long D3 sleep
            gpus.append({"card": card, "bdf": entry["bdf"], "temp_pkg_c": None, "temp_vram_c": None,
                         "power_w": None, "cap_w": entry["cap_w"], "fan_rpm": None})
            continue
        reads = {"power1_cap": _read_num(hw, "power1_cap"), "fan1_input": _read_num(hw, "fan1_input")}
        temp_pkg = temp_vram = None
        for fn in entry["pkg_files"]:
            v = reads[fn] = _read_num(hw, fn)
            if v is not None:
                temp_pkg = v / 1000.0
        for fn in entry["vram_files"]:
            v = reads[fn] = _read_num(hw, fn)
            if v is not None:
                temp_vram = v / 1000.0
        energy_uj = None
        if entry["energy_file"] is not None:
            v = reads[entry["energy_file"]] = _read_num(hw, entry["energy_file"])
            if v is not None and v >= 0:
                energy_uj = int(v)
        for fn, v in reads.items():
            if v is None and fn in entry["existed"]:
                invalidated = True
                break
        cap = reads["power1_cap"]
        fan = reads["fan1_input"]
        if cap is not None:
            entry["cap_w"] = cap / 1e6   # last known non-None cap, kept for the next suspension
        power_w = None
        if tracker is not None and energy_uj is not None:
            power_w = tracker.gpu_power(card, energy_uj, now)
        gpus.append({
            "card": card,
            "bdf": entry["bdf"],
            "temp_pkg_c": temp_pkg,
            "temp_vram_c": temp_vram,
            "power_w": power_w,
            "cap_w": cap / 1e6 if cap is not None else None,
            "fan_rpm": int(fan) if fan is not None else None,
        })
    return gpus, invalidated


def read_gpu_hwmon(sysfs_root="/sys", tracker=None, now=None, skip_suspended=False, suspended_out=None):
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

    c636 (CPU): the layout is cached per sysfs_root for HWMON_PLAN_S (see above), and with skip_suspended=True a card
    whose power/runtime_status reads "suspended" gets NO hwmon or fan or temp or energy file opened at all -- only
    power/runtime_status, which does not wake PCIe D3 -- and its dict keeps the same seven keys with temp_pkg_c,
    temp_vram_c, power_w and fan_rpm None and cap_w the last known cap. Such cards are reported through the optional
    `suspended_out` set (a card number is added per suspended card) instead of a new dict key, so every existing
    caller and test that compares dicts sees exactly what it saw before. An active card's readings are unchanged."""
    if now is None:
        now = time.monotonic()
    now = float(now)
    drm_root = os.path.join(sysfs_root, "class", "drm")
    cached = _gpu_hwmon_plans.get(sysfs_root)
    plan = None
    if cached is not None:
        cached_at, cached_plan = cached
        if now < cached_at or now - cached_at >= HWMON_PLAN_S:
            cached = None                       # the 60 s are up, or the clock went backwards
        else:
            for entry in cached_plan.values():  # a card, or its hwmon dir, pulled out from under the cache
                if not os.path.isdir(entry["dev_path"]) or not os.path.isdir(entry["hw_path"]):
                    cached = None
                    break
            else:
                plan = cached_plan
    if plan is None:
        plan = _inherit_caps(_build_hwmon_plan(drm_root), cached)
        if plan:                               # an empty plan is not cached: a tree that appears later is found at once
            _gpu_hwmon_plans[sysfs_root] = (now, plan)
    gpus, invalidated = _hwmon_read_plan(plan, tracker, now, skip_suspended, suspended_out)
    if invalidated:                           # a recorded dynamic file went: rebuild once and read again
        plan = _inherit_caps(_build_hwmon_plan(drm_root), (now, plan))
        if plan:
            _gpu_hwmon_plans[sysfs_root] = (now, plan)
        gpus, _ = _hwmon_read_plan(plan, tracker, now, skip_suspended, suspended_out)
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


# Histograms and the finish-reason counter the Metrics tab reads from a copy's /metrics. parse_prometheus() sums label
# variants into one number, which turns a histogram's buckets into one meaningless total, so these are read separately.
# name in the payload -> /metrics name (vLLM's names; B-Line's server exports all of them)
HIST_METRICS = (("ttft", "vllm:time_to_first_token_seconds"), ("itl", "vllm:inter_token_latency_seconds"),
                ("tpot", "vllm:request_time_per_output_token_seconds"), ("e2e", "vllm:e2e_request_latency_seconds"),
                ("queue", "vllm:request_queue_time_seconds"), ("prefill", "vllm:request_prefill_time_seconds"),
                ("plen", "vllm:request_prompt_tokens"), ("glen", "vllm:request_generation_tokens"))
FINISH_METRICS = ("vllm:request_success_total", "xenithium:requests_ended_total")
_HIST_BY_BUCKET = {m + "_bucket": k for k, m in HIST_METRICS}
_LE_RE = re.compile(r'(?:^|,|\{)le="([^"]*)"')
_REASON_RE = re.compile(r'finished_reason="([^"]*)"')
MAX_BUCKETS = 128


def parse_prometheus_ext(text):
    """(flat, hists, finish) from a /metrics body. flat = parse_prometheus(text). hists = {key: {"bounds": [finite le,
    ascending], "cum": [cumulative counts, one per bound plus +Inf], "sum", "count"}} for the histograms in HIST_METRICS
    (label variants other than le are summed). finish = {reason: total} from vllm:request_success_total, else
    xenithium:requests_ended_total. A histogram that is not well formed (no +Inf, a count that goes down, more than
    MAX_BUCKETS bounds) is left out."""
    flat = parse_prometheus(text)
    raw, fin = {}, {}
    if text:
        for line in text.split("\n"):
            if not line or line[0] == "#":
                continue
            b = line.find("{")
            if b < 0:
                continue
            name = line[:b]
            key = _HIST_BY_BUCKET.get(name)
            if key is None and name not in FINISH_METRICS:
                continue
            v = line.rfind(" ")
            x = _strtod_prefix(line[v + 1:]) if v > b else None
            if x is None:
                continue
            e = line.find("}", b)
            labels = line[b:e + 1 if e > 0 else len(line)]
            if key is not None:
                m = _LE_RE.search(labels)
                if m is None:
                    continue
                le = float("inf") if m.group(1) in ("+Inf", "Inf") else _finite(m.group(1))
                if le is None:
                    continue
                d = raw.setdefault(key, {})
                d[le] = d.get(le, 0.0) + x
            else:
                m = _REASON_RE.search(labels)
                if m is not None:
                    fin.setdefault(name, {})
                    fin[name][m.group(1)] = fin[name].get(m.group(1), 0.0) + x
    hists = {}
    for key, metric in HIST_METRICS:
        d = raw.get(key)
        if not d or float("inf") not in d or len(d) > MAX_BUCKETS:
            continue
        les = sorted(d)
        cum = [d[le] for le in les]
        if any(cum[i] < cum[i - 1] for i in range(1, len(cum))):
            continue
        hists[key] = {"bounds": les[:-1], "cum": cum, "sum": flat.get(metric + "_sum", 0.0),
                      "count": flat.get(metric + "_count", cum[-1])}
    finish = {}
    for n in FINISH_METRICS:
        if n in fin:
            finish = fin[n]
            break
    return flat, hists, finish


def scrape_copy_full(host, port, timeout=1.5):
    """Like scrape_copy_metrics, plus the histograms and finish reasons: (ok, flat, hists, finish)."""
    conn = None
    try:
        conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return (False, {}, {}, {})
        flat, hists, finish = parse_prometheus_ext(body.decode("utf-8", "replace"))
        return (True, flat, hists, finish)
    except (OSError, http.client.HTTPException, ValueError):
        return (False, {}, {}, {})
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def hist_quantile(q, bounds, counts):
    """Prometheus histogram_quantile over per-bucket counts (not cumulative; one per bound plus the +Inf bucket): linear
    interpolation inside the bucket that holds the rank, 0 as the first bucket's lower edge, and the highest finite bound
    when the rank falls in +Inf. None without observations."""
    total = float(sum(counts))
    if total <= 0 or len(counts) != len(bounds) + 1:
        return None
    rank = q * total
    below = 0.0
    for i, c in enumerate(counts):
        if c > 0 and below + c >= rank:
            if i >= len(bounds):
                return bounds[-1] if bounds else None
            lo = bounds[i - 1] if i > 0 else 0.0
            if i == 0 and bounds[0] <= 0:
                return bounds[0]
            return lo + (bounds[i] - lo) * ((rank - below) / c)
        below += c
    return bounds[-1] if bounds else None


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
            "kv_used_perc": _finite(m.get("vllm:kv_cache_usage_perc")),
            "kv_used_tokens": _as_int(m.get("xenithium:kv_used_tokens")),
            "kv_pool_tokens": _as_int(m.get("xenithium:kv_pool_tokens")),
            "prefix_hit_rate": hit_rate,
            "prompt_tokens_total": _as_int(m.get("vllm:prompt_tokens_total")),
            "generation_tokens_total": _as_int(m.get(GENERATION_METRIC)),
            "rss_gib": rss / (1024.0 ** 3) if rss is not None else None,
        })
    # c643 F4: GET /ui/api/status is polled every 2 s by the Status tab, so it must not wake a card that
    # is asleep in PCIe D3. skip_suspended=True decides from power/runtime_status alone (zero-wake) and
    # reports the suspended card with the same seven keys, temp/power/fan None -- exactly what the
    # Metrics tab's GpuLive reader has done since c636. An active card's readings are unchanged.
    gpus = read_gpu_hwmon(sysfs_root, tracker=tracker, skip_suspended=True) if sysfs_root else []
    return {
        "schema_version": 1,
        "mode": mode,
        "credit": "B-Line, built on Niluthon's Xenithium",
        "api_base_url": api_base,
        "key_file_path": key_file_path,
        "waiting": _as_int(waiting),
        "total_decode_tps": tracker.total_decode_tps() if tracker is not None else None,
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
        fit = cli.fit_of(lib, entry, hw, state)
        try:
            models.append(cli.payload(entry, state, fit, hw=hw))
        except TypeError:
            models.append(cli.payload(entry, state, fit))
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


def load_ui_asset(ui_path, name):
    """Read one static JS asset from UI_ASSET_ALLOWLIST next to `ui_path`.
    Uses O_DIRECTORY + O_NOFOLLOW + O_NONBLOCK + fstat(S_ISREG) so path traversal,
    symlinks, and non-regular files can never escape the UI directory."""
    if not isinstance(name, str) or name not in UI_ASSET_ALLOWLIST:
        raise FileNotFoundError(errno.ENOENT, "UI asset not in allow-list", name)
    ui_dir = os.path.dirname(os.path.abspath(ui_path))
    dir_fd = os.open(ui_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_UI_ASSET_BYTES:
            raise OSError(errno.EINVAL, "refusing non-regular or oversized UI asset")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UI_ASSET_BYTES:
                raise OSError(errno.EFBIG, "UI asset exceeds size limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def is_loopback_host(host):
    """True when `host` is a loopback bind address (127.0.0.1, localhost, ::1, 127/8)."""
    if not isinstance(host, str):
        return False
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if not h:
        return False
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def sniff_image_bytes(data):
    """Inspect raw magic bytes and return (mime, canonical_ext) for PNG, JPEG, or WebP, else None.
    Rejects SVG, HTML, GIF, BMP, truncated headers, and arbitrary binary payloads."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    n = len(data)
    if n < 12:
        return None
    head = bytes(data[:16])
    if n >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        return ("image/png", "png")
    if head[:3] == b"\xff\xd8\xff" and head[3] != 0x00:
        return ("image/jpeg", "jpg")
    if n >= 16 and head[:4] == b"RIFF" and head[8:12] == b"WEBP" and head[12:16] in (b"VP8 ", b"VP8L", b"VP8X"):
        return ("image/webp", "webp")
    return None


def media_security_headers(filename=None):
    """Response headers for GET/HEAD /ui/api/media/<sha>.<ext>: preserves the exact UI security
    headers (Cache-Control: no-store, X-Content-Type-Options: nosniff, CSP) plus same-origin
    Cross-Origin-Resource-Policy and a safe inline Content-Disposition filename when valid."""
    hdrs = dict(UI_SECURITY_HEADERS)
    hdrs["Cross-Origin-Resource-Policy"] = "same-origin"
    if isinstance(filename, str) and _MEDIA_FILENAME_RE.fullmatch(filename):
        hdrs["Content-Disposition"] = 'inline; filename="%s"' % filename
    return hdrs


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


# --- the Benchmark tab: xenithium-bench's quick suite, started from the browser -----------------------------------------
# POST /ui/api/bench {"action": "start" | "stop"} and GET /ui/api/bench (both behind the key, as /ui/api/status). The page
# can start ONE thing: `xenithium-bench run --suite quick` against this endpoint (about 3 minutes; the launcher's Bench
# tab runs the same command, tools/launch/bench.cpp), stop it, and read its results. No suite, URL, flag or path comes
# from the browser. The key goes to the benchmark in its environment (XEN_BENCH_API_KEY), never on its command line, and
# is cut out of every log line the page is shown. Runs land where the launcher's Bench tab reads them
# ($XEN_BENCH_RUNS, else ~/.xenithium/bench/runs), named <time>-ui-quick.
BENCH_SUITE = "quick"
BENCH_TAG = "ui-quick"
BENCH_LOG_LINES = 14


def default_bench_runs():
    return os.environ.get("XEN_BENCH_RUNS") or os.path.join(os.path.expanduser("~"), ".xenithium", "bench", "runs")


def _num_or_none(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def bench_summary(results):
    """The headline numbers of a xenithium-bench results.json (its `summary`, the fields the launcher's Bench tab reads),
    whitelisted: numbers and short labels only, nothing else of the run file (no notes, no paths)."""
    if not isinstance(results, dict) or results.get("tool") != "xenithium-bench":
        return None
    summ = results.get("summary") if isinstance(results.get("summary"), dict) else {}
    env = results.get("env") if isinstance(results.get("env"), dict) else {}
    config = results.get("config") if isinstance(results.get("config"), dict) else {}

    def label(v):
        return str(v)[:64] if isinstance(v, (str, int, float)) and not isinstance(v, bool) else None

    def pairs(key, name_key, value_key, extra=None):
        out = []
        for item in summ.get(key) or []:
            if not isinstance(item, dict):
                continue
            row = {name_key: label(item.get(name_key)), value_key: _num_or_none(item.get(value_key))}
            if extra:
                row[extra] = _num_or_none(item.get(extra))
            out.append(row)
        return out[:32]

    return {
        "model": label(env.get("model")),
        "timestamp": label(env.get("timestamp")),
        "suite": label(config.get("suite")) or BENCH_SUITE,
        "decode_tps": _num_or_none(summ.get("decode_tps")),
        "decode_mix": label(summ.get("decode_mix")),
        "decode_mixes": pairs("decode_mixes", "mix", "decode_tps"),
        "decode_by_category": pairs("decode_by_category", "category", "decode_tps"),
        "concurrency": pairs("concurrency", "streams", "total_tps"),
        "prefill": pairs("prefill", "depth", "prefill_tps", "ttft_ms"),
        "deep_decode": pairs("deep_decode", "depth", "decode_tps", "ttft_ms"),
        "peak_total_tps": _num_or_none(summ.get("peak_total_tps")),
        "best_tokens_per_joule": _num_or_none(summ.get("best_tokens_per_joule")),
        "quality_pct": _num_or_none(summ.get("quality_pct")),
    }


class BenchRunner:
    """One benchmark at a time for the page. bench_bin: the xenithium-bench binary; runs_dir: where its runs go; url: the
    API base it measures (this endpoint); key: the API key or None. Thread-safe (the HTTP server is threaded)."""

    def __init__(self, bench_bin, runs_dir, url, key=None, clock=time.time):
        self.bench_bin, self.runs_dir, self.url, self.key, self.clock = bench_bin, runs_dir, url, key, clock
        self.lock = threading.Lock()
        self.proc = None
        self.started = None
        self.ended = None
        self.log_path = None
        self.state = "idle"     # idle | running | done | failed | stopped
        self.rc = None

    def _redact(self, text):
        if self.key:
            text = text.replace(self.key, "(hidden)")
        return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)

    def _poll_locked(self):
        if self.proc is not None and self.state == "running":
            rc = self.proc.poll()
            if rc is not None:
                self.rc = rc
                self.ended = self.clock()
                self.state = "done" if rc == 0 else "failed"
                self.proc = None

    def start(self):
        """(http status, payload): 202 started, 409 one is running, 503 the benchmark tool is not built here."""
        with self.lock:
            self._poll_locked()
            if self.state == "running":
                return 409, {"error": {"message": "a benchmark is already running", "type": "conflict", "code": 409}}
            if not (os.path.isfile(self.bench_bin) and os.access(self.bench_bin, os.X_OK)):
                return 503, {"error": {"message": "xenithium-bench is not built here (scripts/build-host.sh xenithium-bench)",
                                       "type": "server_error", "code": 503}}
            os.makedirs(self.runs_dir, mode=0o700, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.clock()))
            self.log_path = os.path.join(self.runs_dir, ".%s-%d-%s.log" % (stamp, os.getpid(), BENCH_TAG))
            env = dict(os.environ)
            env.pop("OPENAI_API_KEY", None)
            env.pop("XEN_BENCH_API_KEY", None)
            if self.key:
                env["XEN_BENCH_API_KEY"] = self.key
            argv = [self.bench_bin, "run", "--url", self.url, "--suite", BENCH_SUITE, "--name", BENCH_TAG, "--out", self.runs_dir]
            fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as logf:
                self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                             env=env, cwd=self.runs_dir, start_new_session=True, close_fds=True)
            self.started, self.ended, self.rc, self.state = self.clock(), None, None, "running"
            return 202, {"state": "running", "suite": BENCH_SUITE}

    def stop(self):
        with self.lock:
            self._poll_locked()
            if self.state != "running" or self.proc is None:
                return 409, {"error": {"message": "no benchmark is running", "type": "conflict", "code": 409}}
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
            self.rc = self.proc.returncode
            self.proc = None
            self.ended = self.clock()
            self.state = "stopped"
            return 200, {"state": "stopped"}

    def _log_tail(self):
        if not self.log_path:
            return []
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 16384))
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return []
        lines = [self._redact(l)[:300] for l in text.replace("\r", "\n").split("\n") if l.strip()]
        return lines[-BENCH_LOG_LINES:]

    def latest_result(self, since=None):
        """(run name, summary) of the newest <time>-ui-quick run with a results.json (newer than `since`), or (None, None)."""
        best = None
        try:
            names = os.listdir(self.runs_dir)
        except OSError:
            return None, None
        for name in names:
            if not name.endswith("-" + BENCH_TAG) or name.startswith("."):
                continue
            path = os.path.join(self.runs_dir, name, "results.json")
            try:
                mt = os.path.getmtime(path)
            except OSError:
                continue
            if since is not None and mt < since - 1:
                continue
            if best is None or mt > best[0]:
                best = (mt, name, path)
        if best is None:
            return None, None
        try:
            with open(best[2], encoding="utf-8") as f:
                return best[1], bench_summary(json.load(f))
        except (OSError, ValueError):
            return best[1], None

    def status(self):
        with self.lock:
            self._poll_locked()
            now = self.clock()
            out = {"state": self.state, "suite": BENCH_SUITE, "available": os.path.isfile(self.bench_bin) and os.access(self.bench_bin, os.X_OK),
                   "elapsed_s": (round((self.ended or now) - self.started, 1) if self.started else None),
                   "exit_code": self.rc, "log": self._log_tail() if self.state != "idle" else []}
            state, since = self.state, self.started
        # done: this run's results; idle: the newest earlier run's (a reload shows the last one); running, failed or
        # stopped: none (a stopped or failed run wrote no results, and an older one must not pass for it)
        if state == "done":
            run, result = self.latest_result(since)
        elif state == "idle":
            run, result = self.latest_result(None)
        else:
            run, result = None, None
        out["run"], out["result"] = run, result
        return out


# --- the Metrics tab: GET /ui/api/metrics ------------------------------------------------------------------------------
# A ring of the last 10 minutes (METRICS_WINDOW_S / METRICS_INTERVAL_S samples, a fixed number), one sample every
# METRICS_INTERVAL_S from each copy's /metrics and the cards' xe sysfs / hwmon files. It is sampled ONLY while someone reads
# the route: a read starts one sampler thread, and that thread ends by itself METRICS_IDLE_S after the last read. With
# nobody watching there is no thread, no scrape and no sysfs read. Behind the key, like /ui/api/status; read-only.
METRICS_INTERVAL_S = 2.0
METRICS_WINDOW_S = 600.0
METRICS_IDLE_S = 30.0
METRICS_GAP_FACTOR = 3.0   # a sample more than 3 intervals after the one before starts a new line: no rate across a pause

# xe sysfs, relative to /sys/class/drm/cardN/device; world-readable (tools/bench/power.cpp reads the same clock file)
XE_ACT_FREQ = ("tile0/gt0/freq0/act_freq",)            # MHz now; 0 while the GT is idle
XE_MAX_FREQ = ("tile0/gt0/freq0/rp0_freq",)            # MHz, the hardware maximum
XE_IDLE_MS = ("tile0/gt0/gtidle/idle_residency_ms",)   # ms the GT has spent idle (C6), cumulative
XE_VRAM_TOTAL = ("tile0/physical_vram_size_bytes",)    # not present on every kernel (absent on octo's: its 12 cards have no such file): then null
GPU_STATIC_S = 60.0   # c636: rp0_freq / physical_vram_size_bytes are hardware constants; GpuLive re-reads them this often

_SINCE_RE = re.compile(r"[0-9]{1,18}")
_FDINFO_MEM = re.compile(r"drm-(resident|total)-(vram[0-9]+):\s*([0-9]+)\s*(B|KiB|MiB|GiB)?\s*$")
_FDINFO_UNIT = {None: 1, "B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}


def parse_since(query):
    """The `since` of a /ui/api/metrics query string (the page's newest sample number): 1-18 ASCII digits, else None.
    Nothing else in the query is read."""
    for part in (query or "").split("&"):
        k, _, v = part.partition("=")
        if k == "since" and _SINCE_RE.fullmatch(v):
            return int(v)
    return None


def parse_view(query):
    """The `view` of a /ui/api/metrics query string: "hour" (10 s readings of the last hour) or else "live" (the default:
    2 s readings of the last 10 minutes). Nothing else in the query is read."""
    for part in (query or "").split("&"):
        k, _, v = part.partition("=")
        if k == "view" and v == "hour":
            return "hour"
    return "live"


def _r(v, digits):
    """v rounded, as a finite float, or None (keeps NaN / Infinity and non-numbers out of the JSON)."""
    f = _finite(v)
    return None if f is None else round(f, digits)


def _first_num(dirname, rels):
    for rel in rels:
        v = _read_num(dirname, rel)
        if v is not None:
            return v
    return None


class DrmVram:
    """VRAM held on each card by this user's own programs, from the kernel's DRM fdinfo: /proc/<pid>/fdinfo/<fd> of every
    open /dev/dri file (drm-pdev, drm-client-id, drm-resident-vramN or else drm-total-vramN). No root: only this user's
    processes are readable, so programs of another account on the same card are not counted. One pass over /proc finds
    the open DRM files again every rescan_s seconds; between passes only those fdinfo files are read. Two descriptors of
    one DRM client (same drm-client-id) count once. c636: the fdinfo files themselves are read at most every read_s
    seconds (default 6.0), so the VRAM "used" per card is refreshed at most every read_s seconds -- a 2 s Metrics poll
    returns the previous result without opening a descriptor."""

    MAX_FILES = 4096

    def __init__(self, proc_root="/proc", rescan_s=30.0, uid=None, read_s=6.0):
        self.proc_root = proc_root
        self.rescan_s = float(rescan_s)
        self.uid = os.getuid() if uid is None else uid
        self.files = []
        self.scanned_at = None
        self.read_s = float(read_s)     # c636: the fdinfo files are read at most this often between /proc rescans
        self.last_result = None         # the last {pdev: bytes} computed from the fdinfo files
        self.read_at = None             # when it was computed

    def _scan(self):
        try:
            pids = os.listdir(self.proc_root)
        except OSError:
            return None
        found = []
        for pid in pids:
            if not pid.isdigit():
                continue
            base = os.path.join(self.proc_root, pid)
            try:
                if os.stat(base).st_uid != self.uid:
                    continue
                fds = os.listdir(os.path.join(base, "fd"))
            except OSError:
                continue
            for fd in fds:
                try:
                    target = os.readlink(os.path.join(base, "fd", fd))
                except OSError:
                    continue
                if target.startswith("/dev/dri/"):
                    found.append(os.path.join(base, "fdinfo", fd))
                    if len(found) >= self.MAX_FILES:
                        return found
        return found

    def read(self, now):
        """{pci address: bytes}; {} when none of this user's programs has a card open; None when /proc cannot be read.

        c636: the kernel walks every GEM object of every descriptor in a DRM fdinfo (~1.1-2.5 ms of kernel time per fd
        on the xe driver), so reading them every 2 s poll is the second biggest cost of the Metrics tab. The result is
        therefore cached: a read less than read_s seconds (default 6 s) after the previous one returns the previous
        result without opening a single fdinfo file. VRAM "used" per card is consequently refreshed at most every
        read_s seconds, and a /proc rescan (rescan_s) always reads the fdinfo files again."""
        now = float(now)
        rescanned = self.scanned_at is None or now < self.scanned_at or now - self.scanned_at >= self.rescan_s
        if not rescanned:
            if (self.last_result is not None and self.read_at is not None
                    and 0.0 <= now - self.read_at < self.read_s):
                return dict(self.last_result)
        if rescanned:
            files = self._scan()
            if files is None:
                self.files, self.scanned_at, self.last_result, self.read_at = [], None, None, None
                return None
            self.files, self.scanned_at = files, now
        clients = {}
        for path in self.files:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read(65536)
            except OSError:
                continue   # the program closed it or ended since the last pass
            pdev, client, mem = None, None, {}
            for line in text.split("\n"):
                if line.startswith("drm-pdev:"):
                    pdev = line[len("drm-pdev:"):].strip()
                elif line.startswith("drm-client-id:"):
                    client = line[len("drm-client-id:"):].strip()
                else:
                    m = _FDINFO_MEM.match(line)
                    if m:
                        mem[(m.group(1), m.group(2))] = int(m.group(3)) * _FDINFO_UNIT[m.group(4)]
            if not pdev or not mem:
                continue
            used = 0
            for region in sorted({r for (_, r) in mem}):
                used += mem.get(("resident", region), mem.get(("total", region), 0))
            clients[(pdev, client if client else path)] = used
        out = {}
        for (pdev, _), used in clients.items():
            out[pdev] = out.get(pdev, 0) + used
        self.last_result, self.read_at = out, now
        return dict(out)


class GpuLive:
    """Per-card readings between two calls of read(), for the Metrics tab: board power from the hwmon energy counter
    (read_gpu_hwmon, the launcher's reader, with its own counter state), busy % = the share of the interval the GT was
    not idle (gtidle idle_residency_ms), the actual clock (act_freq, MHz; 0 while idle), the package temperature and the
    VRAM this user's programs hold (DrmVram). The first read, and the first after a pause longer than max_gap_s, has no
    power and no busy %: there is no interval to measure them over."""

    def __init__(self, sysfs_root="/sys", proc_root="/proc"):
        self.sysfs_root = sysfs_root
        self.vram = DrmVram(proc_root) if proc_root else None
        self.tracker = MetricsTracker()
        self.idle = {}    # card -> (now, idle_residency_ms)
        self.last = None
        self.static = {}   # card -> (cached_at, max_freq_mhz, vram_total_gib): hardware constants, 60 s (c636)

    def read(self, now, max_gap_s=None):
        """(info, live): info = [{card, bdf, cap_w, max_freq_mhz, vram_total_gib}], live = [{card, power_w, busy_pct,
        freq_mhz, temp_c, vram_used_gib}], both in card order; ([], []) without xe cards or with sysfs_root empty."""
        now = float(now)
        if self.last is not None and (now <= self.last or (max_gap_s is not None and now - self.last > max_gap_s)):
            self.tracker, self.idle = MetricsTracker(), {}
        self.last = now
        if not self.sysfs_root:
            return [], []
        # c636: skip_suspended=True -- a card in PCIe D3 is not woken by a poll (power/runtime_status only), and the
        # cards it names come back through `suspended` so their live row can be emitted without touching xe sysfs.
        suspended = set()
        gpus = read_gpu_hwmon(self.sysfs_root, tracker=self.tracker, now=now, skip_suspended=True,
                              suspended_out=suspended)
        vram = self.vram.read(now) if (self.vram is not None and gpus) else None
        info, live = [], []
        for g in gpus:
            dev = os.path.join(self.sysfs_root, "class", "drm", "card%d" % g["card"], "device")
            if g["card"] in suspended:
                self.idle.pop(g["card"], None)   # no busy % across the sleep: the next active read starts a new interval
                st = self.static.get(g["card"])
                used = None
                if vram is not None and g["bdf"]:
                    used = vram.get(g["bdf"], 0) / 1024.0 ** 3
                info.append({"card": g["card"], "bdf": g["bdf"], "cap_w": _r(g["cap_w"], 1),
                             "max_freq_mhz": None if st is None else st[1],
                             "vram_total_gib": None if st is None else st[2]})
                live.append({"card": g["card"], "power_w": None, "busy_pct": 0.0, "freq_mhz": 0, "temp_c": None,
                             "vram_used_gib": _r(used, 2)})
                continue
            idle_ms = _first_num(dev, XE_IDLE_MS)
            prev = self.idle.get(g["card"])
            busy = None
            if idle_ms is not None:
                self.idle[g["card"]] = (now, idle_ms)
                if prev is not None and now > prev[0] and idle_ms >= prev[1]:
                    busy = max(0.0, min(100.0, 100.0 * (1.0 - (idle_ms - prev[1]) / ((now - prev[0]) * 1000.0))))
            used = None
            if vram is not None and g["bdf"]:
                used = vram.get(g["bdf"], 0) / 1024.0 ** 3
            # c636: rp0_freq and physical_vram_size_bytes are hardware constants, so they are read at most every
            # GPU_STATIC_S -- but only a non-None reading is cached and served: a card whose file appears later (the
            # test that creates physical_vram_size_bytes between two reads) must be picked up, not frozen at null.
            st = self.static.get(g["card"])
            old_max = None if st is None else st[1]
            old_total = None if st is None else st[2]
            fresh = st is not None and 0.0 <= now - st[0] < GPU_STATIC_S
            if fresh and old_max is not None:
                max_freq = old_max
            else:
                max_freq = _as_int(_r(_first_num(dev, XE_MAX_FREQ), 0))
            if fresh and old_total is not None:
                total_gib = old_total
            else:
                total = _first_num(dev, XE_VRAM_TOTAL)
                total_gib = _r(total / 1024.0 ** 3, 2) if total else None
            st_at = st[0] if (fresh and old_max is not None and old_total is not None) else now
            self.static[g["card"]] = (st_at,
                                      old_max if max_freq is None else max_freq,
                                      old_total if total_gib is None else total_gib)
            info.append({"card": g["card"], "bdf": g["bdf"], "cap_w": _r(g["cap_w"], 1),
                         "max_freq_mhz": max_freq, "vram_total_gib": total_gib})
            live.append({"card": g["card"], "power_w": _r(g["power_w"], 1), "busy_pct": _r(busy, 1),
                         "freq_mhz": _as_int(_r(_first_num(dev, XE_ACT_FREQ), 0)), "temp_c": _r(g["temp_pkg_c"], 1),
                         "vram_used_gib": _r(used, 2)})
        return info, live


# c590: latency percentiles are read over a trailing window of histogram deltas (a request ends every few seconds, a
# 2 s window holds too few to give a percentile): LAT_WINDOW_SAMPLES readings on the live view (30 s at 2 s), and the
# last LAT_WINDOW_COARSE readings on the hour view (60 s at 10 s). The hour view keeps one reading per COARSE_INTERVAL_S.
LAT_WINDOW_SAMPLES = 15
LAT_WINDOW_COARSE = 6
COARSE_INTERVAL_S = 10.0
COARSE_WINDOW_S = 3600.0
LAT_KEYS = tuple(k for k, _ in HIST_METRICS)
EMPTY_DELTA = (None, None, 0.0, 0.0)   # a window entry for a histogram the copy exposes but that has no delta yet
LAT_QUANTILES = (("p50", 0.5), ("p90", 0.9), ("p99", 0.99))
SPEC_DRAFT_TOKENS_METRIC = "vllm:spec_decode_num_draft_tokens_total"
PROMPT_METRIC = "vllm:prompt_tokens_total"
PREFIX_HITS_METRIC = "vllm:prefix_cache_hits_total"
PREFIX_QUERIES_METRIC = "vllm:prefix_cache_queries_total"
QUEUE_COUNT_METRIC = "vllm:request_queue_time_seconds_count"
SPEC_DRAFTS_METRIC = "vllm:spec_decode_num_drafts_total"
SPEC_ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens_total"
STEPS_METRIC = "xenithium:engine_steps_total"
# the counters the tab shows as counters (totals since the copy started), name in the payload -> /metrics name
COUNTER_FIELDS = (("spill_saves", "xenithium:kv_spill_saves_total"),
                  ("spill_restores", "xenithium:kv_spill_restores_total"),
                  ("spill_index_moved", "xenithium:kv_spill_index_moved_total"),
                  ("preemptions", "vllm:num_preemptions_total"))
COPY_FIELDS = ("tps", "per_request_tps", "steps_ps", "spec_steps_ps", "tok_per_step", "running", "waiting", "slots",
               "kv_used_pct", "kv_used_tokens", "kv_pool_tokens", "prompt_tps", "prefix_hit_pct", "spec_accept_pct",
               "started_ps") + tuple(k for k, _ in COUNTER_FIELDS)
CARD_MEAN_FIELDS = (("power_w", 1), ("busy_pct", 1), ("freq_mhz", 0), ("temp_c", 1), ("vram_used_gib", 2))


class MetricsHistory:
    """The Metrics tab's ring buffer. source() -> (copies, port_waiting), copies = [(name, up, /metrics dict or None)]
    (the router passes its copies, scraping each up copy's /metrics). capacity = window_s / interval_s samples, fixed;
    the oldest drops out. Rates (tokens/s, steps/s, tokens per drafter step) are computed here, between a copy's two
    consecutive samples; a counter that went down (the copy restarted) or a pause (no sample for 3 intervals) gives no
    rate for that sample. Thread-safe; clock / wall are injectable for tests."""

    def __init__(self, source, sysfs_root="/sys", proc_root="/proc", interval_s=METRICS_INTERVAL_S,
                 window_s=METRICS_WINDOW_S, idle_s=METRICS_IDLE_S, clock=time.monotonic, wall=time.time,
                 coarse_s=COARSE_INTERVAL_S, coarse_window_s=COARSE_WINDOW_S):
        self.source = source
        self.interval_s = min(60.0, max(0.2, float(interval_s)))
        self.window_s = float(window_s)
        self.idle_s = min(3600.0, max(1.0, float(idle_s)))
        self.capacity = max(1, int(math.ceil(self.window_s / self.interval_s - 1e-9)))
        self.coarse_s = max(self.interval_s, float(coarse_s))
        self.coarse_window_s = float(coarse_window_s)
        self.coarse_capacity = max(1, int(math.ceil(self.coarse_window_s / self.coarse_s - 1e-9)))
        self.clock, self.wall = clock, wall
        self.gpu = GpuLive(sysfs_root, proc_root)
        self.ring = collections.deque(maxlen=self.capacity)
        self.coarse = collections.deque(maxlen=self.coarse_capacity)   # the hour view: one reading per coarse_s
        self.seq = 0
        self.cseq = 0
        self.instance = os.urandom(4).hex()   # a new server process = a new instance: the page starts its charts again
        self.cards = []
        self.cv = threading.Condition()
        self.thread = None
        self.last_read = None
        self.last_t = None
        self.prev = {}                          # copy name -> (t, {counter: value})
        self.hprev = {}                         # copy name -> {histogram key: (bounds, per-bucket cumulative counts, sum, count)}
        self.hwin = {k: collections.deque(maxlen=LAT_WINDOW_SAMPLES) for k in LAT_KEYS}      # trailing histogram deltas, live
        self.cwin = {k: collections.deque(maxlen=LAT_WINDOW_COARSE) for k in LAT_KEYS}       # and per coarse reading
        self.pwin = {}                          # copy name -> trailing (prefix hits, queries) deltas
        self.acc = None                         # the coarse reading being collected: {"b", "samples", "hist"}
        self.last_coarse_t = None
        self.stop_event = threading.Event()
        self.threads_started = 0
        self._err_at = None

    # ---- sampling ----
    @staticmethod
    def _bucket_counts(h):
        """Per-bucket (not cumulative) counts of a parsed histogram."""
        cum = h["cum"]
        return [cum[0]] + [cum[i] - cum[i - 1] for i in range(1, len(cum))]

    def _hist_deltas(self, name, hists, gap):
        """{key: (bounds, per-bucket counts added since this copy's previous reading, sum added, count added)}: only for
        histograms with a previous reading of the same bounds and no counter that went down (a restart)."""
        prev = {} if gap else self.hprev.get(name, {})
        cur, out = {}, {}
        for key in LAT_KEYS:
            h = hists.get(key) if isinstance(hists, dict) else None
            if not h:
                continue
            counts = self._bucket_counts(h)
            cur[key] = (tuple(h["bounds"]), counts, h["sum"], h["count"])
            p = prev.get(key)
            if p is None or p[0] != cur[key][0]:
                continue
            vec = [c - q for c, q in zip(counts, p[1])]
            if min(vec) < 0 or h["count"] < p[3] or h["sum"] < p[2]:
                continue
            out[key] = (cur[key][0], vec, h["sum"] - p[2], h["count"] - p[3])
        self.hprev[name] = cur
        return out

    @staticmethod
    def _merge_deltas(per_copy):
        """The deltas of every copy as one: summed over the copies that share the first one's bounds."""
        agg = {}
        for deltas in per_copy:
            for key, (bounds, vec, dsum, dcount) in deltas.items():
                a = agg.get(key)
                if a is None:
                    agg[key] = (bounds, list(vec), dsum, dcount)
                elif a[0] == bounds:
                    agg[key] = (bounds, [x + y for x, y in zip(a[1], vec)], a[2] + dsum, a[3] + dcount)
        return agg

    @staticmethod
    def _lat_of(win):
        """{n, p50, p90, p99, mean} over a trailing window of delta entries (None entries = no data that reading); None
        when the histogram was never exposed in the window."""
        entries = [e for e in win if e is not None]
        if not entries:
            return None
        entries = [e for e in entries if e[0] is not None]
        if not entries:      # exposed, but no reading with a delta yet (a start, a restart, a pause)
            return {"n": 0, "p50": None, "p90": None, "p99": None, "mean": None}
        bounds = entries[-1][0]
        vec = [0.0] * (len(bounds) + 1)
        dsum = dcount = 0.0
        for b, v, ds, dc in entries:
            if b != bounds:
                continue
            vec = [x + y for x, y in zip(vec, v)]
            dsum += ds
            dcount += dc
        n = sum(vec)
        out = {"n": _as_int(n)}
        for label, q in LAT_QUANTILES:
            out[label] = _r(hist_quantile(q, list(bounds), vec), 6) if n > 0 else None
        out["mean"] = _r(dsum / dcount, 6) if dcount > 0 else None
        return out

    def _copy_entry(self, name, up, m, now, gap, hists=None, finish=None):
        e = {"name": str(name), "up": bool(up), "metrics_ok": isinstance(m, dict)}
        if not isinstance(m, dict):
            self.prev.pop(name, None)
            self.hprev.pop(name, None)
            self.pwin.pop(name, None)
            e.update(dict.fromkeys(COPY_FIELDS))
            e["finish_ps"] = None
            return e, {}
        cur = {"gen": _finite(m.get(GENERATION_METRIC)), "drafts": _finite(m.get(SPEC_DRAFTS_METRIC)),
               "accepted": _finite(m.get(SPEC_ACCEPTED_METRIC)), "steps": _finite(m.get(STEPS_METRIC)),
               "prompt": _finite(m.get(PROMPT_METRIC)), "draft_tokens": _finite(m.get(SPEC_DRAFT_TOKENS_METRIC)),
               "pq": _finite(m.get(PREFIX_QUERIES_METRIC)), "ph": _finite(m.get(PREFIX_HITS_METRIC)),
               "started": _finite(m.get(QUEUE_COUNT_METRIC))}
        for reason, v in (finish or {}).items():
            cur["fin:" + reason] = _finite(v)
        prev = None if gap else self.prev.get(name)
        self.prev[name] = (now, cur)
        dt = (now - prev[0]) if prev is not None else 0.0
        pv = prev[1] if prev is not None else {}

        def delta(k):
            a, b = cur.get(k), pv.get(k)
            if prev is None or a is None or b is None or a < b:
                return None
            return a - b

        def rate(k):
            d = delta(k)
            return None if d is None or dt <= 0 else d / dt

        tps = rate("gen")
        per_step = None
        dd, da = delta("drafts"), delta("accepted")
        if dd is not None and da is not None and dd > 0:
            per_step = 1.0 + da / dd   # xenithium-bench's "tokens per speculative step"
        spec_accept = None
        dtok = delta("draft_tokens")
        if da is not None and dtok is not None and dtok > 0:
            spec_accept = min(100.0, 100.0 * da / dtok)
        win = self.pwin.setdefault(name, collections.deque(maxlen=LAT_WINDOW_SAMPLES))
        if prev is None:
            win.clear()
        dh, dq = delta("ph"), delta("pq")
        if dh is not None and dq is not None:
            win.append((dh, dq))
        elif prev is not None:
            win.append((0.0, 0.0))
        wq = sum(q for _, q in win)
        prefix_hit = min(100.0, 100.0 * sum(h for h, _ in win) / wq) if wq > 0 else None
        fin_ps = None
        if finish:
            fin_ps = {}
            for reason in sorted(finish):
                fin_ps[str(reason)] = _r(rate("fin:" + reason), 3)
        running = _finite(m.get("vllm:num_requests_running"))
        perc = _finite(m.get("vllm:kv_cache_usage_perc"))
        e.update({
            "tps": _r(tps, 1),
            "per_request_tps": _r(tps / running, 1) if tps is not None and running else None,
            "steps_ps": _r(rate("steps"), 1),
            "spec_steps_ps": _r(rate("drafts"), 2),
            "tok_per_step": _r(per_step, 2),
            "running": _as_int(m.get("vllm:num_requests_running")),
            "waiting": _as_int(m.get("vllm:num_requests_waiting")),
            "slots": _as_int(m.get("xenithium:request_slots")),
            "kv_used_pct": _r(perc * 100.0, 1) if perc is not None else None,
            "kv_used_tokens": _as_int(m.get("xenithium:kv_used_tokens")),
            "kv_pool_tokens": _as_int(m.get("xenithium:kv_pool_tokens")),
            "prompt_tps": _r(rate("prompt"), 1),
            "prefix_hit_pct": _r(prefix_hit, 1),
            "spec_accept_pct": _r(spec_accept, 1),
            "started_ps": _r(rate("started"), 3),
        })
        for key, metric in COUNTER_FIELDS:
            e[key] = _as_int(m.get(metric))
        e["finish_ps"] = fin_ps
        return e, self._hist_deltas(name, hists, gap)

    def sample_once(self, now=None):
        """Take one sample now (the sampler thread calls this every interval; tests call it with an injected now).
        source() gives [(name, up, /metrics dict or None[, histograms, finish reasons])]."""
        copies, port_waiting = self.source()
        now = self.clock() if now is None else float(now)
        wall = self.wall()
        max_gap = self.interval_s * METRICS_GAP_FACTOR
        gap = self.last_t is None or now <= self.last_t or now - self.last_t > max_gap
        info, cards = self.gpu.read(now, max_gap)
        names = set()
        out, deltas = [], []
        for item in copies or []:
            name, up, m = item[0], item[1], item[2]
            hists = item[3] if len(item) > 3 else None
            finish = item[4] if len(item) > 4 else None
            names.add(name)
            entry, d = self._copy_entry(name, up, m, now, gap, hists, finish)
            out.append(entry)
            deltas.append(d)
        for name in list(self.prev):
            if name not in names:
                del self.prev[name]
                self.hprev.pop(name, None)
                self.pwin.pop(name, None)
        if gap:
            for w in self.hwin.values():
                w.clear()
        agg = self._merge_deltas(deltas)
        exposed = {k for n in names for k in self.hprev.get(n, {})}
        for key in LAT_KEYS:
            self.hwin[key].append(agg.get(key, EMPTY_DELTA if key in exposed else None))
        lat = {key: self._lat_of(self.hwin[key]) for key in LAT_KEYS}
        sample = {"seq": 0, "t": round(now, 3), "wall": round(float(wall), 3), "gap": gap,
                  "port_waiting": _as_int(port_waiting), "copies": out, "cards": cards, "lat": lat}
        coarse = self._coarse_step(sample, agg, now, exposed)
        with self.cv:
            self.seq += 1
            sample["seq"] = self.seq
            self.ring.append(sample)
            for c in coarse:
                self.cseq += 1
                c["seq"] = self.cseq
                self.coarse.append(c)
            self.cards = info
            self.last_t = now
            self.cv.notify_all()
        return sample

    # ---- the hour view: one reading per coarse_s, built from the live ones (bounded: coarse_capacity readings) ----
    def _coarse_step(self, sample, agg, now, exposed=()):
        """Add a live sample to the reading being collected; when it belongs to a later coarse slot, finish that one and
        return it (a list of 0 or 1 readings)."""
        b = int(now // self.coarse_s)
        done = []
        if self.acc is not None and b != self.acc["b"]:
            done.append(self._coarse_close())
        if self.acc is None:
            self.acc = {"b": b, "samples": [], "hist": {}, "exposed": set()}
        self.acc["samples"].append(sample)
        self.acc["exposed"] |= set(exposed)
        hist = self.acc["hist"]
        for key, (bounds, vec, dsum, dcount) in agg.items():
            h = hist.get(key)
            if h is None:
                hist[key] = (bounds, list(vec), dsum, dcount)
            elif h[0] == bounds:
                hist[key] = (bounds, [x + y for x, y in zip(h[1], vec)], h[2] + dsum, h[3] + dcount)
        return done

    def _coarse_close(self):
        acc, self.acc = self.acc, None
        samples = acc["samples"]
        last = samples[-1]
        gap = self.last_coarse_t is None or last["t"] - self.last_coarse_t > self.coarse_s * METRICS_GAP_FACTOR
        self.last_coarse_t = last["t"]
        if gap:
            for w in self.cwin.values():
                w.clear()

        def mean(vals, digits):
            vals = [v for v in vals if isinstance(v, (int, float))]
            return _r(sum(vals) / len(vals), digits) if vals else None

        order, per = [], {}
        for smp in samples:
            for c in smp["copies"]:
                if c["name"] not in per:
                    order.append(c["name"])
                    per[c["name"]] = []
                per[c["name"]].append(c)
        copies = []
        counters = {k for k, _ in COUNTER_FIELDS}
        for name in order:
            es = per[name]
            e = {"name": name, "up": es[-1]["up"], "metrics_ok": es[-1]["metrics_ok"]}
            for f in COPY_FIELDS:
                vals = [x[f] for x in es]
                if f in counters:
                    nn = [v for v in vals if v is not None]
                    e[f] = nn[-1] if nn else None
                else:
                    e[f] = mean(vals, 2 if f in ("tok_per_step", "spec_steps_ps", "started_ps") else 1)
            reasons = []
            for x in es:
                for r in (x.get("finish_ps") or {}):
                    if r not in reasons:
                        reasons.append(r)
            e["finish_ps"] = ({r: mean([(x.get("finish_ps") or {}).get(r) for x in es], 3) for r in reasons}
                              if reasons else None)
            copies.append(e)
        cards = []
        ids = sorted({c["card"] for smp in samples for c in smp["cards"]})
        for cid in ids:
            es = [c for smp in samples for c in smp["cards"] if c["card"] == cid]
            e = {"card": cid}
            for f, digits in CARD_MEAN_FIELDS:
                e[f] = mean([x.get(f) for x in es], digits)
            cards.append(e)
        for key in LAT_KEYS:
            self.cwin[key].append(acc["hist"].get(key, EMPTY_DELTA if key in acc["exposed"] else None))
        return {"seq": 0, "t": last["t"], "wall": last["wall"], "gap": gap, "port_waiting": mean([x["port_waiting"] for x in samples], 1),
                "copies": copies, "cards": cards, "lat": {key: self._lat_of(self.cwin[key]) for key in LAT_KEYS}}

    def flush_coarse(self):
        """Finish the hour-view reading being collected (the sampler calls it when it stops)."""
        if self.acc is not None and self.acc["samples"]:
            c = self._coarse_close()
            with self.cv:
                self.cseq += 1
                c["seq"] = self.cseq
                self.coarse.append(c)

    # ---- the lazy sampler thread ----
    def touch(self):
        """A reader is here: note the time and start the sampler thread if none runs."""
        with self.cv:
            self.last_read = self.clock()
            if self.thread is None and not self.stop_event.is_set():
                self.thread = threading.Thread(target=self._run, name="bline-ui-metrics", daemon=True)
                self.threads_started += 1
                self.thread.start()

    def _run(self):
        due = self.clock()
        while True:
            with self.cv:
                if self.stop_event.is_set() or self.last_read is None or self.clock() - self.last_read > self.idle_s:
                    try:
                        self.flush_coarse()     # the hour view's unfinished reading goes in before the thread ends
                    except Exception:
                        pass
                    self.thread = None          # nobody read for idle_s: end; the next read starts a new thread
                    return
            try:
                self.sample_once()
            except Exception as e:   # a failed sample is skipped; the exception type only, at most once a minute
                now = self.clock()
                if self._err_at is None or now - self._err_at >= 60.0:
                    self._err_at = now
                    sys.stderr.write("bline-ui: a metrics sample failed: %s\n" % type(e).__name__)
                    sys.stderr.flush()
            due += self.interval_s
            delay = due - self.clock()
            if delay < 0:            # fell behind (a slow scrape): no burst of samples to catch up
                due, delay = self.clock(), 0.0
            self.stop_event.wait(delay)

    def stop(self):
        self.stop_event.set()
        with self.cv:
            t = self.thread
        if t is not None:
            t.join(timeout=5)

    # ---- reading ----
    def _snapshot_locked(self, since, view="live"):
        hour = view == "hour"
        ring, seq = (self.coarse, self.cseq) if hour else (self.ring, self.seq)
        return {"schema_version": 1, "view": "hour" if hour else "live", "instance": self.instance,
                "interval_s": self.coarse_s if hour else self.interval_s,
                "window_s": self.coarse_window_s if hour else self.window_s,
                "capacity": self.coarse_capacity if hour else self.capacity, "idle_stop_s": self.idle_s, "seq": seq,
                "lat_window_s": (LAT_WINDOW_COARSE * self.coarse_s) if hour else (LAT_WINDOW_SAMPLES * self.interval_s),
                "sampling": self.thread is not None, "cards": [dict(c) for c in self.cards],
                "samples": [x for x in ring if since is None or x["seq"] > since]}

    def snapshot(self, since=None, view="live"):
        with self.cv:
            return self._snapshot_locked(since, view)

    def read(self, since=None, wait_s=1.5, view="live"):
        """What GET /ui/api/metrics answers: the samples after `since` (all without it); view "hour" = the readings of the
        last hour at coarse_s each. Keeps the sampler running; when it had stopped (or never ran) this waits up to wait_s
        for its first new sample."""
        self.touch()
        with self.cv:
            fresh = bool(self.ring) and self.clock() - self.ring[-1]["t"] <= self.interval_s * METRICS_GAP_FACTOR
            if not fresh:
                start, end = self.seq, self.clock() + wait_s
                while self.seq == start and not self.stop_event.is_set():
                    left = end - self.clock()
                    if left <= 0:
                        break
                    self.cv.wait(left)
            return self._snapshot_locked(since, view)
