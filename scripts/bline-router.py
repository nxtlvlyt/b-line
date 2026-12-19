#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-router.py - one port in front of several B-Line servers (copies). Python 3 standard library only.
#
#   python3 -I scripts/bline-router.py --listen 127.0.0.1:8000 --key-file KEY \
#       --backend http://127.0.0.1:8001 --backend http://127.0.0.1:8002
#
# What it does:
#   - OpenAI API passthrough (/v1/*), including streaming (SSE) and /v1/models. Bodies are streamed back as they come.
#   - The API key is checked once, here (Authorization: Bearer KEY, from --key-file, never from argv). The request is
#     forwarded with its own Authorization header, so the copies can run with the same key file.
#   - Least-busy copy (fewest requests in flight), with stickiness: the same system prompt + first user message goes
#     to the same copy again, so that copy's prefix cache is reused. A full or dead sticky copy falls back to the
#     least-busy one.
#   - Health checks (GET /health on every copy). A copy that is down is skipped; the supervisor (bline-ctl.sh)
#     restarts it, and the router takes it back when it answers.
#   - Backpressure: a copy takes at most --max-inflight requests (the server's slots). When all are full, requests wait
#     up to --queue-timeout seconds (at most --max-queue waiting), then get 429 with Retry-After. GET requests
#     (/v1/models) are cheap and do not count against that limit.
#   - The key is checked before the request body is read; request bodies need a Content-Length (no chunked uploads).
#     Bodies are capped at --max-body bytes (default 256 MiB; -1 = no cap, for an outer proxy that caps instead).
#   - Logs one line per request (method, path, status, copy, seconds). Never bodies, headers or keys.
#
# GET /health on the router: 200 when at least one copy is healthy, else 503 (no key needed).
# GET /router/status (key needed): the copies' state as JSON.
# GET / (no key, when UI is enabled): 302 redirect to /ui (with the UI security headers).
# GET /ui and /ui/ (no key): the dashboard shell from --ui-path, with the UI security headers.
# GET /ui/api/status (key needed): the section 2.4 status JSON, built by bline_ui_lib.py.
# GET /ui/api/models (key needed): the model picker's hardware + fit JSON (bline_ui_lib.build_models_payload).
# GET / POST /ui/api/bench (key needed): the Benchmark tab - start or stop xenithium-bench's quick suite against this
# port, and its state, log tail and results (bline_ui_lib.BenchRunner; nothing but the quick suite can be started).
# GET /ui/api/metrics (key needed): the Metrics tab - the last 10 minutes of the copies' /metrics (rates, latency percentiles
# from histogram deltas) and the cards' power, busy %, clock, temperature and VRAM, one sample every 2 s; ?view=hour = the
# last hour at 10 s (bline_ui_lib.MetricsHistory). Read-only; sampled only while it is read.
# --no-ui turns the /ui routes off; without scripts/bline_ui_lib.py next to this script they do not exist.
# GET /ui/assets/<name>.js (no key, fixed filename allow-list): split UI module assets.
# GET /ui/api/agent/config, POST /ui/api/agent/{turn,approve,stop} (key needed): opt-in agent loop & workspace tools
# (bline_agent_lib.py; OFF by default unless $BLINE_HOME/agent.json or --agent-config enables them; 403 when OFF).
# GET /ui/api/skills and /ui/api/skills/<slug> (key needed): opt-in read-only SKILL.md catalog & loader
# (bline_agent_web.py; OFF by default unless $BLINE_HOME/agent.json or --agent-config enables them; 403 when OFF).
import argparse
import hashlib
import hmac
import http.client
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade"}
DROP_REQ = HOP | {"host", "content-length", "expect"}   # Expect: 100-continue was already answered here
DROP_RESP = HOP | {"content-length", "date", "server"}  # send_response() writes its own Date and Server
# XEN_ROUTER_MAX_BODY: the largest request body the router forwards, in bytes; -1 = no cap (an outer proxy may cap).
MAX_BODY = int(os.environ.get("XEN_ROUTER_MAX_BODY", str(256 * 1024 * 1024)))
# AGENT_TURN_MAX_BODY: the largest body /ui/api/agent/turn accepts, in bytes. The Web UI lets a chat carry 4 images
# of up to 6 MiB each, which is ~32 MiB of base64 inside the JSON, so 4 MiB (the old cap) rejected uploads that
# /v1/chat/completions accepts. The effective cap is this value, lowered by MAX_BODY when that is capped lower.
AGENT_TURN_MAX_BODY = 36 * 1024 * 1024

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HERE)   # the repo root: the model picker CLI and its catalog live under <repo>/scripts


def turn_limit_text(limit):
    """A body cap as the client can read it: MiB from 1 MiB up, exact bytes below it. "%d MiB" % (limit // 1048576)
    alone prints "0 MiB" for any cap under 1 MiB, which reads as "no limit at all"."""
    return "%d MiB" % (limit // (1024 * 1024)) if limit >= 1024 * 1024 else "%d bytes" % limit


def load_ui_lib():
    """bline_ui_lib.py from this script's own directory, via importlib.util: the rooting that works under
    `python3 -I`, where sys.path cannot find repo-local modules. None when it is not installed; every UI
    route then degrades to the ordinary 404."""
    sys.dont_write_bytecode = True
    path = os.path.join(HERE, "bline_ui_lib.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("bline_ui_lib", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


UI = load_ui_lib()


def load_chat_store_lib():
    """Load scripts/bline_chat_store.py from this script's own directory via importlib.util
    (works under `python3 -I`). Never called when --no-ui is set."""
    sys.dont_write_bytecode = True
    path = os.path.join(HERE, "bline_chat_store.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("bline_chat_store", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_agent_lib():
    """Load bline_agent_lib.py from this script's own directory via importlib.util (works under `python3 -I`).
    Never called under --no-ui, and skipped at startup when no agent.json exists."""
    sys.dont_write_bytecode = True
    path = os.path.join(HERE, "bline_agent_lib.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("bline_agent_lib", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # importlib.util alone does NOT add the module to sys.modules, and bline_agent_web's plug-in hook
    # (attach_task4_extensions / ensure_mcp_registered) finds the runtime's own ToolSpec / ToolResult
    # classes through sys.modules[type(runtime).__module__]. Registering it here keeps those hooks on
    # THIS runtime's classes instead of bline_agent_web's own copies (which register_tool rejects).
    sys.modules["bline_agent_lib"] = module
    return module


def _resolve_agent_paths(args):
    bline_home = getattr(args, "bline_home", None) or os.environ.get("BLINE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share", "bline")
    cfg_path = getattr(args, "agent_config", None) or os.path.join(bline_home, "agent.json")
    return bline_home, cfg_path


def load_agent_web_lib():
    """Load bline_agent_web.py from this script's own directory via importlib.util (works under `python3 -I`).
    Never called under --no-ui, and skipped at startup when no agent.json exists."""
    sys.dont_write_bytecode = True
    path = os.path.join(HERE, "bline_agent_web.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("bline_agent_web", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_COPY_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class LifecycleController:
    """Process-level idle unload (sleep) and on-demand reload (wake) controller.

    When disabled (idle_unload_s <= 0 and not lazy_start), the router behaves identically to
    prior versions with zero extra threads, commands, or response-schema changes.
    """

    def __init__(self, idle_unload_s=0.0, lazy_start=False, wake_timeout=300.0,
                 ctl_script=None, bline_home=None, wake_cmd=None, unload_cmd=None,
                 served_model=None, health_poll_s=0.25, api_key=None):
        self.idle_unload_s = max(0.0, float(idle_unload_s or 0.0))
        self.lazy_start = bool(lazy_start)
        self.wake_timeout = max(1.0, float(wake_timeout or 300.0))
        self.ctl_script = ctl_script
        self.bline_home = bline_home
        self.wake_cmd = wake_cmd
        self.unload_cmd = unload_cmd
        self.served_model = served_model
        self.health_poll_s = max(0.05, float(health_poll_s))
        self.api_key = api_key
        self._models_lock = threading.Lock()
        self._models_body = None
        self._models_ctype = "application/json"

    @property
    def enabled(self):
        return self.idle_unload_s > 0.0 or self.lazy_start

    def _build_argv(self, action, b):
        if not _COPY_NAME_RE.match(b.name or ""):
            return None, "invalid copy name"
        tmpl = self.wake_cmd if action == "wake" else self.unload_cmd
        if tmpl:
            subs = {"name": b.name, "port": str(b.port), "host": b.host, "url": b.url}
            argv = []
            for tok in shlex.split(tmpl):
                for k, v in subs.items():
                    tok = tok.replace("{" + k + "}", v)
                argv.append(tok)
            if not argv:
                return None, "empty %s command" % action
            return argv, None
        if self.ctl_script:
            return ["bash", self.ctl_script, "wake" if action == "wake" else "sleep", b.name], None
        return None, "no --ctl-script or --%s-cmd configured" % ("wake" if action == "wake" else "unload")

    def _cmd_env(self):
        env = dict(os.environ)
        if self.bline_home:
            env["BLINE_HOME"] = self.bline_home
        return env

    def run_unload(self, b):
        argv, err = self._build_argv("sleep", b)
        if err:
            return False, err
        try:
            stop_wait = float(os.environ.get("BLINE_STOP_WAIT", "30"))
        except ValueError:
            stop_wait = 30.0
        timeout_s = max(45.0, stop_wait + 15.0)
        try:
            res = subprocess.run(argv, env=self._cmd_env(), stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return False, "unload command timed out"
        except OSError as e:
            return False, "unload command failed: %s" % type(e).__name__
        if res.returncode != 0:
            msg = res.stderr.decode("utf-8", "replace").strip().splitlines()
            tail = msg[-1][:160] if msg else ("exit %d" % res.returncode)
            return False, tail
        return True, ""

    def run_wake(self, b, stop_event=None):
        argv, err = self._build_argv("wake", b)
        if err:
            return False, err
        deadline = time.monotonic() + self.wake_timeout
        cmd_timeout = min(60.0, self.wake_timeout)
        try:
            res = subprocess.run(argv, env=self._cmd_env(), stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, timeout=cmd_timeout, check=False)
        except subprocess.TimeoutExpired:
            return False, "wake command timed out"
        except OSError as e:
            return False, "wake command failed: %s" % type(e).__name__
        if res.returncode != 0:
            msg = res.stderr.decode("utf-8", "replace").strip().splitlines()
            tail = msg[-1][:160] if msg else ("exit %d" % res.returncode)
            return False, tail
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False, "router shutting down"
            c = None
            try:
                c = http.client.HTTPConnection(b.host, b.port, timeout=2.0)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                if r.status == 200:
                    return True, ""
            except (OSError, http.client.HTTPException):
                pass
            finally:
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass
            left = deadline - time.monotonic()
            if left <= 0:
                break
            wait_s = min(self.health_poll_s, left)
            if stop_event is not None:
                stop_event.wait(wait_s)
            else:
                time.sleep(wait_s)
        return False, "timed out after %.0fs waiting for %s /health" % (self.wake_timeout, b.name)

    def has_models_cache(self):
        with self._models_lock:
            return self._models_body is not None

    def update_models_cache(self, raw_bytes, ctype="application/json"):
        if not raw_bytes:
            return
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(parsed, dict) or not isinstance(parsed.get("data"), list):
            return
        with self._models_lock:
            self._models_body = raw_bytes
            self._models_ctype = ctype or "application/json"

    def prime_models_cache(self, b, api_key=None):
        if self.has_models_cache():
            return
        key = api_key if api_key is not None else self.api_key
        c = None
        try:
            c = http.client.HTTPConnection(b.host, b.port, timeout=2.0)
            hdrs = {"Authorization": "Bearer " + key} if key else {}
            c.request("GET", "/v1/models", headers=hdrs)
            r = c.getresponse()
            body = r.read()
            if r.status == 200:
                self.update_models_cache(body, r.getheader("Content-Type") or "application/json")
        except (OSError, http.client.HTTPException):
            pass
        finally:
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass

    def cached_models_response(self):
        with self._models_lock:
            if self._models_body is not None:
                return self._models_body, self._models_ctype
        data = []
        if self.served_model:
            data.append({"id": self.served_model, "object": "model", "owned_by": "b-line"})
        return json.dumps({"object": "list", "data": data}).encode("utf-8"), "application/json"

    def cached_model_by_id(self, model_id):
        raw, ctype = self.cached_models_response()
        try:
            obj = json.loads(raw.decode("utf-8"))
            for item in obj.get("data") or []:
                if isinstance(item, dict) and item.get("id") == model_id:
                    return 200, json.dumps(item).encode("utf-8"), ctype
        except (ValueError, UnicodeDecodeError):
            pass
        err = json.dumps({"error": {"message": "model %r not found" % model_id,
                                    "type": "NotFoundError", "code": 404}}).encode("utf-8")
        return 404, err, "application/json"


class Backend:
    def __init__(self, url, name=None, initial_sleeping=False):
        u = urllib.parse.urlparse(url)
        if u.scheme != "http" or not u.hostname:
            raise SystemExit("bline-router: backend must be http://host:port, got %r" % url)
        self.url = "%s://%s:%d" % (u.scheme, u.hostname, u.port or 80)
        self.host, self.port = u.hostname, u.port or 80
        self.inflight = 0
        self.served = 0
        self.up = not initial_sleeping   # optimistic until the first check (unless lazy-start)
        self.state = "sleeping" if initial_sleeping else "ready"
        self.fails = 0
        self.last_error = "sleeping (lazy-start)" if initial_sleeping else ""
        self.wake_error = ""
        self.wake_gen = 0
        self.last_active = time.monotonic()
        self.name = name or url
        self.metrics = None     # last /metrics scrape (dict); None when it failed or never ran

    def public(self, include_lifecycle=False):
        d = {"url": self.url, "up": self.up, "inflight": self.inflight, "served": self.served,
             "last_error": self.last_error}
        if include_lifecycle:
            d["state"] = self.state
            d["idle_s"] = 0.0 if self.inflight > 0 else round(max(0.0, time.monotonic() - self.last_active), 1)
        return d


class Pool:
    def __init__(self, backends, max_inflight, max_queue, sticky_max, health_fails, lifecycle=None, stop_event=None):
        self.backends = backends
        self.max_inflight = max_inflight
        self.max_queue = max_queue
        self.health_fails = health_fails
        self.lifecycle = lifecycle
        self.stop_event = stop_event
        self.cv = threading.Condition()
        self.waiting = 0
        self.sticky = OrderedDict()
        self.sticky_max = sticky_max
        self.rr = 0

    def _pick(self, skey, exclude, capped=True):
        # caller holds the lock. Returns a backend with room, or None.
        ok = [b for b in self.backends if b.up and b not in exclude and (not capped or b.inflight < self.max_inflight)]
        if not ok:
            return None
        if skey is not None:
            pinned = self.sticky.get(skey)
            if pinned is not None:
                self.sticky.move_to_end(skey)
                if pinned in ok:
                    return pinned
        low = min(b.inflight for b in ok)
        ties = [b for b in ok if b.inflight == low]
        self.rr += 1
        return ties[self.rr % len(ties)]

    def _start_wake_locked(self, b):
        # caller holds self.cv. Single-flight: only transitions sleeping -> waking once.
        b.state = "waking"
        b.up = False
        b.fails = 0
        b.wake_error = ""
        b.last_error = "waking"
        sys.stderr.write("bline-router: waking %s on demand\n" % b.name)
        sys.stderr.flush()
        threading.Thread(target=self._wake_worker, args=(b,), daemon=True).start()

    def _wake_worker(self, b):
        t0 = time.monotonic()
        ok, detail = self.lifecycle.run_wake(b, stop_event=self.stop_event)
        if ok:
            self.lifecycle.prime_models_cache(b)
        with self.cv:
            b.wake_gen += 1
            if ok:
                b.state = "ready"
                b.up = True
                b.fails = 0
                b.last_error = ""
                b.wake_error = ""
                b.last_active = time.monotonic()
                sys.stderr.write("bline-router: %s ready after %.1fs\n" % (b.name, time.monotonic() - t0))
            else:
                b.state = "sleeping"
                b.up = False
                b.fails = 0
                b.wake_error = detail or "wake failed"
                b.last_error = "wake failed: %s" % b.wake_error
                sys.stderr.write("bline-router: failed to wake %s: %s\n" % (b.name, b.wake_error))
            sys.stderr.flush()
            self.cv.notify_all()

    def sleep_backend(self, b, reason="idle", min_idle_s=None):
        """Unload a single ready, idle backend copy. Returns True if unloaded."""
        if self.lifecycle is None or not self.lifecycle.enabled:
            return False
        now = time.monotonic()
        with self.cv:
            if b.state != "ready" or b.inflight > 0:
                return False
            if min_idle_s is not None and (now - b.last_active) < min_idle_s:
                return False
            idle_for = now - b.last_active
            b.state = "unloading"
            b.up = False
            b.metrics = None
            b.last_error = "unloading"
            self.cv.notify_all()
        ok, detail = self.lifecycle.run_unload(b)
        with self.cv:
            if ok:
                b.state = "sleeping"
                b.up = False
                b.fails = 0
                b.wake_error = ""
                b.last_error = "sleeping (%s)" % reason
                sys.stderr.write("bline-router: unloaded %s (%s, idle %.0fs)\n" % (b.name, reason, idle_for))
            else:
                b.state = "down"
                b.up = False
                b.fails = self.health_fails
                b.last_error = "unload failed: %s" % (detail or "unknown error")
                sys.stderr.write("bline-router: failed to unload %s: %s\n" % (b.name, detail))
            sys.stderr.flush()
            self.cv.notify_all()
        return ok

    def sweep_idle(self):
        if self.lifecycle is None or self.lifecycle.idle_unload_s <= 0.0:
            return 0
        now = time.monotonic()
        idle_s = self.lifecycle.idle_unload_s
        candidates = []
        with self.cv:
            for b in self.backends:
                if b.state == "ready" and b.inflight == 0 and (now - b.last_active) >= idle_s:
                    candidates.append(b)
        unloaded = 0
        for b in candidates:
            if self.sleep_backend(b, reason="idle", min_idle_s=idle_s):
                unloaded += 1
        return unloaded

    def sleep_all(self, reason="manual"):
        results = {}
        for b in self.backends:
            results[b.name] = self.sleep_backend(b, reason=reason, min_idle_s=None)
        return results

    def wake_any(self, timeout=None):
        """Ensure at least one copy is awake (for POST /router/wake). Returns (ok, detail)."""
        if self.lifecycle is None or not self.lifecycle.enabled:
            return False, "lifecycle management is disabled"
        wait_s = self.lifecycle.wake_timeout if timeout is None else float(timeout)
        end = time.monotonic() + wait_s
        tried_wake = set()
        with self.cv:
            while True:
                if any(b.up for b in self.backends):
                    return True, ""
                waking = [b for b in self.backends if b.state == "waking"]
                unloading = [b for b in self.backends if b.state == "unloading"]
                sleeping = [b for b in self.backends if b.state == "sleeping" and b not in tried_wake]
                if not waking and not unloading and sleeping:
                    target = sleeping[0]
                    tried_wake.add(target)
                    self._start_wake_locked(target)
                    waking = [target]
                if not waking and not unloading:
                    errs = [b.wake_error for b in self.backends if b.wake_error]
                    return False, errs[0] if errs else "no sleeping copy available"
                for w in waking:
                    tried_wake.add(w)
                left = end - time.monotonic()
                if left <= 0:
                    return False, "timed out waiting for copy to wake"
                self.cv.wait(min(left, 1.0))

    def acquire(self, skey, timeout, exclude=(), capped=True, allow_wake=False):
        """Returns (backend, None) with inflight already counted, or (None, reason): 'down', 'busy', 'wake_failed', 'wake_timeout'."""
        now = time.monotonic()
        life_on = allow_wake and self.lifecycle is not None and self.lifecycle.enabled
        queue_end = now + timeout
        wake_end = now + (self.lifecycle.wake_timeout if life_on else timeout)
        tried_wake = set()
        with self.cv:
            queued = False
            try:
                while True:
                    b = self._pick(skey, exclude, capped)
                    if b is not None:
                        b.inflight += 1
                        b.last_active = time.monotonic()
                        pinned = self.sticky.get(skey) if skey is not None else None
                        if skey is not None and (pinned is None or not pinned.up):
                            self.sticky[skey] = b
                            self.sticky.move_to_end(skey)
                            while len(self.sticky) > self.sticky_max:
                                self.sticky.popitem(last=False)
                        return b, None
                    eligible = [x for x in self.backends if x not in exclude]
                    has_up = any(x.up for x in eligible)
                    if not has_up:
                        if life_on:
                            waking = [x for x in eligible if x.state == "waking"]
                            unloading = [x for x in eligible if x.state == "unloading"]
                            sleeping = [x for x in eligible if x.state == "sleeping" and x not in tried_wake]
                            if not waking and not unloading and sleeping:
                                # prefer the sticky copy if it is sleeping, else the first sleeping copy
                                target = None
                                if skey is not None:
                                    pinned = self.sticky.get(skey)
                                    if pinned in sleeping:
                                        target = pinned
                                target = target or sleeping[0]
                                tried_wake.add(target)
                                self._start_wake_locked(target)
                                waking = [target]
                            for w in waking:
                                tried_wake.add(w)
                            if waking or unloading:
                                if not queued:
                                    if self.waiting >= self.max_queue:
                                        return None, "busy"
                                    self.waiting += 1
                                    queued = True
                                left = wake_end - time.monotonic()
                                if left <= 0:
                                    return None, "wake_timeout"
                                self.cv.wait(min(left, 1.0))
                                continue
                            if tried_wake:
                                return None, "wake_failed"
                        return None, "down"
                    # At least one copy is up, but all up copies are full. If lifecycle is on and another
                    # copy is sleeping (and none is already waking), wake one extra copy to absorb overflow.
                    if life_on and capped:
                        waking = [x for x in eligible if x.state == "waking"]
                        sleeping = [x for x in eligible if x.state == "sleeping" and x not in tried_wake]
                        if not waking and sleeping:
                            tried_wake.add(sleeping[0])
                            self._start_wake_locked(sleeping[0])
                    if not queued:
                        if self.waiting >= self.max_queue:
                            return None, "busy"
                        self.waiting += 1
                        queued = True
                    left = queue_end - time.monotonic()
                    if left <= 0:
                        return None, "busy"
                    self.cv.wait(min(left, 1.0))
            finally:
                if queued:
                    self.waiting -= 1

    def release(self, b, served=True):
        with self.cv:
            b.inflight -= 1
            b.last_active = time.monotonic()
            if served:
                b.served += 1
            self.cv.notify_all()

    def mark_down(self, b, why):
        with self.cv:
            if b.state in ("sleeping", "unloading"):
                return
            b.up = False
            b.state = "down"
            b.fails = self.health_fails
            b.last_error = why
            self.cv.notify_all()

    def health_result(self, b, ok, why=""):
        with self.cv:
            if b.state in ("sleeping", "unloading", "waking"):
                return
            if ok:
                b.up, b.state, b.fails, b.last_error = True, "ready", 0, ""
            else:
                b.fails += 1
                b.last_error = why
                if b.fails >= self.health_fails:
                    b.up = False
                    b.state = "down"
            self.cv.notify_all()


def sticky_key(path, body):
    """Hash of the system prompt + the first user message (chat), or the prompt/input start; None if not found."""
    try:
        d = json.loads(body)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    parts = []
    msgs = d.get("messages")
    if isinstance(msgs, list):
        system = [m for m in msgs if isinstance(m, dict) and m.get("role") in ("system", "developer")]
        user = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        for m in system[:1] + user[:1]:
            parts.append(str(m.get("role")) + json.dumps(m.get("content"), sort_keys=True))
    elif "input" in d or "instructions" in d:   # /v1/responses
        parts.append("i" + json.dumps(d.get("instructions"), sort_keys=True))
        inp = d.get("input")
        if isinstance(inp, list):
            first = [m for m in inp if isinstance(m, dict) and m.get("role") == "user"][:1]
            inp = first[0].get("content") if first else inp[:1]
        parts.append("u" + json.dumps(inp, sort_keys=True))
    elif "prompt" in d:
        p = d.get("prompt")
        parts.append("p" + json.dumps(p if not isinstance(p, str) else p[:2048], sort_keys=True))
    if not parts:
        return None
    return hashlib.sha256("\x00".join(parts).encode("utf-8", "replace")).hexdigest()


def bench_url(listen):
    """The API base the Benchmark tab measures: this port itself (0.0.0.0 -> the loopback)."""
    host, _, port = listen.rpartition(":")
    return "http://%s:%s/v1" % ("127.0.0.1" if host in ("0.0.0.0", "") else host, port)


def make_handler(pool, key, args, tracker=None):
    ui_on = UI is not None and not getattr(args, "no_ui", False)
    bench = None
    if ui_on and hasattr(UI, "BenchRunner"):
        bench = UI.BenchRunner(getattr(args, "bench_bin", None) or os.path.join(REPO_DIR, "build", "xenithium-bench"),
                               getattr(args, "bench_runs", None) or UI.default_bench_runs(),
                               bench_url(getattr(args, "listen", None) or "127.0.0.1:8000"), key)
    metrics = None
    if ui_on and hasattr(UI, "MetricsHistory"):
        def metrics_source():
            # each up copy's /metrics (no key: the server serves it openly), the down ones as such, and this port's queue
            copies = []
            for b in pool.backends:
                if not b.up:
                    copies.append((b.name, False, None))
                    continue
                if hasattr(UI, "scrape_copy_full"):   # + the latency histograms and finish reasons
                    ok, m, hists, fin = UI.scrape_copy_full(b.host, b.port, timeout=1.0)
                    copies.append((b.name, True, m if ok else None, hists, fin))
                    continue
                ok, m = UI.scrape_copy_metrics(b.host, b.port, timeout=1.0)
                copies.append((b.name, True, m if ok else None))
            return copies, pool.waiting

        metrics = UI.MetricsHistory(metrics_source, sysfs_root=getattr(args, "sysfs", "/sys"),
                                    proc_root=getattr(args, "procfs", "/proc"),
                                    interval_s=getattr(args, "metrics_interval", None) or UI.METRICS_INTERVAL_S,
                                    idle_s=getattr(args, "metrics_idle", None) or UI.METRICS_IDLE_S,
                                    coarse_s=getattr(args, "metrics_coarse", None) or UI.COARSE_INTERVAL_S)

    chat_store_mod = None
    chat_store = None
    chat_storage_mode = "browser"
    if ui_on:
        chat_store_mod = load_chat_store_lib()
        listen_host = (getattr(args, "listen", None) or "127.0.0.1:8000").rpartition(":")[0]
        storage_req = getattr(args, "chat_storage", None) or "auto"
        if storage_req == "disk":
            chat_storage_mode = "disk"
        elif storage_req == "browser":
            chat_storage_mode = "browser"
        else:
            chat_storage_mode = "disk" if UI.is_loopback_host(listen_host) else "browser"
        if chat_store_mod is not None and chat_storage_mode == "disk":
            chat_store = chat_store_mod.ChatStore(getattr(args, "bline_home", None), api_key=key)

    agent = None
    if ui_on:
        agent_home, agent_cfg_path = _resolve_agent_paths(args)
        if agent_cfg_path and os.path.exists(agent_cfg_path):
            agent_mod = load_agent_lib()
            if agent_mod is not None:
                acfg = agent_mod.load_agent_config(
                    config_path=agent_cfg_path,
                    bline_home=agent_home,
                    key_file=getattr(args, "key_file", None),
                )
                if acfg.error:
                    sys.stderr.write("bline-router: agent disabled (%s)\n" % acfg.error)
                    sys.stderr.flush()
                elif acfg.enabled:
                    ka = getattr(args, "agent_keepalive", None)
                    agent = agent_mod.AgentRuntime(
                        acfg,
                        chat_url=bench_url(getattr(args, "listen", None) or "127.0.0.1:8000") + "/chat/completions",
                        api_key=key,
                        keepalive_s=ka if ka is not None else agent_mod.KEEPALIVE_INTERVAL_S,
                        connect_timeout=args.connect_timeout,
                        read_timeout=args.read_timeout,
                    )

    agent_web = None
    agent_web_mod = None
    if ui_on:
        agent_home, agent_cfg_path = _resolve_agent_paths(args)
        if agent_cfg_path and os.path.exists(agent_cfg_path):
            agent_web_mod = load_agent_web_lib()
            if agent_web_mod is not None:
                wcfg = agent_web_mod.load_web_extension_config(
                    config_path=agent_cfg_path,
                    bline_home=agent_home,
                    key_file=getattr(args, "key_file", None),
                )
                if wcfg.error:
                    sys.stderr.write("bline-router: agent extensions disabled (%s)\n" % wcfg.error)
                    sys.stderr.flush()
                elif wcfg.enabled:
                    if agent is not None:
                        # Task 3 runtime present: plug web_fetch / web_search / load_skill into it.
                        # MCP stays lazy (0 child processes, 0 threads) until an Ask turn asks for it.
                        agent_web = agent_web_mod.attach_task4_extensions(agent, config=wcfg)
                    else:
                        agent_web = agent_web_mod.create_task4_extensions(wcfg, api_key=key)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # TCP_NODELAY towards the client: a stream is many small writes, and Nagle's algorithm held some of them back
        # (measured on two B70 copies: 1 user 296 tok/s through the router without it, 333 with it = the copy itself)
        disable_nagle_algorithm = True
        server_version = "bline-router"
        sys_version = ""
        timeout = args.client_timeout   # a client that stops sending or reading for this long is dropped

        def log_message(self, *a):   # the default line carries the client address; we log our own
            pass

        def _log(self, status, backend, t0):
            sys.stderr.write("%s %s %s %s %.2fs\n" % (self.command, self.path.split("?")[0], status,
                                                       backend or "-", time.monotonic() - t0))
            sys.stderr.flush()

        def _send(self, status, obj=None, extra=None, raw=None, ctype="application/json"):
            body = raw if raw is not None else json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _err(self, status, msg, typ, extra=None):
            self._send(status, {"error": {"message": msg, "type": typ, "code": status}}, extra)

        def _authorized(self):
            if key is None:
                return True
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got.encode(), ("Bearer " + key).encode())

        def _serve_ui(self, t0):
            # No key needed: the shell is static and carries no secrets. Cache-Control: no-store,
            # X-Content-Type-Options: nosniff and the CSP come from UI.UI_SECURITY_HEADERS as landed.
            try:
                raw = UI.load_ui_html(args.ui_path)
            except OSError:
                self._err(404, "the UI shell is not installed at --ui-path", "NotFoundError")
                return self._log(404, None, t0)
            self._send(200, raw=raw, ctype="text/html; charset=utf-8", extra=dict(UI.UI_SECURITY_HEADERS))
            return self._log(200, None, t0)

        def _serve_status(self, t0):
            # key_file_display is a path string only; metrics=None is what drives metrics_ok:false.
            copies = [{"name": b.name, "url": b.url, "up": b.up, "inflight": b.inflight,
                       "served": b.served, "last_error": b.last_error, "metrics": b.metrics}
                      for b in pool.backends]
            payload = UI.build_status_payload("router", args.api_base, args.key_file_display, copies,
                                              pool.waiting, tracker=tracker, sysfs_root=args.sysfs)
            self._send(200, payload, extra=dict(UI.UI_SECURITY_HEADERS))
            return self._log(200, None, t0)

        def _serve_models(self, t0):
            # The picker's verdicts for this machine. build_models_payload whitelists what is safe to serve
            # (no absolute path beyond the $MODELS_DIR basename, no key, no key file path); when the picker
            # is not installed the 503 says so, and only the exception type is logged, never its message.
            try:
                payload = UI.build_models_payload(REPO_DIR, args.sysfs)
            except Exception as e:
                sys.stderr.write("bline-router: /ui/api/models failed: %s\n" % type(e).__name__)
                return self._err(503, "the model picker is not available on this machine", "server_error")
            self._send(200, payload, extra=dict(UI.UI_SECURITY_HEADERS))
            return self._log(200, None, t0)

        def _serve_bench(self, t0, n):
            # GET: state + log tail + the latest results. POST {"action": "start" | "stop"}: the only two things the page
            # may do. The body is read only here, after the key check, and capped small.
            if self.command == "POST":
                if n <= 0 or n > 4096:
                    self._err(400, "send {\"action\": \"start\"} or {\"action\": \"stop\"}", "invalid_request_error")
                    return self._log(400, None, t0)
                raw = self.rfile.read(n)
                try:
                    action = json.loads(raw.decode("utf-8")).get("action")
                except (ValueError, AttributeError, UnicodeDecodeError):
                    action = None
                if action == "start":
                    st, payload = bench.start()
                elif action == "stop":
                    st, payload = bench.stop()
                else:
                    self._err(400, "send {\"action\": \"start\"} or {\"action\": \"stop\"}", "invalid_request_error")
                    return self._log(400, None, t0)
                self._send(st, payload, extra=dict(UI.UI_SECURITY_HEADERS))
                return self._log(st, None, t0)
            self._send(200, bench.status(), extra=dict(UI.UI_SECURITY_HEADERS))
            return self._log(200, None, t0)

        def _serve_metrics(self, t0):
            # Read-only. ?since=<n> (the page's newest sample) gives only the newer samples; nothing else of the query is
            # read. Reading is what keeps the sampler running: it stops by itself when nobody has read for a while.
            q = self.path.partition("?")[2]
            payload = metrics.read(UI.parse_since(q), view=UI.parse_view(q))
            self._send(200, payload, extra=dict(UI.UI_SECURITY_HEADERS))
            return self._log(200, None, t0)

        def _serve_ui_asset(self, name, t0):
            # Static JS assets served only from UI.UI_ASSET_ALLOWLIST next to --ui-path (O_NOFOLLOW, zero traversal).
            try:
                raw = UI.load_ui_asset(args.ui_path, name)
            except OSError:
                self._err(404, "not found", "NotFoundError")
                return self._log(404, None, t0)
            self._send(200, raw=raw, ctype="text/javascript; charset=utf-8", extra=dict(UI.UI_SECURITY_HEADERS))
            return self._log(200, None, t0)

        def _send_store_error(self, exc, t0):
            sec = dict(UI.UI_SECURITY_HEADERS)
            body = {"error": {"message": exc.message, "type": exc.error_type, "code": exc.status}}
            for k, v in exc.extra.items():
                body[k] = v
            self._send(exc.status, body, extra=sec)
            return self._log(exc.status, None, t0)

        def _read_json_body(self, n, max_bytes, keep_close, t0):
            sec = dict(UI.UI_SECURITY_HEADERS)
            if n > max_bytes:
                self._send(413, {"error": {"message": "request body exceeds size limit", "type": "invalid_request_error", "code": 413}}, extra=sec)
                self._log(413, None, t0)
                return None, False
            if n <= 0:
                self._send(400, {"error": {"message": "JSON object body required", "type": "invalid_request_error", "code": 400}}, extra=sec)
                self._log(400, None, t0)
                return None, False
            raw = self.rfile.read(n)
            if len(raw) != n:
                self.close_connection = True
                self._log("client-gone", None, t0)
                return None, False
            self.close_connection = keep_close
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send(400, {"error": {"message": "invalid JSON body", "type": "invalid_request_error", "code": 400}}, extra=sec)
                self._log(400, None, t0)
                return None, False
            if not isinstance(obj, dict):
                self._send(400, {"error": {"message": "JSON object expected", "type": "invalid_request_error", "code": 400}}, extra=sec)
                self._log(400, None, t0)
                return None, False
            return obj, True

        def _serve_chats(self, path, t0, n, keep_close):
            # Auth is always checked before any body is read or any path/file is touched.
            if not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            sec = dict(UI.UI_SECURITY_HEADERS)
            if path == "/ui/api/chats":
                if self.command in ("GET", "HEAD"):
                    if chat_store is None:
                        self._send(200, {
                            "schema_version": chat_store_mod.SCHEMA_VERSION,
                            "storage": "browser",
                            "chats": [],
                            "reason": "non-loopback bind defaults to browser-local storage so users do not share chats",
                        }, extra=sec)
                        return self._log(200, None, t0)
                    qs = urllib.parse.parse_qs(self.path.partition("?")[2], keep_blank_values=False)
                    q = qs.get("q", [None])[0]
                    try:
                        chats = chat_store.list_chats(query=q)
                    except chat_store_mod.StoreError as e:
                        return self._send_store_error(e, t0)
                    except OSError as e:
                        sys.stderr.write("bline-router: /ui/api/chats failed: %s\n" % type(e).__name__)
                        self._err(500, "chat store read failed", "server_error", extra=sec)
                        return self._log(500, None, t0)
                    self._send(200, {
                        "schema_version": chat_store_mod.SCHEMA_VERSION,
                        "storage": "disk",
                        "chats": chats,
                    }, extra=sec)
                    return self._log(200, None, t0)
                if self.command == "POST":
                    if chat_store is None:
                        self._err(403, "server-side chat storage is disabled on this bind (chats are kept in your browser)",
                                  "storage_disabled", extra=sec)
                        return self._log(403, None, t0)
                    obj, ok = self._read_json_body(n, chat_store_mod.MAX_CHAT_BODY_BYTES, keep_close, t0)
                    if not ok:
                        return
                    try:
                        created = chat_store.create_chat(obj)
                    except chat_store_mod.StoreError as e:
                        return self._send_store_error(e, t0)
                    except OSError as e:
                        sys.stderr.write("bline-router: POST /ui/api/chats failed: %s\n" % type(e).__name__)
                        self._err(500, "chat store write failed", "server_error", extra=sec)
                        return self._log(500, None, t0)
                    self._send(201, created, extra=sec)
                    return self._log(201, None, t0)
                if self.command == "DELETE":
                    if chat_store is None:
                        self._err(403, "server-side chat storage is disabled on this bind (chats are kept in your browser)",
                                  "storage_disabled", extra=sec)
                        return self._log(403, None, t0)
                    try:
                        res = chat_store.clear_chats()
                    except chat_store_mod.StoreError as e:
                        return self._send_store_error(e, t0)
                    except OSError as e:
                        sys.stderr.write("bline-router: DELETE /ui/api/chats failed: %s\n" % type(e).__name__)
                        self._err(500, "chat store clear failed", "server_error", extra=sec)
                        return self._log(500, None, t0)
                    self._send(200, res, extra=sec)
                    return self._log(200, None, t0)
                sec["Allow"] = "GET, HEAD, POST, DELETE"
                self._err(405, "method not allowed", "invalid_request_error", extra=sec)
                return self._log(405, None, t0)

            # /ui/api/chats/<id>
            raw_id = path[len("/ui/api/chats/"):]
            if "/" in raw_id or "%" in raw_id or not chat_store_mod.is_valid_id(raw_id):
                self._err(400, "invalid chat id", "invalid_request_error", extra=sec)
                return self._log(400, None, t0)
            if chat_store is None:
                self._err(403, "server-side chat storage is disabled on this bind (chats are kept in your browser)",
                          "storage_disabled", extra=sec)
                return self._log(403, None, t0)
            if self.command in ("GET", "HEAD"):
                try:
                    doc = chat_store.get_chat(raw_id)
                except chat_store_mod.StoreError as e:
                    return self._send_store_error(e, t0)
                except OSError as e:
                    sys.stderr.write("bline-router: GET /ui/api/chats/<id> failed: %s\n" % type(e).__name__)
                    self._err(500, "chat store read failed", "server_error", extra=sec)
                    return self._log(500, None, t0)
                self._send(200, doc, extra=sec)
                return self._log(200, None, t0)
            if self.command == "PUT":
                obj, ok = self._read_json_body(n, chat_store_mod.MAX_CHAT_BODY_BYTES, keep_close, t0)
                if not ok:
                    return
                try:
                    saved = chat_store.put_chat(raw_id, obj)
                except chat_store_mod.StoreError as e:
                    return self._send_store_error(e, t0)
                except OSError as e:
                    sys.stderr.write("bline-router: PUT /ui/api/chats/<id> failed: %s\n" % type(e).__name__)
                    self._err(500, "chat store write failed", "server_error", extra=sec)
                    return self._log(500, None, t0)
                self._send(200, saved, extra=sec)
                return self._log(200, None, t0)
            if self.command == "DELETE":
                try:
                    res = chat_store.delete_chat(raw_id)
                except chat_store_mod.StoreError as e:
                    return self._send_store_error(e, t0)
                except OSError as e:
                    sys.stderr.write("bline-router: DELETE /ui/api/chats/<id> failed: %s\n" % type(e).__name__)
                    self._err(500, "chat store delete failed", "server_error", extra=sec)
                    return self._log(500, None, t0)
                self._send(200, res, extra=sec)
                return self._log(200, None, t0)
            sec["Allow"] = "GET, HEAD, PUT, DELETE"
            self._err(405, "method not allowed", "invalid_request_error", extra=sec)
            return self._log(405, None, t0)

        def _serve_presets(self, t0, n, keep_close):
            if not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            sec = dict(UI.UI_SECURITY_HEADERS)
            if self.command in ("GET", "HEAD"):
                if chat_store is None:
                    self._send(200, {
                        "schema_version": chat_store_mod.SCHEMA_VERSION,
                        "storage": "browser",
                        "rev": 0,
                        "builtins": [dict(p) for p in chat_store_mod.BUILTIN_PRESETS],
                        "presets": [],
                    }, extra=sec)
                    return self._log(200, None, t0)
                try:
                    payload = chat_store.get_presets()
                except chat_store_mod.StoreError as e:
                    return self._send_store_error(e, t0)
                except OSError as e:
                    sys.stderr.write("bline-router: GET /ui/api/presets failed: %s\n" % type(e).__name__)
                    self._err(500, "presets read failed", "server_error", extra=sec)
                    return self._log(500, None, t0)
                self._send(200, payload, extra=sec)
                return self._log(200, None, t0)
            if self.command == "PUT":
                if chat_store is None:
                    self._err(403, "server-side preset storage is disabled on this bind (presets are kept in your browser)",
                              "storage_disabled", extra=sec)
                    return self._log(403, None, t0)
                obj, ok = self._read_json_body(n, chat_store_mod.MAX_PRESETS_BODY_BYTES, keep_close, t0)
                if not ok:
                    return
                try:
                    payload = chat_store.put_presets(obj)
                except chat_store_mod.StoreError as e:
                    return self._send_store_error(e, t0)
                except OSError as e:
                    sys.stderr.write("bline-router: PUT /ui/api/presets failed: %s\n" % type(e).__name__)
                    self._err(500, "presets write failed", "server_error", extra=sec)
                    return self._log(500, None, t0)
                self._send(200, payload, extra=sec)
                return self._log(200, None, t0)
            sec["Allow"] = "GET, HEAD, PUT"
            self._err(405, "method not allowed", "invalid_request_error", extra=sec)
            return self._log(405, None, t0)

        def _serve_media(self, path, t0, n, keep_close):
            # Auth is always checked BEFORE reading any upload bytes or touching disk.
            if not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            sec = dict(UI.UI_SECURITY_HEADERS)
            if path == "/ui/api/media":
                if self.command != "POST":
                    sec["Allow"] = "POST"
                    self._err(405, "method not allowed", "invalid_request_error", extra=sec)
                    return self._log(405, None, t0)
                if chat_store is None:
                    self._err(403, "server-side media storage is disabled on this bind (media stays in your browser)",
                              "storage_disabled", extra=sec)
                    return self._log(403, None, t0)
                if n <= 0:
                    self._err(400, "image body required", "invalid_request_error", extra=sec)
                    return self._log(400, None, t0)
                if n > chat_store_mod.MAX_MEDIA_BYTES:
                    self._err(413, "image exceeds maximum size (6 MiB)", "invalid_request_error", extra=sec)
                    return self._log(413, None, t0)
                ctype = self.headers.get("Content-Type", "")
                ct_base = ctype.split(";", 1)[0].strip().lower()
                if ct_base in chat_store_mod._DISALLOWED_UPLOAD_MIMES:
                    self._err(415, "only PNG, JPEG, and WebP images are supported", "unsupported_media_type", extra=sec)
                    return self._log(415, None, t0)
                raw = self.rfile.read(n)
                if len(raw) != n:
                    self.close_connection = True
                    return self._log("client-gone", None, t0)
                self.close_connection = keep_close
                raw_name = self.headers.get("X-Filename", "")
                if raw_name:
                    try:
                        raw_name = urllib.parse.unquote(raw_name)
                    except Exception:
                        raw_name = ""
                try:
                    meta = chat_store.put_media(raw, claimed_mime=ctype, name=raw_name)
                except chat_store_mod.StoreError as e:
                    return self._send_store_error(e, t0)
                except OSError as e:
                    sys.stderr.write("bline-router: POST /ui/api/media failed: %s\n" % type(e).__name__)
                    self._err(500, "media store write failed", "server_error", extra=sec)
                    return self._log(500, None, t0)
                st_code = 200 if meta.get("deduplicated") else 201
                self._send(st_code, meta, extra=sec)
                return self._log(st_code, None, t0)

            # GET/HEAD /ui/api/media/<sha256>.<ext>
            if self.command not in ("GET", "HEAD"):
                sec["Allow"] = "GET, HEAD"
                self._err(405, "method not allowed", "invalid_request_error", extra=sec)
                return self._log(405, None, t0)
            raw_name = path[len("/ui/api/media/"):]
            if "/" in raw_name or "\\" in raw_name or "%" in raw_name or not chat_store_mod.is_valid_media_filename(raw_name):
                self._err(400, "invalid media filename", "invalid_request_error", extra=sec)
                return self._log(400, None, t0)
            if chat_store is None:
                self._err(403, "server-side media storage is disabled on this bind (media stays in your browser)",
                          "storage_disabled", extra=sec)
                return self._log(403, None, t0)
            try:
                data, mime = chat_store.get_media(raw_name)
            except chat_store_mod.StoreError as e:
                return self._send_store_error(e, t0)
            except OSError as e:
                sys.stderr.write("bline-router: GET /ui/api/media/<name> failed: %s\n" % type(e).__name__)
                self._err(500, "media store read failed", "server_error", extra=sec)
                return self._log(500, None, t0)
            extra_hdrs = UI.media_security_headers(raw_name) if hasattr(UI, "media_security_headers") else sec
            self._send(200, raw=data, ctype=mime, extra=extra_hdrs)
            return self._log(200, None, t0)

        def _serve_agent(self, path, t0, n):
            # All /ui/api/agent/* routes check Bearer _authorized() BEFORE reading any body.
            # Default OFF: when agent is None, every /ui/api/agent/* route refuses with 403.
            if not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            sec = dict(UI.UI_SECURITY_HEADERS)
            if agent is None:
                self._send(403, {"error": {"message": "agent tools are disabled; configure agent.json to enable",
                                           "type": "agent_disabled", "code": 403}}, extra=sec)
                return self._log(403, None, t0)
            if path == "/ui/api/agent/config":
                if self.command not in ("GET", "HEAD"):
                    sec["Allow"] = "GET, HEAD"
                    self._send(405, {"error": {"message": "agent config is read-only", "type": "invalid_request_error", "code": 405}}, extra=sec)
                    return self._log(405, None, t0)
                cfg = agent.public_config()
                if agent_web is not None:
                    tools = cfg.get("tools")
                    if isinstance(tools, dict):
                        tools.update(agent_web.public_capabilities())
                        tools["run_code"] = False
                        cfg["tools"] = tools
                self._send(200, cfg, extra=sec)
                return self._log(200, None, t0)
            if self.command != "POST":
                sec["Allow"] = "POST"
                self._send(405, {"error": {"message": "use POST", "type": "invalid_request_error", "code": 405}}, extra=sec)
                return self._log(405, None, t0)
            if path in ("/ui/api/agent/approve", "/ui/api/agent/stop"):
                if n <= 0 or n > 4096:
                    self._send(400, {"error": {"message": "invalid or oversized control payload", "type": "invalid_request_error", "code": 400}}, extra=sec)
                    return self._log(400, None, t0)
                raw = self.rfile.read(n)
                if len(raw) != n:
                    self.close_connection = True
                    return self._log("client-gone", None, t0)
                try:
                    body_obj = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    self._send(400, {"error": {"message": "invalid JSON body", "type": "invalid_request_error", "code": 400}}, extra=sec)
                    return self._log(400, None, t0)
                if not isinstance(body_obj, dict):
                    self._send(400, {"error": {"message": "JSON object expected", "type": "invalid_request_error", "code": 400}}, extra=sec)
                    return self._log(400, None, t0)
                if path == "/ui/api/agent/approve":
                    st, payload = agent.decide_approval(body_obj.get("approval_id"), body_obj.get("decision"))
                else:
                    st, payload = agent.stop_turn(body_obj.get("turn_id"))
                self._send(st, payload, extra=sec)
                return self._log(st, None, t0)
            if path == "/ui/api/agent/turn":
                max_turn = AGENT_TURN_MAX_BODY if MAX_BODY < 0 else min(AGENT_TURN_MAX_BODY, MAX_BODY)
                if n <= 0 or n > max_turn:
                    st = 413 if n > max_turn else 400
                    self._send(st, {"error": {"message": "agent turn body missing or exceeds %s limit"
                                                          % turn_limit_text(max_turn),
                                              "type": "invalid_request_error", "code": st}}, extra=sec)
                    return self._log(st, None, t0)
                raw = self.rfile.read(n)
                if len(raw) != n:
                    self.close_connection = True
                    return self._log("client-gone", None, t0)
                try:
                    body_obj = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    self._send(400, {"error": {"message": "invalid JSON body", "type": "invalid_request_error", "code": 400}}, extra=sec)
                    return self._log(400, None, t0)
                started = [False]

                def emit_raw(chunk):
                    if not started[0]:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Connection", "close")
                        for k, v in sec.items():
                            self.send_header(k, v)
                        self.end_headers()
                        self.close_connection = True
                        started[0] = True
                    self.wfile.write(chunk)
                    self.wfile.flush()

                if agent_web is not None and isinstance(body_obj, dict) and body_obj.get("mode") == "ask":
                    agent_web.ensure_mcp_registered(agent)   # lazy: first Ask turn only, zero procs before it
                st, err_obj = agent.run_turn(body_obj, emit_raw)
                if not started[0]:
                    self._send(st, err_obj, extra=sec)
                    return self._log(st, None, t0)
                return self._log(200, "agent", t0)
            self._err(404, "not found", "NotFoundError")
            return self._log(404, None, t0)

        def _serve_skills(self, path, t0):
            # Opt-in read-only SKILL.md catalog & loader. Bearer auth checked BEFORE anything else.
            if not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            hdrs = dict(UI.UI_SECURITY_HEADERS)
            if agent_web is None or not agent_web.config.skills_enabled or agent_web.skills is None:
                self._err(403, "skills are disabled; enable skills_enabled in agent.json", "agent_disabled", hdrs)
                return self._log(403, None, t0)
            if path in ("/ui/api/skills", "/ui/api/skills/"):
                items = agent_web.skills.list_skills(api_key=key)
                self._send(200, {"enabled": True, "skills": items}, extra=hdrs)
                return self._log(200, None, t0)
            raw_slug = urllib.parse.unquote(path[len("/ui/api/skills/"):])
            try:
                sk = agent_web.skills.load_skill(raw_slug, api_key=key)
            except agent_web_mod.SkillError as exc:
                st = 404 if exc.code in ("not_found", "skills_missing") else 400
                self._err(st, exc.message, exc.code, hdrs)
                return self._log(st, None, t0)
            self._send(200, sk, extra=hdrs)
            return self._log(200, None, t0)

        def do_GET(self): self._handle()
        def do_POST(self): self._handle()
        def do_PUT(self): self._handle()
        def do_DELETE(self): self._handle()
        def do_HEAD(self): self._handle()
        def do_OPTIONS(self): self._handle()

        def _handle(self):
            t0 = time.monotonic()
            path = self.path.split("?")[0]
            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                return self._err(411, "send a Content-Length (chunked request bodies are not supported)",
                                 "invalid_request_error")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or (MAX_BODY >= 0 and n > MAX_BODY):
                self.close_connection = True
                return self._err(413, "request body too large or length invalid", "invalid_request_error")
            # Answers that do not need the body: the body is not read (never before the key is checked), so the
            # connection is closed after them when one was announced.
            keep_close = self.close_connection
            if n:
                self.close_connection = True
            if path in ("/health", "/ping"):
                up = any(b.up for b in pool.backends)
                if up:
                    self._send(200, {"status": "ok"})
                    return self._log(200, None, t0)
                life = getattr(pool, "lifecycle", None)
                if life is not None and life.enabled:
                    if any(b.state == "waking" for b in pool.backends):
                        self._send(200, {"status": "waking"})
                        return self._log(200, None, t0)
                    if any(b.state in ("sleeping", "unloading") for b in pool.backends):
                        self._send(200, {"status": "sleeping"})
                        return self._log(200, None, t0)
                self._send(503, {"status": "no healthy copy"})
                return self._log(503, None, t0)
            if self.command == "OPTIONS" and not path.startswith("/v1/"):
                allow = ("GET, POST, PUT, DELETE, HEAD, OPTIONS"
                         if (path == "/ui/api/chats" or path.startswith("/ui/api/chats/") or path == "/ui/api/presets")
                         else "GET, POST, HEAD, OPTIONS")
                return self._send(204, raw=b"", extra={"Allow": allow})
            if path == "/" and ui_on and self.command in ("GET", "HEAD"):
                hdrs = dict(UI.UI_SECURITY_HEADERS)
                hdrs["Location"] = "/ui"
                self._send(302, raw=b"", ctype="text/plain; charset=utf-8", extra=hdrs)
                return self._log(302, None, t0)
            if path.startswith("/ui/assets/") and ui_on and self.command in ("GET", "HEAD"):
                return self._serve_ui_asset(path[len("/ui/assets/"):], t0)
            if path in ("/ui", "/ui/", "/ui/api/status", "/ui/api/models") and ui_on and self.command in ("GET", "HEAD"):
                if path == "/ui/api/status" or path == "/ui/api/models":
                    if not self._authorized():   # both JSON payloads stay behind the key (status names the
                        self._err(401, "invalid or missing API key", "authentication_error",   # key's path, models none)
                                  {"WWW-Authenticate": "Bearer"})
                        return self._log(401, None, t0)
                    return (self._serve_status if path == "/ui/api/status" else self._serve_models)(t0)
                return self._serve_ui(t0)        # before the key check: the shell itself holds no secrets
            if (path == "/ui/api/chats" or path.startswith("/ui/api/chats/")) and ui_on and chat_store_mod is not None:
                return self._serve_chats(path, t0, n, keep_close)
            if (path == "/ui/api/media" or path.startswith("/ui/api/media/")) and ui_on and chat_store_mod is not None:
                return self._serve_media(path, t0, n, keep_close)
            if path == "/ui/api/presets" and ui_on and chat_store_mod is not None:
                return self._serve_presets(t0, n, keep_close)
            if path in ("/ui/api/agent/config", "/ui/api/agent/turn", "/ui/api/agent/approve", "/ui/api/agent/stop") and ui_on:
                return self._serve_agent(path, t0, n)
            if (path == "/ui/api/skills" or path.startswith("/ui/api/skills/")) and ui_on and self.command in ("GET", "HEAD"):
                return self._serve_skills(path, t0)
            if path == "/ui/api/bench" and bench is not None and self.command in ("GET", "HEAD", "POST"):
                if not self._authorized():
                    self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                    return self._log(401, None, t0)
                return self._serve_bench(t0, n)
            if path == "/ui/api/metrics" and metrics is not None and self.command in ("GET", "HEAD"):
                if not self._authorized():   # checked before anything is read or sampled
                    self._err(401, "invalid or missing API key", "authentication_error", {"WWW-Authenticate": "Bearer"})
                    return self._log(401, None, t0)
                return self._serve_metrics(t0)
            if not path.startswith("/v1/") and path not in ("/router/status", "/router/sleep", "/router/wake"):
                self._err(404, "not found", "NotFoundError")
                return self._log(404, None, t0)
            # OPTIONS (a CORS preflight) carries no key; the copy answers it before its own key check
            if self.command != "OPTIONS" and not self._authorized():
                self._err(401, "invalid or missing API key", "authentication_error",
                          {"WWW-Authenticate": "Bearer"})
                return self._log(401, None, t0)
            life = getattr(pool, "lifecycle", None)
            life_on = life is not None and life.enabled
            if path == "/router/status":
                self._send(200, {"copies": [b.public(include_lifecycle=life_on) for b in pool.backends], "waiting": pool.waiting})
                return self._log(200, None, t0)
            if path in ("/router/sleep", "/router/wake"):
                if not life_on:
                    self._err(404, "not found", "NotFoundError")
                    return self._log(404, None, t0)
                if self.command != "POST":
                    self._err(405, "use POST", "invalid_request_error", {"Allow": "POST"})
                    return self._log(405, None, t0)
                if path == "/router/sleep":
                    res = pool.sleep_all(reason="manual")
                    self._send(200, {"unloaded": res, "copies": [b.public(include_lifecycle=True) for b in pool.backends]})
                    return self._log(200, None, t0)
                ok, detail = pool.wake_any()
                if ok:
                    self._send(200, {"status": "ready", "copies": [b.public(include_lifecycle=True) for b in pool.backends]})
                    return self._log(200, None, t0)
                self._err(503, "failed to wake sleeping copy: %s" % detail, "server_error", {"Retry-After": "5"})
                return self._log(503, None, t0)
            body = self.rfile.read(n) if n else b""
            if len(body) != n:   # the client went away while sending
                self.close_connection = True
                return self._log("client-gone", None, t0)
            self.close_connection = keep_close
            # While all copies are sleeping/unloading/waking, answer cheap metadata / CORS preflight without
            # waking GPU copies (clients like Open WebUI, Codex, and /ui poll /v1/models frequently).
            if life_on and not any(b.up for b in pool.backends):
                state_hdr = "waking" if any(b.state == "waking" for b in pool.backends) else "sleeping"
                if self.command == "OPTIONS":
                    self._send(204, raw=b"", extra={"Allow": "GET, POST, HEAD, OPTIONS",
                                                    "Access-Control-Allow-Origin": "*",
                                                    "Access-Control-Allow-Headers": "Authorization, Content-Type, x-api-key",
                                                    "X-BLine-State": state_hdr})
                    return self._log(204, None, t0)
                if self.command in ("GET", "HEAD") and path == "/v1/models":
                    raw, ctype = life.cached_models_response()
                    self._send(200, raw=raw, ctype=ctype, extra={"X-BLine-State": state_hdr})
                    return self._log(200, "cache", t0)
                if self.command in ("GET", "HEAD") and path.startswith("/v1/models/"):
                    mid = urllib.parse.unquote(path[len("/v1/models/"):])
                    st_m, raw, ctype = life.cached_model_by_id(mid)
                    self._send(st_m, raw=raw, ctype=ctype, extra={"X-BLine-State": state_hdr})
                    return self._log(st_m, "cache", t0)
            skey = sticky_key(path, body) if self.command == "POST" and body else None
            capped = self.command == "POST"
            allow_wake = life_on and self.command == "POST"
            tried = set()
            while True:
                b, why = pool.acquire(skey, args.queue_timeout, tried, capped, allow_wake=allow_wake)
                if b is None:
                    if why == "wake_timeout":
                        self._err(503, "timed out waiting for sleeping model to reload", "server_error",
                                  {"Retry-After": "5"})
                        return self._log(503, None, t0)
                    if why == "wake_failed":
                        self._err(503, "failed to wake sleeping model copy", "server_error",
                                  {"Retry-After": "5"})
                        return self._log(503, None, t0)
                    if why == "down" and not tried:
                        self._err(503, "no healthy copy; the supervisor is restarting them", "server_error",
                                  {"Retry-After": "5"})
                        return self._log(503, None, t0)
                    if why == "busy":
                        self._err(429, "all copies are full; try again shortly", "rate_limit_error",
                                  {"Retry-After": "5"})
                        return self._log(429, None, t0)
                    self._err(502, "the copies did not answer", "server_error")
                    return self._log(502, None, t0)
                done = self._forward(b, body, t0)
                if done:
                    return
                tried.add(b)   # nothing was sent to the client: try another copy

        def _forward(self, b, body, t0):
            """Proxies to b. Returns True when the request is finished (answered or client gone), False to retry."""
            conn = None
            sent = False      # the whole request went to the copy: from here on it may have run, so it is not retried
            started = False   # the status line went to the client
            writing = False   # True while we write to the client (an error then is the client's, not the copy's)
            ok = True
            released = False
            port = b.url.rsplit(":", 1)[1]
            try:
                conn = http.client.HTTPConnection(b.host, b.port, timeout=args.connect_timeout)
                conn.connect()
                conn.sock.settimeout(args.read_timeout)
                hdrs = {k: v for k, v in self.headers.items() if k.lower() not in DROP_REQ}
                if body or self.command == "POST":
                    hdrs["Content-Length"] = str(len(body))
                conn.request(self.command, self.path, body=body or None, headers=hdrs)
                sent = True
                resp = conn.getresponse()
                self.send_response(resp.status, resp.reason)
                clen = resp.getheader("Content-Length")
                for k, v in resp.getheaders():
                    if k.lower() in DROP_RESP:
                        continue
                    self.send_header(k, v)
                if clen is not None:
                    self.send_header("Content-Length", clen)
                    stream_close = False
                else:
                    # EOF-delimited: a stream (SSE) of unknown length
                    self.send_header("Connection", "close")
                    stream_close = True
                writing = True
                self.end_headers()
                writing = False
                started = True
                if self.command != "HEAD":
                    life = getattr(pool, "lifecycle", None)
                    cache_models = (life is not None and life.enabled and self.command == "GET"
                                    and self.path.split("?")[0] == "/v1/models" and resp.status == 200)
                    cached_chunks = [] if cache_models else None
                    while True:
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        if cached_chunks is not None:
                            cached_chunks.append(chunk)
                        if resp.isclosed() and not released:
                            # the copy has sent its whole answer: its slot is free now, before the last bytes reach the client.
                            # Released after the write, a client that already holds the full answer could still see the
                            # slot in use (a status read right after a reply raced the release).
                            released = True
                            pool.release(b, served=True)
                        writing = True
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        writing = False
                    if not stream_close and resp.length:   # the copy closed before the length it announced
                        raise http.client.IncompleteRead(b"", resp.length)
                    if cached_chunks:
                        life.update_models_cache(b"".join(cached_chunks),
                                                 resp.getheader("Content-Type") or "application/json")
                if stream_close:
                    self.close_connection = True
                self._log(resp.status, port, t0)
                return True
            except (OSError, http.client.HTTPException) as e:
                if writing:   # any write error towards the client (a reset, a timeout) is the client's, not the copy's
                    self.close_connection = True
                    self._log("client-gone", port, t0)
                    return True
                ok = False
                pool.mark_down(b, ("cut: " if started else "") + type(e).__name__)
                if started:   # cut mid-answer: nothing more to send; the client sees the answer end
                    self.close_connection = True
                    self._log("cut", port, t0)
                    return True
                if sent:      # the copy had the whole request and failed: not sent again (it may have run, or caused it)
                    try:
                        self._err(502, "the copy failed while answering; not retried", "server_error")
                    except OSError:
                        self.close_connection = True
                    self._log(502, port, t0)
                    return True
                return False  # it never got the request (refused, reset while sending): another copy may take it
            finally:
                if conn is not None:
                    conn.close()
                if not released:
                    pool.release(b, served=ok)

    def shutdown_resources():
        """Tear down everything this handler started, so a SIGTERM (bline-ctl.sh stop) leaves no orphan behind:
        a running agent turn and its grep worker children (agent.close), the MCP stdio children
        (agent_web.close), a running benchmark (BenchRunner.stop, then its whole process
        group - the child is started with start_new_session=True, so terminating it alone can leave its own
        children running) and the metrics sampler thread (metrics.stop). Every step has its own try/except: one
        failure never stops the others from being cleaned up. Called from main()'s finally:."""
        def _step(what, fn):
            if fn is None:
                return
            try:
                fn()
            except Exception as e:   # the type only: the message could carry a path or a key fragment
                sys.stderr.write("bline-router: shutdown: %s failed: %s\n" % (what, type(e).__name__))
                sys.stderr.flush()

        def _killpg_quiet(pgid, sig):
            """Signal a whole process group. A group whose last member is already reaped is the outcome asked for,
            not a failure: os.killpg then raises ProcessLookupError (ESRCH), and logging that on every clean stop
            buries the one shutdown line that matters."""
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                pass

        def _stop_bench():
            if bench is None:
                return
            pgid = None
            proc = getattr(bench, "proc", None)
            pid = getattr(proc, "pid", None)
            if proc is not None and pid is not None and proc.poll() is None:
                # a benchmark that already exited has no group left to signal; polling here is what keeps the
                # SIGKILL below from meeting an empty group on every normal stop
                try:
                    pgid = os.getpgid(pid)   # its own session leader, so its group is its pid
                except OSError:
                    pgid = None
            if pgid is not None:
                _killpg_quiet(pgid, signal.SIGTERM)
            _step("bench.stop", bench.stop)
            # anything the benchmark spawned in that session is gone with it (the leader is reaped by stop())
            if pgid is not None:
                _killpg_quiet(pgid, signal.SIGKILL)

        # N2: the agent's grep worker is a child of THIS process and its turn runs on a daemon handler
        # thread that never reaches its own finally:, so close() has to run before anything else that
        # could outlive it (agent_web.close, the benchmark group, the metrics thread).
        _step("agent.close", agent.close if agent is not None else None)
        _step("agent_web.close", agent_web.close if agent_web is not None else None)
        _step("bench", _stop_bench)
        _step("metrics.stop", metrics.stop if metrics is not None else None)

    H.shutdown_resources = staticmethod(shutdown_resources)
    return H


def health_loop(pool, interval, stop, tracker=None, api_key=None):
    life = getattr(pool, "lifecycle", None)
    while not stop.is_set():
        for b in pool.backends:
            if b.state in ("sleeping", "unloading", "waking"):
                continue
            try:
                c = http.client.HTTPConnection(b.host, b.port, timeout=3)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                c.close()
                healthy = r.status == 200
                pool.health_result(b, healthy, "health %d" % r.status)
                if not healthy:
                    b.metrics = None
                else:
                    if life is not None and life.enabled and not life.has_models_cache():
                        life.prime_models_cache(b, api_key=api_key)
                    if tracker is not None:
                        # a copy answering /health without /metrics (a 404) is still healthy: the scrape just
                        # reports failure, its metric fields go null, nothing here changes its health
                        ok, metrics = UI.scrape_copy_metrics(b.host, b.port)
                        b.metrics = metrics if ok else None
                        if ok:
                            tracker.update(b.name, metrics, time.monotonic())
            except (OSError, http.client.HTTPException) as e:
                b.metrics = None
                pool.health_result(b, False, type(e).__name__)
        stop.wait(interval)


def idle_unload_loop(pool, stop):
    life = getattr(pool, "lifecycle", None)
    if life is None or life.idle_unload_s <= 0.0:
        return
    tick = min(1.0, max(0.05, life.idle_unload_s / 4.0))
    while not stop.wait(tick):
        pool.sweep_idle()


def add_lifecycle_args(ap):
    """Shared CLI flags for bline-router.py and bline-ui.py (default OFF)."""
    ap.add_argument("--idle-unload-s", type=float, default=None,
                    help="seconds of zero active requests before unloading a backend copy (0 = off; env BLINE_IDLE_UNLOAD_S)")
    ap.add_argument("--lazy-start", action="store_true", default=False,
                    help="start with backend copies sleeping until the first inference request arrives (env BLINE_LAZY_START=1)")
    ap.add_argument("--wake-timeout", type=float, default=None,
                    help="seconds an incoming request waits for a sleeping backend copy to reload (default 300; env BLINE_WAKE_TIMEOUT)")
    ap.add_argument("--served-model", default=None,
                    help="model id served in /v1/models before any copy has loaded (lazy-start fallback)")
    ap.add_argument("--ctl-script", default=None,
                    help="path to scripts/bline-ctl.sh used for sleep/wake (default <repo>/scripts/bline-ctl.sh when lifecycle is on)")
    ap.add_argument("--wake-cmd", default=None,
                    help="custom argv template to wake a copy (shlex-split, no shell; placeholders {name} {port} {host} {url})")
    ap.add_argument("--unload-cmd", default=None,
                    help="custom argv template to unload a copy (shlex-split, no shell; placeholders {name} {port} {host} {url})")


def build_lifecycle(args, ap, api_key=None):
    idle_s = args.idle_unload_s
    if idle_s is None:
        env_idle = (os.environ.get("BLINE_IDLE_UNLOAD_S") or "").strip()
        if env_idle and env_idle.lower() != "off":
            try:
                idle_s = float(env_idle)
            except ValueError:
                ap.error("BLINE_IDLE_UNLOAD_S must be a non-negative number of seconds")
        else:
            idle_s = 0.0
    if idle_s < 0:
        ap.error("--idle-unload-s must be >= 0")
    lazy = bool(args.lazy_start or os.environ.get("BLINE_LAZY_START") == "1")
    wake_t = args.wake_timeout
    if wake_t is None:
        env_wt = (os.environ.get("BLINE_WAKE_TIMEOUT") or "").strip()
        if env_wt:
            try:
                wake_t = float(env_wt)
            except ValueError:
                ap.error("BLINE_WAKE_TIMEOUT must be a positive number of seconds")
        else:
            wake_t = 300.0
    if wake_t <= 0:
        ap.error("--wake-timeout must be > 0")
    ctl = args.ctl_script
    if (idle_s > 0 or lazy) and not ctl and not (args.wake_cmd and args.unload_cmd):
        default_ctl = os.path.join(HERE, "bline-ctl.sh")
        if os.path.isfile(default_ctl):
            ctl = default_ctl
    served = args.served_model or os.environ.get("BLINE_SERVED_NAME") or None
    bline_home = getattr(args, "bline_home", None) or os.environ.get("BLINE_HOME")
    return LifecycleController(
        idle_unload_s=idle_s,
        lazy_start=lazy,
        wake_timeout=wake_t,
        ctl_script=ctl,
        bline_home=bline_home,
        wake_cmd=args.wake_cmd,
        unload_cmd=args.unload_cmd,
        served_model=served,
        api_key=api_key,
    )


def main():
    ap = argparse.ArgumentParser(description="One port in front of several B-Line servers.")
    ap.add_argument("--listen", default="127.0.0.1:8000", help="HOST:PORT to listen on")
    ap.add_argument("--backend", action="append", default=[], help="a copy's base URL (repeat)")
    ap.add_argument("--key-file", help="file with the API key (one line); needed unless --no-auth")
    ap.add_argument("--no-auth", action="store_true", help="do not check a key (only on a trusted local port)")
    ap.add_argument("--max-inflight", type=int, default=16, help="requests at once per copy (its slots)")
    ap.add_argument("--max-queue", type=int, default=64, help="requests allowed to wait when all copies are full")
    ap.add_argument("--queue-timeout", type=float, default=30.0, help="seconds a request waits before 429")
    ap.add_argument("--health-interval", type=float, default=5.0)
    ap.add_argument("--health-fails", type=int, default=2, help="failed checks in a row before a copy is skipped")
    ap.add_argument("--sticky-max", type=int, default=20000, help="conversations remembered")
    ap.add_argument("--connect-timeout", type=float, default=5.0)
    ap.add_argument("--read-timeout", type=float, default=3600.0, help="seconds a copy may stay silent mid-answer")
    ap.add_argument("--client-timeout", type=float, default=120.0,
                    help="seconds a client may stay silent while sending, or not read while we write")
    ap.add_argument("--ui-path", default=os.path.join(HERE, "ui", "index.html"),
                    help="the dashboard shell served on /ui (default: the repo's scripts/ui/index.html)")
    ap.add_argument("--key-file-display", default=None,
                    help="key file path shown by /ui/api/status (the path only, never its content); default --key-file")
    ap.add_argument("--api-base", default=None, help="API base URL shown by /ui/api/status; default http://<listen>/v1")
    ap.add_argument("--sysfs", default="/sys", help="sysfs root to read GPU hwmon from (empty string disables)")
    ap.add_argument("--procfs", default="/proc",
                    help="proc root the Metrics tab reads the cards' VRAM use from (DRM fdinfo; empty string disables)")
    ap.add_argument("--metrics-interval", type=float, default=None,
                    help="seconds between the Metrics tab's samples (default 2; 0.2-60)")
    ap.add_argument("--metrics-idle", type=float, default=None,
                    help="seconds after the last read of /ui/api/metrics before its sampling stops (default 30; 1-3600)")
    ap.add_argument("--metrics-coarse", type=float, default=None,
                    help="seconds per reading of the Metrics tab's last-hour view (default 10; never below --metrics-interval)")
    ap.add_argument("--no-ui", action="store_true", help="do not serve /ui and its /ui/api routes (status, models, bench, metrics, chats, media, presets)")
    ap.add_argument("--bench-bin", default=None, help="the xenithium-bench binary the Benchmark tab runs (default <repo>/build/xenithium-bench)")
    ap.add_argument("--bench-runs", default=None, help="where its runs go (default $XEN_BENCH_RUNS, else ~/.xenithium/bench/runs)")
    ap.add_argument("--bline-home", default=None, help="B-Line state folder for chats/, presets.json and the optional agent.json (default $BLINE_HOME, else ~/.local/share/bline)")
    ap.add_argument("--chat-storage", choices=("auto", "disk", "browser"), default="auto",
                    help="chat persistence mode: auto (disk on loopback, browser-local on non-loopback), disk, or browser")
    ap.add_argument("--agent-config", default=None, help="opt-in agent.json path (OFF by default when absent)")
    ap.add_argument("--agent-keepalive", type=float, default=None, help=argparse.SUPPRESS)
    add_lifecycle_args(ap)
    args = ap.parse_args()
    if args.key_file_display is None:
        args.key_file_display = args.key_file
    if args.api_base is None:
        args.api_base = "http://%s/v1" % args.listen
    if not args.backend:
        ap.error("at least one --backend")
    key = None
    if not args.no_auth:
        if not args.key_file:
            ap.error("--key-file (or --no-auth)")
        try:
            key = open(args.key_file).read().strip()
        except OSError as e:
            raise SystemExit("bline-router: cannot read the key file: %s" % e.strerror)
        if not key:
            raise SystemExit("bline-router: the key file is empty; refusing to start without the key")
    host, _, port = args.listen.rpartition(":")
    if not port.isdigit() or not host or ":" in host:
        ap.error("--listen HOST:PORT with an IPv4 address or name, e.g. 127.0.0.1:8000")
    if key is None and host not in ("127.0.0.1", "localhost"):
        ap.error("--no-auth only on 127.0.0.1 (anything else would be open to the network without a key)")
    lifecycle = build_lifecycle(args, ap, api_key=key)
    stop = threading.Event()
    pool = Pool([Backend(u, "copy%d" % (i + 1), initial_sleeping=lifecycle.lazy_start)
                 for i, u in enumerate(args.backend)],
                args.max_inflight, args.max_queue, args.sticky_max, args.health_fails,
                lifecycle=lifecycle if lifecycle.enabled else None, stop_event=stop)
    # the same id ("copy1"...) keys the tracker samples and the /ui/api/status copies, so decode_tps lines up
    tracker = UI.MetricsTracker() if UI is not None else None
    threading.Thread(target=health_loop, args=(pool, args.health_interval, stop, tracker, key), daemon=True).start()
    if lifecycle.idle_unload_s > 0.0:
        threading.Thread(target=idle_unload_loop, args=(pool, stop), daemon=True).start()
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 256
    handler_cls = make_handler(pool, key, args, tracker)
    srv = ThreadingHTTPServer((host, int(port)), handler_cls)
    if MAX_BODY < 0:
        sys.stderr.write("bline-router: WARNING: XEN_ROUTER_MAX_BODY=-1 forwards request bodies with no size cap: "
                         "a large upload is read into router memory in full (the key is checked first, but any "
                         "authenticated client can still fill it). Set a cap, or make sure an outer proxy or the "
                         "backend caps the body.\n")
    sys.stderr.write("bline-router: listening on %s, %d copies, key %s\n"
                     % (args.listen, len(pool.backends), "on" if key else "OFF"))
    if lifecycle.enabled:
        sys.stderr.write("bline-router: idle unload %s, lazy-start %s, wake-timeout %.0fs\n"
                         % (("%.0fs" % lifecycle.idle_unload_s) if lifecycle.idle_unload_s > 0 else "off",
                            "on" if lifecycle.lazy_start else "off", lifecycle.wake_timeout))
    sys.stderr.flush()
    # SIGTERM (bline-ctl.sh stop) and SIGINT end serve_forever() cleanly and tear the children down. shutdown()
    # must not run on the thread inside serve_forever() (it waits for that very loop), so one daemon thread does
    # it; the Event makes a second signal a no-op instead of a second thread.
    asked = threading.Event()

    def _ask_shutdown(signum=None, frame=None):
        if asked.is_set():
            return
        asked.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _ask_shutdown)
        except (ValueError, OSError):
            pass   # not the main thread, or the signal is unavailable: the KeyboardInterrupt path still works
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        shutdown = getattr(handler_cls, "shutdown_resources", None)
        if shutdown is not None:
            try:
                shutdown()
            except Exception as e:
                sys.stderr.write("bline-router: shutdown_resources failed: %s\n" % type(e).__name__)
                sys.stderr.flush()
        srv.server_close()


if __name__ == "__main__":
    main()
