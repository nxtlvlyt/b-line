#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-ui.py - the single-copy B-Line UI and proxy: one browser port for the dashboard (/ui), the
# status JSON (/ui/api/status, mode "single"), the model picker JSON (/ui/api/models), the Benchmark tab's
# /ui/api/bench (xenithium-bench's quick suite against this port), the Metrics tab's /ui/api/metrics, /health, and the
# OpenAI passthrough /v1/* (streaming SSE byte-for-byte) to the one copy given by --backend. Python 3
# standard library only. /ui/api/models is served by the shared bline-router.py handler this file
# reuses, behind the same Bearer _authorized() check as /ui/api/status.
#
#   python3 -I scripts/bline-ui.py --listen 127.0.0.1:8001 \
#       --backend http://127.0.0.1:8000 --key-file KEY
#
# It reuses bline-router.py's Backend/Pool/make_handler and bline_ui_lib.py, loaded via importlib.util
# rooted at this file's directory (sys.dont_write_bytecode=True): under `python3 -I` the sys.path
# does not find repo-local siblings. The only difference from the router is what /ui/api/status
# reports: mode "single" for one copy, and a Pool of one never needs stickiness (sticky_max=1).
#
# Refuses to start when --listen is not on the loopback without --key-file (exit 2, one plain line).
# With --key-file the key is read from the file, never from argv, and never printed or logged.
# Logs one line per request (method, path, status, copy, seconds) - never bodies, headers or keys.
import argparse
import importlib.util
import os
import signal
import sys
import threading
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
UI_PORT = 8001   # install.sh: the copy keeps --port 8000, the single-copy UI takes PORT+1 on the loopback


def load_sibling(module_name, filename):
    """Load a sibling module from this script's own directory via importlib.util - the rooting that
    works under `python3 -I`, where sys.path cannot find repo-local modules."""
    sys.dont_write_bytecode = True
    path = os.path.join(HERE, filename)
    if not os.path.isfile(path):
        raise SystemExit("bline-ui: %s is not installed next to this script" % filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


UI = load_sibling("bline_ui_lib", "bline_ui_lib.py")
ROUTER = load_sibling("bline_router", "bline-router.py")


class _SingleMode:
    """The router's view of the UI library: every attribute passes through to the real lib, but the
    status payload says mode "single" (the router's handler builds it with "router")."""

    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def build_status_payload(self, mode, *a, **kw):
        return self._lib.build_status_payload("single", *a, **kw)


def main():
    ap = argparse.ArgumentParser(description="One browser port in front of one B-Line server (UI + proxy).")
    ap.add_argument("--listen", default="127.0.0.1:%d" % UI_PORT, help="HOST:PORT to listen on")
    ap.add_argument("--backend", required=True, help="the copy's base URL, http://host:port")
    ap.add_argument("--key-file", help="file with the API key (one line); required when --listen is not the loopback")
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
    ap.add_argument("--ui-path", default=os.path.join(HERE, "ui", "index.html"),
                    help="the dashboard shell served on /ui (default: the repo's scripts/ui/index.html)")
    ap.add_argument("--key-file-display", default=None,
                    help="key file path shown by /ui/api/status (the path only, never its content); default --key-file")
    ap.add_argument("--health-interval", type=float, default=5.0)
    ap.add_argument("--health-fails", type=int, default=2, help="failed checks in a row before the copy is skipped")
    ap.add_argument("--max-inflight", type=int, default=16, help="requests at once on the copy (its slots)")
    ap.add_argument("--max-queue", type=int, default=64, help="requests allowed to wait when the copy is full")
    ap.add_argument("--queue-timeout", type=float, default=30.0, help="seconds a request waits before 429")
    ap.add_argument("--connect-timeout", type=float, default=5.0)
    ap.add_argument("--read-timeout", type=float, default=3600.0, help="seconds the copy may stay silent mid-answer")
    ap.add_argument("--client-timeout", type=float, default=120.0, help="seconds a silent client is dropped after")
    ap.add_argument("--no-ui", action="store_true", help="do not serve /ui and its /ui/api routes (status, models, bench, metrics, chats, presets)")
    ap.add_argument("--bench-bin", default=None, help="the xenithium-bench binary the Benchmark tab runs (default <repo>/build/xenithium-bench)")
    ap.add_argument("--bench-runs", default=None, help="where its runs go (default $XEN_BENCH_RUNS, else ~/.xenithium/bench/runs)")
    ap.add_argument("--bline-home", default=None, help="B-Line state folder for chats/, presets.json, the optional agent.json and skills/ (default $BLINE_HOME, else ~/.local/share/bline)")
    ap.add_argument("--chat-storage", choices=("auto", "disk", "browser"), default="auto",
                    help="chat persistence mode: auto (disk on loopback, browser-local on non-loopback), disk, or browser")
    ap.add_argument("--agent-config", default=None, help="opt-in agent.json path (OFF by default when absent)")
    ap.add_argument("--agent-keepalive", type=float, default=None, help=argparse.SUPPRESS)
    ROUTER.add_lifecycle_args(ap)
    args = ap.parse_args()
    host, _, port = args.listen.rpartition(":")
    if not port.isdigit() or not host or ":" in host:
        ap.error("--listen HOST:PORT with an IPv4 address or name, e.g. 127.0.0.1:%d" % UI_PORT)
    if host not in ("127.0.0.1", "localhost") and not args.key_file:
        sys.stderr.write("bline-ui: refusing to start on %s without --key-file: the port would be open to the network\n"
                         % (args.listen,))
        sys.exit(2)
    args.listen = "%s:%s" % (host, port)
    key = None
    if args.key_file:
        try:
            with open(args.key_file, encoding="utf-8") as fh:
                key = fh.read().strip()
        except OSError as e:
            raise SystemExit("bline-ui: cannot read the key file: %s" % e.strerror)
        if not key:
            raise SystemExit("bline-ui: the key file is empty; refusing to start without the key")
    if args.key_file_display is None:
        args.key_file_display = args.key_file
    if args.api_base is None:
        args.api_base = "http://%s/v1" % args.listen
    # one copy, keyed "copy1" like the router's, so the tracker samples and the status copies line up.
    # sticky_max=1: with a single backend the sticky map only ever needs to hold its pin to it.
    lifecycle = ROUTER.build_lifecycle(args, ap, api_key=key)
    stop = threading.Event()
    pool = ROUTER.Pool([ROUTER.Backend(args.backend, "copy1", initial_sleeping=lifecycle.lazy_start)],
                       args.max_inflight, args.max_queue, 1, args.health_fails,
                       lifecycle=lifecycle if lifecycle.enabled else None, stop_event=stop)
    ROUTER.UI = _SingleMode(ROUTER.UI if ROUTER.UI is not None else UI)   # /ui/api/status reports "single"
    tracker = UI.MetricsTracker()
    threading.Thread(target=ROUTER.health_loop, args=(pool, args.health_interval, stop, tracker, key), daemon=True).start()
    if lifecycle.idle_unload_s > 0.0:
        threading.Thread(target=ROUTER.idle_unload_loop, args=(pool, stop), daemon=True).start()
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 256
    handler_cls = ROUTER.make_handler(pool, key, args, tracker)
    srv = ThreadingHTTPServer((host, int(port)), handler_cls)
    sys.stderr.write("bline-ui: listening on http://%s:%s -> %s (ui %s)\n"
                     % (host, port, pool.backends[0].url, "off" if args.no_ui else "/ui"))
    if lifecycle.enabled:
        sys.stderr.write("bline-ui: idle unload %s, lazy-start %s, wake-timeout %.0fs\n"
                         % (("%.0fs" % lifecycle.idle_unload_s) if lifecycle.idle_unload_s > 0 else "off",
                            "on" if lifecycle.lazy_start else "off", lifecycle.wake_timeout))
    sys.stderr.flush()
    # SIGTERM (bline-ctl.sh stop / compose down) and SIGINT end serve_forever() cleanly and tear the shared
    # handler's children down (MCP stdio servers, a running benchmark and its process group, the metrics
    # sampler). shutdown() must not run on the thread inside serve_forever(), so one daemon thread does it and
    # the Event keeps a second signal from starting a second one.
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
                sys.stderr.write("bline-ui: shutdown_resources failed: %s\n" % type(e).__name__)
                sys.stderr.flush()
        srv.server_close()


if __name__ == "__main__":
    main()
