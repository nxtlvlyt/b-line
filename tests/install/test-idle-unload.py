#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# Tests for idle auto-unload and on-demand reload across bline-router.py, bline-ui.py, and bline-ctl.sh.
# Host only, no GPU.
#   python3 -I tests/install/test-idle-unload.py [WORKDIR]
import http.client
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ROUTER = os.path.join(REPO, "scripts", "bline-router.py")
UI_SCRIPT = os.path.join(REPO, "scripts", "bline-ui.py")
CTL = os.path.join(REPO, "scripts", "bline-ctl.sh")
FAKE = os.path.join(HERE, "fake-backend.py")

work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="bline-idle-test-")
os.makedirs(work, exist_ok=True)
KEY = "bline-testkey-idle-0123456789"
keyfile = os.path.join(work, "key")
with open(keyfile, "w", encoding="utf-8") as fh:
    fh.write(KEY + "\n")
os.chmod(keyfile, 0o600)

procs = []
results = []


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def port_open(port):
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=0.3)
        s.close()
        return True
    except OSError:
        return False


def spawn(cmd, **kw):
    p = subprocess.Popen(cmd, **kw)
    procs.append(p)
    return p


def req(port, method, path, body=None, key=None, timeout=20):
    hdrs = {}
    if key:
        hdrs["Authorization"] = "Bearer " + key
    if body is not None:
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request(method, path, body=body, headers=hdrs)
    r = c.getresponse()
    data = r.read()
    headers = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    return r.status, headers, data


def wait_http(port, path="/health", expect_status=200, timeout=15):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            st, _, data = req(port, "GET", path, timeout=2)
            if st == expect_status:
                return data
        except OSError:
            pass
        time.sleep(0.1)
    raise SystemExit("port %d %s did not return %d" % (port, path, expect_status))


def poll_until(fn, timeout=15, interval=0.1):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        val = fn()
        if val:
            return val
        time.sleep(interval)
    return None


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name + ((" -- " + str(detail)) if detail and not cond else ""))


def write_fake_ctl_helper(path, state_dir):
    """Small standalone wake/unload helper script that starts/stops fake-backend.py and records call counts."""
    code = """#!/usr/bin/env python3
import os, signal, subprocess, sys, time
action, name, port = sys.argv[1], sys.argv[2], sys.argv[3]
state = %r
fake = %r
keyfile = %r
os.makedirs(state, exist_ok=True)
pid_file = os.path.join(state, name + ".pid")
log_file = os.path.join(state, action + ".log")
with open(log_file, "a", encoding="utf-8") as fh:
    fh.write(name + "\\n")
if action == "wake":
    fail_flag = os.path.join(state, "fail_wake")
    if os.path.exists(fail_flag):
        sys.stderr.write("simulated wake failure\\n")
        sys.exit(1)
    delay_file = os.path.join(state, "wake_delay")
    if os.path.exists(delay_file):
        time.sleep(float(open(delay_file).read().strip()))
    if os.path.exists(pid_file):
        try:
            pid = int(open(pid_file).read().strip())
            os.kill(pid, 0)
            sys.exit(0)
        except Exception:
            pass
    p = subprocess.Popen(
        [sys.executable, "-I", fake, "--port", port, "--name", name, "--key-file", keyfile],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    with open(pid_file, "w", encoding="utf-8") as fh:
        fh.write(str(p.pid) + "\\n")
    sys.exit(0)
elif action == "sleep":
    if os.path.exists(pid_file):
        try:
            pid = int(open(pid_file).read().strip())
            os.killpg(pid, signal.SIGTERM)
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                    time.sleep(0.05)
                except OSError:
                    break
        except Exception:
            pass
        try:
            os.remove(pid_file)
        except OSError:
            pass
    sys.exit(0)
sys.exit(2)
""" % (state_dir, FAKE, keyfile)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(code)
    os.chmod(path, 0o755)


def count_calls(state_dir, action):
    p = os.path.join(state_dir, action + ".log")
    if not os.path.exists(p):
        return 0
    return len([ln for ln in open(p, encoding="utf-8").read().splitlines() if ln.strip()])


def cleanup_state_pids(state_dir):
    if not os.path.isdir(state_dir):
        return
    for fn in os.listdir(state_dir):
        if fn.endswith(".pid"):
            try:
                pid = int(open(os.path.join(state_dir, fn)).read().strip())
                os.killpg(pid, signal.SIGTERM)
            except Exception:
                pass


def cleanup():
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    time.sleep(0.2)
    for p in procs:
        try:
            p.kill()
        except Exception:
            pass


state_dirs = []

try:
    # ------------------------------------------------------------------
    # 1. Idle auto-unload + cached /v1/models + non-stream & SSE wake + single-flight + manual sleep/wake + wake failure
    # ------------------------------------------------------------------
    s1 = os.path.join(work, "s1")
    state_dirs.append(s1)
    helper1 = os.path.join(work, "helper1.py")
    write_fake_ctl_helper(helper1, s1)
    bp1 = free_port()
    rp1 = free_port()
    # Start initial backend via helper
    subprocess.run([sys.executable, "-I", helper1, "wake", "copy1", str(bp1)], check=True)
    wait_http(bp1, "/health")
    # Reset wake.log so initial boot isn't counted as an on-demand wake
    os.remove(os.path.join(s1, "wake.log"))

    r1 = spawn([
        sys.executable, "-I", ROUTER,
        "--listen", "127.0.0.1:%d" % rp1,
        "--key-file", keyfile,
        "--health-interval", "0.3",
        "--health-fails", "1",
        "--sysfs", "",
        "--idle-unload-s", "1.2",
        "--wake-timeout", "10",
        "--served-model", "qwen4-35b-a3b",
        "--wake-cmd", "%s -I %s wake {name} {port}" % (sys.executable, helper1),
        "--unload-cmd", "%s -I %s sleep {name} {port}" % (sys.executable, helper1),
        "--backend", "http://127.0.0.1:%d" % bp1,
    ])
    wait_http(rp1, "/health")

    # Initial chat while awake
    st, hdr, data = req(rp1, "POST", "/v1/chat/completions",
                        body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]},
                        key=KEY)
    check("initial chat while awake -> 200", st == 200 and hdr.get("x-backend") == "copy1", (st, hdr))

    # Wait for idle auto-unload
    slept = poll_until(lambda: json.loads(req(rp1, "GET", "/router/status", key=KEY)[2])["copies"][0].get("state") == "sleeping", timeout=6)
    check("auto-unloads copy1 after idle timeout", bool(slept) and count_calls(s1, "sleep") == 1,
          (slept, count_calls(s1, "sleep")))
    check("backend process actually exited (port closed)", not port_open(bp1))

    # Metadata & health endpoints while sleeping MUST NOT wake the copy
    st_h, _, b_h = req(rp1, "GET", "/health")
    check("GET /health while sleeping -> 200 {status: sleeping} without waking",
          st_h == 200 and json.loads(b_h) == {"status": "sleeping"} and count_calls(s1, "wake") == 0,
          (st_h, b_h, count_calls(s1, "wake")))

    st_m, h_m, b_m = req(rp1, "GET", "/v1/models", key=KEY)
    check("GET /v1/models while sleeping -> 200 cached + X-BLine-State: sleeping without waking",
          st_m == 200 and json.loads(b_m)["data"][0]["id"] == "qwen4-35b-a3b"
          and h_m.get("x-bline-state") == "sleeping" and count_calls(s1, "wake") == 0,
          (st_m, h_m, b_m[:120], count_calls(s1, "wake")))

    st_m1, h_m1, b_m1 = req(rp1, "GET", "/v1/models/qwen4-35b-a3b", key=KEY)
    check("GET /v1/models/<id> while sleeping -> 200 cached without waking",
          st_m1 == 200 and json.loads(b_m1)["id"] == "qwen4-35b-a3b" and count_calls(s1, "wake") == 0,
          (st_m1, b_m1[:120]))

    st_m404, _, _ = req(rp1, "GET", "/v1/models/no-such-model", key=KEY)
    check("GET /v1/models/<missing> while sleeping -> 404 without waking",
          st_m404 == 404 and count_calls(s1, "wake") == 0, st_m404)

    st_opt, _, _ = req(rp1, "OPTIONS", "/v1/chat/completions")
    check("OPTIONS /v1/* while sleeping -> 204 without waking",
          st_opt == 204 and count_calls(s1, "wake") == 0, st_opt)

    st_ui, _, b_ui = req(rp1, "GET", "/ui/api/status", key=KEY)
    check("GET /ui/api/status while sleeping -> 200 without waking",
          st_ui == 200 and json.loads(b_ui)["copies"][0]["up"] is False and count_calls(s1, "wake") == 0,
          (st_ui, count_calls(s1, "wake")))

    # Single-flight concurrent wake: 4 simultaneous POSTs while sleeping with a 0.5s wake delay -> EXACTLY 1 wake!
    with open(os.path.join(s1, "wake_delay"), "w", encoding="utf-8") as fh:
        fh.write("0.5\n")
    conc_results = []

    def worker(i):
        s, h, d = req(rp1, "POST", "/v1/chat/completions",
                      body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "burst-%d" % i}]},
                      key=KEY, timeout=15)
        conc_results.append((s, h.get("x-backend"), d))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.remove(os.path.join(s1, "wake_delay"))
    check("single-flight concurrent wake: all 4 requests succeed with 200",
          len(conc_results) == 4 and all(s == 200 and b == "copy1" for s, b, _ in conc_results),
          [(s, b) for s, b, _ in conc_results])
    check("single-flight concurrent wake: wake command invoked exactly once",
          count_calls(s1, "wake") == 1, count_calls(s1, "wake"))

    # Manual sleep + SSE stream wake
    check("POST /router/sleep without key -> 401", req(rp1, "POST", "/router/sleep")[0] == 401)
    st_sl, _, b_sl = req(rp1, "POST", "/router/sleep", key=KEY)
    check("POST /router/sleep -> 200 and unloads copy1",
          st_sl == 200 and json.loads(b_sl)["unloaded"]["copy1"] is True and not port_open(bp1),
          (st_sl, b_sl))

    # SSE stream request wakes sleeping copy and streams chunks cleanly
    c = http.client.HTTPConnection("127.0.0.1", rp1, timeout=15)
    body = json.dumps({"model": "qwen4-35b-a3b", "stream": True,
                       "messages": [{"role": "user", "content": "stream after sleep"}]}).encode()
    c.request("POST", "/v1/chat/completions", body=body,
              headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    r = c.getresponse()
    sse_lines = [ln.strip().decode() for ln in r.read().splitlines() if ln.strip()]
    ctype_sse = r.getheader("Content-Type")
    c.close()
    check("SSE POST wakes sleeping copy and streams 4 deltas + [DONE]",
          r.status == 200 and ctype_sse == "text/event-stream" and len(sse_lines) == 5
          and sse_lines[-1] == "data: [DONE]" and count_calls(s1, "wake") == 2,
          (r.status, ctype_sse, len(sse_lines), count_calls(s1, "wake")))

    # Manual sleep -> simulated wake failure -> 503 -> clear failure -> recovery!
    req(rp1, "POST", "/router/sleep", key=KEY)
    open(os.path.join(s1, "fail_wake"), "w").close()
    st_f, h_f, _ = req(rp1, "POST", "/v1/chat/completions",
                       body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "fail once"}]},
                       key=KEY)
    check("wake failure returns 503 + Retry-After (does not hang)",
          st_f == 503 and h_f.get("retry-after") == "5", (st_f, h_f))
    os.remove(os.path.join(s1, "fail_wake"))
    st_rec, _, _ = req(rp1, "POST", "/v1/chat/completions",
                       body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "recover"}]},
                       key=KEY)
    check("subsequent request recovers after transient wake failure -> 200", st_rec == 200, st_rec)

    # Manual POST /router/sleep then POST /router/wake
    req(rp1, "POST", "/router/sleep", key=KEY)
    st_wk, _, b_wk = req(rp1, "POST", "/router/wake", key=KEY)
    check("POST /router/wake reloads sleeping copy -> 200 ready",
          st_wk == 200 and json.loads(b_wk)["status"] == "ready" and port_open(bp1), (st_wk, b_wk))

    # ------------------------------------------------------------------
    # 2. --lazy-start on bline-ui.py (single-copy front door)
    # ------------------------------------------------------------------
    s2 = os.path.join(work, "s2")
    state_dirs.append(s2)
    helper2 = os.path.join(work, "helper2.py")
    write_fake_ctl_helper(helper2, s2)
    bp2 = free_port()
    up2 = free_port()
    u2 = spawn([
        sys.executable, "-I", UI_SCRIPT,
        "--listen", "127.0.0.1:%d" % up2,
        "--backend", "http://127.0.0.1:%d" % bp2,
        "--key-file", keyfile,
        "--health-interval", "0.3",
        "--health-fails", "1",
        "--sysfs", "",
        "--lazy-start",
        "--idle-unload-s", "1.2",
        "--wake-timeout", "10",
        "--served-model", "qwen4-35b-a3b",
        "--wake-cmd", "%s -I %s wake {name} {port}" % (sys.executable, helper2),
        "--unload-cmd", "%s -I %s sleep {name} {port}" % (sys.executable, helper2),
    ])
    wait_http(up2, "/health")

    st_h2, _, b_h2 = req(up2, "GET", "/health")
    st_ui2, _, _ = req(up2, "GET", "/ui")
    st_m2, h_m2, b_m2 = req(up2, "GET", "/v1/models", key=KEY)
    check("bline-ui --lazy-start: starts sleeping, /health 200 sleeping, /ui 200, /v1/models fallback without waking",
          st_h2 == 200 and json.loads(b_h2) == {"status": "sleeping"}
          and st_ui2 == 200
          and st_m2 == 200 and json.loads(b_m2)["data"][0]["id"] == "qwen4-35b-a3b"
          and h_m2.get("x-bline-state") == "sleeping"
          and not port_open(bp2) and count_calls(s2, "wake") == 0,
          (st_h2, b_h2, st_ui2, st_m2, b_m2, count_calls(s2, "wake")))

    st_c2, h_c2, _ = req(up2, "POST", "/v1/chat/completions",
                         body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "wake ui"}]},
                         key=KEY)
    check("bline-ui --lazy-start: first POST wakes copy1 -> 200",
          st_c2 == 200 and h_c2.get("x-backend") == "copy1" and count_calls(s2, "wake") == 1,
          (st_c2, h_c2, count_calls(s2, "wake")))

    slept2 = poll_until(lambda: json.loads(req(up2, "GET", "/router/status", key=KEY)[2])["copies"][0].get("state") == "sleeping", timeout=6)
    check("bline-ui --lazy-start: auto-unloads copy1 again after idle",
          bool(slept2) and not port_open(bp2) and count_calls(s2, "sleep") == 1,
          (slept2, port_open(bp2), count_calls(s2, "sleep")))

    # ------------------------------------------------------------------
    # 3. End-to-end bline-ctl.sh integration (lazy_start=1 + idle_unload_s + sleep/wake/status/supervise)
    # ------------------------------------------------------------------
    bhome = os.path.join(work, "bline-home")
    fake_scripts = os.path.join(work, "fake-scripts")
    os.makedirs(os.path.join(fake_scripts, "b70"), exist_ok=True)
    os.makedirs(bhome, exist_ok=True)
    # Fake serve-1card.sh that runs fake-backend.py (inherits BLINE_TAG from bline-ctl.sh)
    serve1 = os.path.join(fake_scripts, "b70", "serve-1card.sh")
    with open(serve1, "w", encoding="utf-8") as fh:
        fh.write('#!/usr/bin/env bash\nexec %s -I %s --port "$PORT" --name copy1 --key-file %s\n'
                 % (sys.executable, FAKE, keyfile))
    os.chmod(serve1, 0o755)

    ctl_ui_port = free_port()
    ctl_copy_port = free_port()
    layout_path = os.path.join(bhome, "layout")
    with open(layout_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join([
            "repo=%s" % REPO,
            "scripts=%s" % fake_scripts,
            "model_kind=qwen4",
            "model=/tmp/fake-model",
            "drafter=",
            "served_name=qwen4-35b-a3b",
            "keyfile=%s" % keyfile,
            "host=127.0.0.1",
            "copy_host=127.0.0.1",
            "port=%d" % ctl_ui_port,
            "ui_port=%d" % ctl_ui_port,
            "spill_gib=off",
            "share_host=1",
            "idle_unload_s=2",
            "wake_timeout=15",
            "lazy_start=1",
            "copy copy1 0 %d -" % ctl_copy_port,
        ]) + "\n")

    ctl_env = dict(os.environ)
    ctl_env.update({"BLINE_HOME": bhome, "BLINE_TICK": "1", "BLINE_STAGGER": "0", "BLINE_STOP_WAIT": "3"})

    try:
        r_start = subprocess.run(["bash", CTL, "start"], env=ctl_env, capture_output=True, text=True, check=False)
        check("bline-ctl.sh start (lazy_start=1) exits 0", r_start.returncode == 0, r_start.stderr)
        wait_http(ctl_ui_port, "/health", timeout=15)

        # Wait briefly so supervisor has done a tick; copy1 must STAY sleeping!
        time.sleep(1.3)
        r_st = subprocess.run(["bash", CTL, "status"], env=ctl_env, capture_output=True, text=True, check=False)
        check("bline-ctl.sh status with lazy_start=1: copy1 sleeping, ui healthy, exit 0",
              r_st.returncode == 0 and "copy1" in r_st.stdout and "sleeping" in r_st.stdout and not port_open(ctl_copy_port),
              (r_st.returncode, r_st.stdout))

        # Request to single-port UI wakes copy1 through bline-ctl.sh wake!
        st_e2e, h_e2e, _ = req(ctl_ui_port, "POST", "/v1/chat/completions",
                               body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "e2e wake"}]},
                               key=KEY, timeout=15)
        check("end-to-end: POST /v1/chat/completions wakes copy1 via bline-ctl.sh wake -> 200",
              st_e2e == 200 and h_e2e.get("x-backend") == "copy1" and port_open(ctl_copy_port),
              (st_e2e, h_e2e, port_open(ctl_copy_port)))

        r_st2 = subprocess.run(["bash", CTL, "status"], env=ctl_env, capture_output=True, text=True, check=False)
        check("end-to-end: bline-ctl.sh status shows copy1 healthy after wake",
              r_st2.returncode == 0 and "healthy" in r_st2.stdout and "sleeping" not in r_st2.stdout,
              (r_st2.returncode, r_st2.stdout))

        # Wait >2s idle: router calls bline-ctl.sh sleep copy1, supervisor does NOT restart it!
        slept_e2e = poll_until(
            lambda: json.loads(req(ctl_ui_port, "GET", "/router/status", key=KEY)[2])["copies"][0].get("state") == "sleeping",
            timeout=10,
        )
        time.sleep(1.5)  # let supervisor tick at least once to prove it doesn't restart sleeping copy1
        r_st3 = subprocess.run(["bash", CTL, "status"], env=ctl_env, capture_output=True, text=True, check=False)
        check("end-to-end: idle auto-unload via bline-ctl.sh sleep keeps copy1 asleep across supervisor ticks",
              bool(slept_e2e) and not port_open(ctl_copy_port) and r_st3.returncode == 0 and "sleeping" in r_st3.stdout,
              (slept_e2e, port_open(ctl_copy_port), r_st3.returncode, r_st3.stdout))
    finally:
        subprocess.run(["bash", CTL, "stop"], env=ctl_env, capture_output=True, text=True, check=False)
        check("end-to-end: bline-ctl.sh stop cleans up .sleep markers",
              not os.path.exists(os.path.join(bhome, "run", "copy1.sleep")))

finally:
    cleanup()
    for sd in state_dirs:
        cleanup_state_pids(sd)
    if len(sys.argv) <= 1:
        shutil.rmtree(work, ignore_errors=True)

passed = sum(1 for _, ok in results if ok)
failed = sum(1 for _, ok in results if not ok)
print("\n%d passed, %d failed" % (passed, failed))
sys.exit(0 if failed == 0 else 1)
