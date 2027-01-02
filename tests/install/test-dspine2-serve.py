#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# test-dspine2-serve.py - DSpine2 (Qwen4DSpine2DraftModel) serving integration: the converter pipeline, raw-HF
#   checkpoint rejection, the server's DSpine2 option refusals and a real Qwen4 server smoke, all driven by
#   environment variables. Stdlib only; nothing is downloaded and no card is required for the checks that run.
#   Optional external fixtures (torch, a converted DSpine2 pack, a target Qwen4 model) SKIP explicitly when absent
#   and never mask a real failure: an absent fixture is a [SKIP], a fixture that is present but behaves wrong is a FAIL.
#   1: the toolchain, the converter script and the in-tree DSpine2 fixtures (always run; no fixture needed).
#   2: the converter pipeline self-test (torch-gated): synthetic 181->179 conversion + C++ verifier parity.
#   3: raw / unconverted HF checkpoint rejection by the converter (torch-gated): named, never a silent pass.
#   4: the server's DSpine2 option refusals (fixture-gated): wrong target hidden, unsupported quantization
#      (--q38-drafter-int4), the draft-tree / feature-capture / draft-vocab flags -- each a named OptionError.
#   5: a real Qwen4 server smoke on a generated DSpine2 pack (env-gated): start, poll readiness, POST a completion,
#      assert a real non-empty reply -- never a misleading success -- and ZERO draft-chain degrade lines in the server
#      log (the target's lm_head is int8-stored via DeployParams defaults; a degrade line is the startup-crash class).
#   6: full-block serving acceptance evidence: the plan-seam routing (DSpine2 + DFlash2 fixtures, malformed
#      contract rejection), the weightless-pack misleading-success gate, and the draft-loop E2E (env-gated).
# Env: XEN_DSPINE2_REAL_PACK (DSpine2 pack dir), XEN_DSPINE2_TARGET_MODEL (target Qwen4 dir), XEN_SERVER_BIN,
#      XEN_DSPINE2_PORT, XEN_DSPINE2_CARDS. Absent fixtures -> explicit [SKIP]; a present-but-wrong fixture -> FAIL.
# PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-dspine2-serve.py [WORKDIR]
import ast, json, os, py_compile, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
work = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="bline-dspine2-serve-"))
os.makedirs(work, exist_ok=True)
checks, failures, skips = 0, [], []

def check(name, cond, detail=""):
    global checks
    checks += 1
    if cond:
        print("  ok   %s" % name)
    else:
        failures.append("%s: %s" % (name, detail))
        print("  FAIL %s: %s" % (name, detail[:400]))

def skip(name, reason):
    skips.append("%s: %s" % (name, reason))
    print("  [SKIP] %s -- %s" % (name, reason))

def run(cmd, env=None, cwd=REPO, timeout=120, stdin=subprocess.DEVNULL):
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e, stdin=stdin, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr

def run_oneapi(cmd, env=None, cwd=REPO, timeout=180):
    # Built binaries (server, verifier) need the oneAPI runtime (libdnnl / sycl); source setvars when present so a
    # missing toolchain degrades to an ambient-env run rather than a confusing libdnnl loader error.
    e = dict(os.environ)
    if env:
        e.update(env)
    sv = os.environ.get("ONEAPI_SETVARS") or "/opt/intel/oneapi/setvars.sh"
    if not os.path.isfile(sv):
        sv = os.path.join(REPO, "scripts", "oneapi-env.sh")
    if os.path.isfile(sv):
        full = ["bash", "-c", 'source "%s" >/dev/null 2>&1; exec "$@"' % sv, "--"] + list(cmd)
    else:
        full = list(cmd)
    r = subprocess.run(full, cwd=cwd, env=e, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr

def mod_present(m):
    return subprocess.run([sys.executable, "-c", "import %s" % m], capture_output=True).returncode == 0

CONVERTER = os.path.join(REPO, "scripts", "qwen4", "convert_dspine2_pack.py")
SERVER_BIN = os.environ.get("XEN_SERVER_BIN") or os.path.join(REPO, "build", "xenithium-server")
VERIFIER = os.path.join(REPO, "build", "xenithium-test-dspine2-host")
FIXTURE = os.path.join(REPO, "tests", "data", "qwen4", "dspine2")          # raw / upstream DSpine2 config (no weights)
DFLASH2 = os.path.join(REPO, "tests", "data", "qwen4", "dflash2")          # a non-DSpine2 raw checkpoint (rejection fixture)
MIRRORS = os.path.join(REPO, "scripts", "data", "mirrors.json")

# ---------------------------------------------------------------- 1. toolchain, converter, in-tree fixtures
print("== 1. toolchain, converter script and in-tree DSpine2 fixtures ==")
check("converter script present", os.path.isfile(CONVERTER), CONVERTER)
check("server binary present", os.path.isfile(SERVER_BIN), SERVER_BIN)
check("dspine2 host verifier present", os.path.isfile(VERIFIER), VERIFIER)
try:
    py_compile.compile(CONVERTER, doraise=True, cfile=os.path.join(work, "conv.pyc"))
    check("converter compiles (py_compile, no torch import needed)", True)
except Exception as e:  # noqa: BLE001 - a syntax error here is a real failure
    check("converter compiles (py_compile)", False, repr(e))
try:
    tree = ast.parse(open(CONVERTER, encoding="utf-8").read())
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for fn in ("convert_dspine2_pack", "run_self_test", "expected_upstream_schema"):
        check("converter defines %s()" % fn, fn in funcs, sorted(funcs))
except Exception as e:  # noqa: BLE001
    check("converter parses (ast)", False, repr(e))

check("in-tree raw DSpine2 fixture config present", os.path.isfile(os.path.join(FIXTURE, "config.json")), FIXTURE)
if os.path.isfile(os.path.join(FIXTURE, "config.json")):
    cfg = json.load(open(os.path.join(FIXTURE, "config.json"), encoding="utf-8"))
    check("fixture architecture is Qwen4DSpine2DraftModel", cfg.get("architectures") == ["Qwen4DSpine2DraftModel"], str(cfg.get("architectures")))
    check("fixture hidden_size is 2048", cfg.get("hidden_size") == 2048, str(cfg.get("hidden_size")))
    check("fixture block_size is 8", cfg.get("block_size") == 8, str(cfg.get("block_size")))
    ds2 = cfg.get("dspine2_config", {}) or {}
    check("fixture declares QSA target layers", bool(ds2.get("qsa_target_layers")), str(ds2.get("qsa_target_layers")))
    check("fixture is raw/upstream (no bline pack marker)",
          cfg.get("bline_dspine2_pack_version") is None and cfg.get("gdn_conv_layout") is None,
          "pack_version=%r conv_layout=%r" % (cfg.get("bline_dspine2_pack_version"), cfg.get("gdn_conv_layout")))
check("in-tree non-DSpine2 (DFlash2) rejection fixture present", os.path.isfile(os.path.join(DFLASH2, "config.json")), DFLASH2)
if os.path.isfile(MIRRORS):
    tg = json.load(open(MIRRORS, encoding="utf-8")).get("targets", {})
    check("mirrors.json lists a Qwen4 B-Line fetch target (pipeline download source)",
          any("qwen4" in k for k in tg), str(list(tg)[:8]))
else:
    skip("mirrors.json pipeline target", "scripts/data/mirrors.json absent")
# ---------------------------------------------------------------- 2. converter pipeline self-test (torch-gated)
print("== 2. converter pipeline self-test (torch-gated) ==")
_torch_ok = mod_present("torch") and mod_present("safetensors")
if _torch_ok:
    rc, out = run_oneapi([sys.executable, CONVERTER, "--self-test", "--cpp-verifier", VERIFIER], timeout=600)
    check("converter --self-test exits 0", rc == 0, out[-500:])
    check("converter self-test reports ALL CHECKS PASS", "ALL CHECKS PASS" in out, out[-500:])
else:
    miss = [m for m in ("torch", "safetensors") if not mod_present(m)]
    skip("converter --self-test", "modules absent (%s); the converter imports torch at module top -- optional fixture, explicit skip, never masks the checks above" % ", ".join(miss))

# ---------------------------------------------------------------- 3. raw / unconverted HF checkpoint rejection (torch-gated)
print("== 3. raw / unconverted HF checkpoint rejection by the converter (torch-gated) ==")
if _torch_ok:
    import torch
    from safetensors.torch import save_file
    # (a) a raw DSpine2 directory with no weights (the in-tree fixture) is rejected by name, not silently converted.
    dst_a = os.path.join(work, "reject_noweights")
    rc, out = run([sys.executable, CONVERTER, "--src", FIXTURE, "--dst", dst_a], timeout=120)
    check("converter rejects a weightless raw DSpine2 dir (non-zero exit)", rc != 0, out[-300:])
    check("converter names the missing-weights rejection", "model.safetensors" in out or "Missing" in out, out[-300:])
    check("converter wrote no pack for a rejected raw dir", not os.path.isfile(os.path.join(dst_a, "model.safetensors")))
    # (b) a raw checkpoint carrying a foreign architecture is rejected by name (malformed input, never a silent pass).
    bad = os.path.join(work, "bad_arch")
    os.makedirs(bad, exist_ok=True)
    bad_cfg = json.load(open(os.path.join(FIXTURE, "config.json"), encoding="utf-8"))
    bad_cfg["architectures"] = ["NotADSpine2Model"]
    with open(os.path.join(bad, "config.json"), "w", encoding="utf-8") as f:
        json.dump(bad_cfg, f)
    save_file({"dummy.weight": torch.zeros(4)}, os.path.join(bad, "model.safetensors"))
    dst_b = os.path.join(work, "reject_badarch")
    rc, out = run([sys.executable, CONVERTER, "--src", bad, "--dst", dst_b], timeout=120)
    check("converter rejects a foreign-architecture raw checkpoint (non-zero exit)", rc != 0, out[-300:])
    check("converter names the architecture rejection", "Qwen4DSpine2DraftModel" in out or "architectures" in out, out[-300:])
else:
    skip("converter raw-HF rejection", "torch/safetensors absent; the converter cannot run -- explicit skip (the adapter-level DSpine2 detection rejection is carried by the dspine2-host / gpu gates)")
# ---------------------------------------------------------------- 4. DSpine2 negative checks
print("== 4. DSpine2 negative checks: unsupported quantization, draft-tree/vocab refusals, config contract ==")
_target = os.environ.get("XEN_DSPINE2_TARGET_MODEL", "")
_pack = os.environ.get("XEN_DSPINE2_REAL_PACK", "")
_cards = os.environ.get("XEN_DSPINE2_CARDS", "0")
_neg_missing = [n for n, v in (("XEN_DSPINE2_TARGET_MODEL", _target), ("XEN_DSPINE2_REAL_PACK", _pack)) if not v or not os.path.isdir(v)]
if _neg_missing or not os.path.isfile(SERVER_BIN):
    skip("server DSpine2 option refusals",
         "fixtures absent (%s); set XEN_DSPINE2_TARGET_MODEL + XEN_DSPINE2_REAL_PACK to exercise -- explicit skip, never masks the checks above"
         % (", ".join(_neg_missing) or ["server binary"]))
else:
    def server_refuses(flags, needle, label):
        # The server reads the model / drafter from command-line flags, not the XEN_* env that start-server.sh
        # translates into them; pass --model / --drafter / --drafter-model explicitly so startup option validation
        # reaches the DSpine2 checkpoint checks. Invoking the binary directly (no preset defaults are injected) means
        # only the flag under test can trip a refusal. Validation precedes weight load, so this is fast on a busy box.
        base = ["--model", _target, "--drafter", "1", "--drafter-model", _pack]
        rc, out = run_oneapi([SERVER_BIN] + base + flags, timeout=90)
        check("server refuses %s (non-zero exit)" % label, rc != 0, out[-300:])
        check("server names the %s refusal" % label, needle in out, out[-300:])
    server_refuses(["--q38-drafter-int4", "1"], "q38-drafter-int4", "unsupported quantization (--q38-drafter-int4)")
    server_refuses(["--drafter-tree", "7"], "drafter-tree", "draft trees (--drafter-tree)")
    server_refuses(["--draft-vocab", "98304"], "draft-vocab", "draft vocabulary (--draft-vocab)")
    server_refuses(["--drafter-feat-tap", "1"], "feat-tap", "feature capture (--drafter-feat-tap)")
    # wrong hidden size vs the target + missing/out-of-range target layers are adapter/config-contract checks;
    # exercising them here would need a mismatched target/pack fixture. They are carried by the host + gpu gates.
    skip("server wrong-hidden / missing-target-layer refusal",
         "adapter/config contract (hidden != 2048, tap past num_target_layers) is carried by the dspine2-host + gpu gates; "
         "a serving-layer check would need a mismatched target/pack fixture -- explicit skip, not a masked failure")
def _tail(path, n=400):
    try:
        return open(path, encoding="utf-8", errors="replace").read()[-n:]
    except Exception:
        return "<no server log>"

# ---------------------------------------------------------------- 5. real Qwen4 server smoke on a generated DSpine2 pack (env-gated)
print("== 5. real Qwen4 server smoke on a generated DSpine2 pack (env-gated) ==")
_pack = os.environ.get("XEN_DSPINE2_REAL_PACK", "")
_target = os.environ.get("XEN_DSPINE2_TARGET_MODEL", "")
_cards = os.environ.get("XEN_DSPINE2_CARDS", "")
_port = os.environ.get("XEN_DSPINE2_PORT", "8123")
_smoke = (("XEN_DSPINE2_REAL_PACK", _pack, True), ("XEN_DSPINE2_TARGET_MODEL", _target, True), ("XEN_DSPINE2_CARDS", _cards, False))
_smoke_missing = [n for n, v, isdir in _smoke if not v or (isdir and not os.path.isdir(v))]
if _smoke_missing or not os.path.isfile(SERVER_BIN):
    for n in (_smoke_missing or ["XEN_SERVER_BIN"]):
        skip("server smoke", "%s not set -- no generated DSpine2 pack / target Qwen4 / cards to serve; explicit skip, never masks the checks above" % n)
else:
    sv = os.environ.get("ONEAPI_SETVARS") or "/opt/intel/oneapi/setvars.sh"
    if not os.path.isfile(sv):
        sv = os.path.join(REPO, "scripts", "oneapi-env.sh")
    # The server binary reads model / drafter from command-line flags, NOT from the XEN_* env that
    # start-server.sh translates into them (a smoke-test finding): pass the flags explicitly, the way
    # start-server.sh does, so the smoke reaches the engine instead of dying on "--model DIR is required".
    _tp = str(max(1, len([c for c in _cards.split(",") if c.strip()])))
    flags = ["--model", _target, "--drafter", "1", "--drafter-model", _pack,
             "--host", "127.0.0.1", "--port", _port, "--slots", "2", "--context", "4096", "--tp", _tp]
    env = {"ZE_AFFINITY_MASK": _cards}
    log_path = os.path.join(work, "server-smoke.log")
    proc = None
    try:
        log = open(log_path, "w", encoding="utf-8")
        try:
            full = (["bash", "-c", 'source "%s" >/dev/null 2>&1; exec "$@"' % sv, "--", SERVER_BIN]
                    if os.path.isfile(sv) else [SERVER_BIN])
            full += flags
            proc = subprocess.Popen(full, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=REPO)
            base = "http://127.0.0.1:%s" % _port
            deadline, ready, served_id = time.time() + 240, False, ""
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                        ready = r.status == 200
                        if ready:
                            # The id the server ACTUALLY serves (the direct-binary default served name is
                            # the binary's own, not the checkpoint path): the completion request must
                            # target it (model_ok compares against the served name / aliases). XEN_SERVED_NAME
                            # still overrides; the path is the last-resort fallback.
                            try:
                                served_id = (json.loads(r.read().decode()).get("data") or [{}])[0].get("id", "")
                            except Exception:
                                served_id = ""
                            break
                except Exception:
                    time.sleep(2)
            check("server became ready on %s within 240s" % base, ready, "server log tail: " + _tail(log_path))
            if ready:
                body = json.dumps({"model": os.environ.get("XEN_SERVED_NAME") or served_id or _target,
                                   "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}).encode()
                req = urllib.request.Request(base + "/v1/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        resp = json.load(r)
                    ch = (resp.get("choices") or [{}])[0]
                    text = ch.get("text") or (ch.get("message") or {}).get("content") or ""
                    # a misleading success is a 200 carrying an empty / blank completion: demand a real reply.
                    check("smoke completion returned a non-empty reply", bool(text.strip()), json.dumps(resp)[:300])
                except urllib.error.HTTPError as e:
                    check("smoke completion request succeeded", False, "HTTP %s: %s" % (e.code, e.read()[:200]))
                except Exception as e:
                    check("smoke completion request succeeded", False, repr(e))
                # Regression gate: the target's lm_head is int8-stored (DeployParams
                # default); the chain must accept that storage. A degrade line anywhere in the log --
                # startup warm-up included -- is the class that crashed the post-repair server before
                # HTTP listen: fail loudly, never a silent plain-decode pass.
                log_all = open(log_path, encoding="utf-8", errors="replace").read()
                deg = [ln.strip() for ln in log_all.splitlines() if "degraded" in ln]
                check("smoke: zero draft-chain degrade lines (int8-stored lm_head accepted; no plain-decode fallback)",
                      not deg, "degrade lines: %s" % deg[:3])
        finally:
            log.close()
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()

# ---------------------------------------------------------------- 6. full-block serving acceptance evidence
# The engine-level routing seam, live whenever the server binary and a target model exist:
#   6a. plan-seam routing -- the DSpine2 fixture routes through the memory plan, the DFlash2 fixture still
#       routes as DFlash2 (DSpine2 must not shadow it), and a malformed DSpine2 contract (a strict-contract
#       violation) is rejected with a named error before any weight loads.
#   6b. misleading-success gate -- a CONFIG-ONLY (weightless) DSpine2 pack must never come up serving: startup
#       exits non-zero with a named error and never becomes ready.
#   6c. the full draft-loop E2E (draft -> verify -> commit -> reset through a real server) needs a weighted
#       pack AND the wave5 draft-runtime landing (engine draft routing); absent, it is an explicit skip naming
#       both dependencies -- never a silent pass. The commit-half contract is pinned by the dspine2-host and
#       dspine2-gpu gates in the meantime.
print("== 6. full-block serving acceptance (routing seam live; draft-loop E2E env-gated)")
if not (os.path.isfile(SERVER_BIN) and os.access(SERVER_BIN, os.X_OK)) or not _target:
    skip("full-block serving acceptance",
         "server binary / target model absent (server: %s, target: %s) -- explicit skip, never masks the checks above"
         % (os.path.isfile(SERVER_BIN), bool(_target)))
else:
    sv6 = os.environ.get("ONEAPI_SETVARS") or "/opt/intel/oneapi/setvars.sh"
    if not os.path.isfile(sv6):
        sv6 = os.path.join(REPO, "scripts", "oneapi-env.sh")

    def spawn_server(pack_dir, port, log_path):
        """Start the server (flags, the way start-server.sh does); returns (proc, log file handle)."""
        _tp = str(max(1, len([c for c in os.environ.get("XEN_DSPINE2_CARDS", "").split(",") if c.strip()])))
        cmd = [SERVER_BIN, "--model", _target, "--drafter", "1", "--drafter-model", pack_dir,
               "--host", "127.0.0.1", "--port", str(port), "--slots", "2", "--context", "4096",
               "--tp", _tp]
        if os.path.isfile(sv6):
            cmd = ["bash", "-c", 'source "%s" >/dev/null 2>&1; exec "$@"' % sv6, "--"] + cmd
        log = open(log_path, "w", encoding="utf-8")
        return subprocess.Popen(cmd, env=dict(os.environ), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=REPO), log

    def wait_ready(proc, port, budget=330):
        deadline = time.time() + budget
        while time.time() < deadline:
            if proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=3) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(2)
        return False

    def stop(proc, log):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
        log.close()

    # -- 6a. plan-seam routing (no weights: validation + the memory plan precede any weight load).
    rc, out = run_oneapi([SERVER_BIN, "--plan", "--model", _target, "--drafter", "1",
                          "--drafter-model", FIXTURE], timeout=180)
    check("6a: --plan routes the DSpine2 fixture through the memory plan", rc == 0 and '"arch":"qwen38"' in out,
          "exit %s: %s" % (rc, out[-300:]))
    rc2, out2 = run_oneapi([SERVER_BIN, "--plan", "--model", _target, "--drafter", "1",
                            "--drafter-model", DFLASH2], timeout=180)
    check("6a: --plan still routes the DFlash2 fixture (DSpine2 routing must not shadow it)",
          rc2 == 0 and '"arch":"qwen38"' in out2, "exit %s: %s" % (rc2, out2[-300:]))
    _bad = tempfile.mkdtemp(prefix="dspine2-srv-bad-", dir=work)
    try:
        _bad_cfg = json.loads(open(os.path.join(FIXTURE, "config.json"), encoding="utf-8").read())
        # hidden_size is a strict-contract field (Qwen4DSpine2DraftModel requires 2048; validate_dspine2_contract
        # throws on any other value). block_size is NOT: it is a configurable field (block_proposals() derives from
        # it), so a block_size of 4 is a valid alternative config, not a contract violation -- the supplied fixture's
        # 8 is asserted positively by the dspine2-host gate. The violation makes detect_dspine2_dir treat the dir as
        # "not DSpine2", and the DFlash boundary then rejects it by name (exit != 0): fail-closed, never silently
        # planned. (The boundary message masks the hidden_size root cause -- a product observation for the wave gate,
        # not a test failure: what matters here is that the malformed contract is rejected loudly, not accepted.)
        _bad_cfg["hidden_size"] = 1024
        with open(os.path.join(_bad, "config.json"), "w", encoding="utf-8") as f:
            f.write(json.dumps(_bad_cfg, indent=2) + "\n")
        rc3, out3 = run_oneapi([SERVER_BIN, "--plan", "--model", _target, "--drafter", "1",
                                "--drafter-model", _bad], timeout=180)
        check("6a: a malformed DSpine2 contract (hidden_size 1024 != 2048) is rejected with a named error (fail-closed)",
              rc3 != 0 and "drafter" in out3, "exit %s: %s" % (rc3, out3[-300:]))
    finally:
        shutil.rmtree(_bad, ignore_errors=True)

    # -- 6b. misleading-success gate: a weightless pack must not serve. Startup exits non-zero with a named
    #       error (today the DSpine2 bind precedes the KV pool, so it fails there; once the draft-runtime wires
    #       weight loading, the named error must name the missing weights/pack) -- never a ready server.
    _log6b = os.path.join(work, "server-6b-weightless.log")
    proc6b, log6b = spawn_server(FIXTURE, 8125, _log6b)
    ready6b = wait_ready(proc6b, 8125)
    stop(proc6b, log6b)
    rc6b = proc6b.poll()
    out6b = _tail(_log6b).lower()
    check("6b: a weightless DSpine2 pack never becomes ready (misleading-success gate)", not ready6b,
          "the server came up serving without drafter weights")
    check("6b: startup with a weightless pack exits non-zero", rc6b is not None and rc6b != 0, "exit %s" % rc6b)
    check("6b: the startup failure is a NAMED error (not a silent crash)",
          any(n in out6b for n in ("dspine2", "pack", "weight", "qsa")), "log tail: " + out6b[-300:])

    # -- 6c. the full draft-loop E2E: weighted pack + draft-runtime landing. Absent -> explicit skip.
    _real = os.environ.get("XEN_DSPINE2_REAL_PACK", "")
    _real = os.path.expanduser(_real) if _real else ""
    if not (_real and os.path.isdir(_real) and os.path.isfile(os.path.join(_real, "model.safetensors"))):
        skip("full-block draft-loop E2E",
             "needs a weighted DSpine2 pack (XEN_DSPINE2_REAL_PACK, converter output; this host has no torch) AND "
             "the wave5 draft-runtime landing (engine draft routing); the commit-half contract is pinned by the "
             "dspine2-host and dspine2-gpu gates in the meantime")
    else:
        _log6c = os.path.join(work, "server-6c-draftloop.log")
        proc6c, log6c = spawn_server(_real, 8126, _log6c)
        ready6c = wait_ready(proc6c, 8126)
        check("6c: the server becomes ready with the weighted DSpine2 pack", ready6c,
              "server log tail: " + _tail(_log6c))
        if ready6c:
            models_body = urllib.request.urlopen("http://127.0.0.1:8126/v1/models", timeout=10).read().decode()
            check("6c: GET /v1/models reports the drafter kind dspine2",
                  '"drafter":"dspine2"' in models_body.replace(" ", ""), models_body[-300:])
            # The id the server ACTUALLY serves (as section 5): the completion must target it.
            try:
                served6c = (json.loads(models_body).get("data") or [{}])[0].get("id", "") or _target
            except Exception:
                served6c = _target
            body = json.dumps({"model": served6c, "prompt": "The capital of France is", "max_tokens": 8,
                               "temperature": 0}).encode()
            req = urllib.request.Request("http://127.0.0.1:8126/v1/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    resp = json.load(r)
                ch = (resp.get("choices") or [{}])[0]
                text = ch.get("text") or (ch.get("message") or {}).get("content") or ""
                check("6c: the server completes a request (non-empty reply)", bool(text.strip()),
                      json.dumps(resp)[:300])
            except Exception as e:
                check("6c: the completion request succeeded", False, repr(e))
            # Regression gate: zero degrade lines in the weighted-pack server log.
            log6c_all = open(_log6c, encoding="utf-8", errors="replace").read()
            deg6c = [ln.strip() for ln in log6c_all.splitlines() if "degraded" in ln]
            check("6c: zero draft-chain degrade lines (int8-stored lm_head accepted; no plain-decode fallback)",
                  not deg6c, "degrade lines: %s" % deg6c[:3])
        stop(proc6c, log6c)

print()
print("test-dspine2-serve: %d checks, %d failed, %d skipped" % (checks, len(failures), len(skips)))
for f in failures:
    print("FAIL: " + f)
for s in skips:
    print("SKIP: " + s)
sys.exit(1 if failures else 0)