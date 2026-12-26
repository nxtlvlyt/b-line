#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# test-models.py - the model picker's full offline suite (TASK.md 5.5, part 1), stdlib only, zero network.
#   1: detect_hardware / detect_installed_models on fake 0/1/2/4-card B70/B65/B60 machines (make-fake-machine.sh
#      patterns; BLINE_SYSFS / BLINE_MEMINFO / BLINE_FAKE_RAM_GB / BLINE_FAKE_DISK_GB), RAM 24/29/58/59/256 GiB
#      boundaries, installed/active with and without a layout, and the install.sh:527 supervisor rule.
#   2: evaluate_fit's five exact source verdicts + the drift check re-parsing install.sh's RAM constants.
#   3: the CLI's exact forwarded argv via recording stub install.sh / download-model.sh; unknown id exit 2;
#      does-not-fit refusal exit 1 with the stubs never invoked; non-TTY without --yes exit 2;
#      bline-ctl.sh models list exit 0 with and without $LAYOUT.
#   4: ephemeral bline-router.py + bline-ui.py on 127.0.0.1 spare ports: GET /ui/api/models 401 without the
#      key, 200 with it, payload scanned for secrets and absolute paths.
# One fake key (TESTKEY-DO-NOT-USE) in a temp file is the only key this suite ever uses; every path stays under
# the <tmp> workdir argument.   PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-models.py [WORKDIR]
import http.client, importlib.util, json, os, re, shutil, socket, subprocess, sys, tempfile, time

sys.dont_write_bytecode = True                             # no __pycache__ next to the loaded siblings
HERE = os.path.dirname(os.path.abspath(__file__))          # <repo>/tests/install
REPO = os.path.dirname(os.path.dirname(HERE))              # <repo>
SCRIPTS = os.path.join(REPO, "scripts")
work = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="bline-models-"))
os.makedirs(work, exist_ok=True)
KEY = "TESTKEY-DO-NOT-USE"
ENV_KEYS = ("BLINE_SYSFS", "BLINE_MEMINFO", "BLINE_FAKE_RAM_GB", "BLINE_FAKE_DISK_GB",
            "BLINE_HOME", "MODELS_DIR", "XEN_MODELS_DIR", "BLINE_SETTINGS_FILE")
VERDICTS = ("fits", "fits-slower", "needs-disk", "does-not-fit")
REQUIRED = ("scripts/bline_models_lib.py", "scripts/bline-models.py", "scripts/data/models-catalog.json",
            "scripts/bline-ctl.sh", "scripts/bline-router.py", "scripts/bline-ui.py", "scripts/bline_ui_lib.py",
            "scripts/install.sh", "tests/install/make-fake-machine.sh", "tests/install/fake-backend.py")
checks = 0
failures = []
procs = []

def check(name, cond, detail=""):
    global checks
    checks += 1
    if cond:
        print("  ok   %s" % name)
    else:
        failures.append("%s: %s" % (name, detail))
        print("  FAIL %s: %s" % (name, detail))

def load(rel):
    spec = importlib.util.spec_from_file_location("bline_models_lib", os.path.join(REPO, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def spawn(cmd, env=None, **kw):
    p = subprocess.Popen(cmd, env=env, **kw); procs.append(p); return p

def cleanup():
    for p in procs:
        try: p.terminate()
        except OSError: pass
    for p in procs:
        try: p.wait(timeout=5)
        except Exception: pass

def get(port, path, key=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Authorization": "Bearer %s" % key} if key else {})
    r = c.getresponse(); body = r.read().decode("utf-8", "replace"); c.close()
    return r.status, body

def wait_health(port, t=15):
    end = time.time() + t
    while time.time() < end:
        try:
            if get(port, "/health")[0] == 200:
                return True
        except OSError:
            pass
        time.sleep(0.1)
    check("port %d came up (/health 200)" % port, False, "nothing answered in %ds" % t)
    return False

M = {}

def fake_machine(tag, n, ram=256, extra_b60=False, rewrite=None):
    """A fake machine from tests/install/make-fake-machine.sh (N B70 cards + meminfo); rewrite maps the
    card device id 0xe223 onto 0xe222 (B65) or 0xe211 (B60) so all three models are covered."""
    if tag in M:
        return M[tag]
    d = os.path.join(work, "machine-" + tag)
    env = dict(os.environ)
    if extra_b60:
        env["EXTRA_B60"] = "1"
    subprocess.run(["bash", os.path.join(HERE, "make-fake-machine.sh"), d, str(n), str(ram)],
                   check=True, env=env, stdout=subprocess.DEVNULL)
    if rewrite:
        root = os.path.join(d, "sys", "bus", "pci", "devices")
        for addr in sorted(os.listdir(root)):
            f = os.path.join(root, addr, "device")
            try:
                if open(f, encoding="ascii").read().strip() == "0xe223":
                    open(f, "w", encoding="ascii").write("0x%s\n" % rewrite)
            except OSError:
                pass
    M[tag] = (os.path.join(d, "sys"), os.path.join(d, "meminfo"))
    return M[tag]

def base_env(sysfs, meminfo, ram=256, disk=500, models=None, home=None):
    """The BLINE_* hook env every run below gets: fake machine, fake RAM/disk, tmp HOME and models dir."""
    env = dict(os.environ)
    for k in ENV_KEYS:
        env.pop(k, None)
    env.update({"BLINE_SYSFS": sysfs, "BLINE_MEMINFO": meminfo,
                "BLINE_HOME": home or os.path.join(work, "empty-home"),
                "MODELS_DIR": models or os.path.join(work, "empty-models")})
    if ram is not None:
        env["BLINE_FAKE_RAM_GB"] = str(ram)
    if disk is not None:
        env["BLINE_FAKE_DISK_GB"] = str(disk)
    return env

def hw_env(lib, sysfs, meminfo, **kw):
    """detect_hardware() with only the documented env hooks set - the real $HOME, /sys and disk are never read."""
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in base_env(sysfs, meminfo, **kw).items() if k in ENV_KEYS})
        return lib.detect_hardware()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

def catalog_entries():
    with open(os.path.join(SCRIPTS, "data", "models-catalog.json"), encoding="utf-8") as fh:
        return {e["id"]: e for e in json.load(fh)["models"]}

def section1(lib):
    print("section 1: hardware + installed detection on fake machines")
    cases = (("0card", 0, None, None), ("1b70", 1, ("Arc Pro B70", 32), None),
             ("2b70", 2, ("Arc Pro B70", 32), None), ("4b70", 4, ("Arc Pro B70", 32), None),
             ("1b65", 1, ("Arc Pro B65", 32), "e222"), ("1b60", 1, ("Arc Pro B60", 24), "e211"),
             ("2b60", 2, ("Arc Pro B60", 24), "e211"),
             ("1b50", 1, ("Arc Pro B50", 16), "e212"), ("1b580", 1, ("Arc B580", 12), "e20b"),
             ("1b570", 1, ("Arc B570", 10), "e20c"))
    for tag, n, expect, rw in cases:
        s, m = fake_machine(tag, n, rewrite=rw)
        hw = hw_env(lib, s, m, ram=256, disk=500)
        got = [(c["model"], c["card_vram_gib"]) for c in hw["cards"]]
        check("%s -> %d card(s) %s" % (tag, n, expect or "none"),
              hw["card_count"] == n and got == ([expect] * n if expect else []), str(got))
    s1, m1 = M["1b70"]
    s2, m2 = M["2b70"]
    sb, mb = fake_machine("b70-plus-b60", 1, extra_b60=True)
    hw = hw_env(lib, sb, mb, ram=256, disk=500)
    check("EXTRA_B60 -> B70 + B60, one 24 GB", hw["card_count"] == 2
          and sorted((c["model"], c["card_vram_gib"]) for c in hw["cards"])
          == [("Arc Pro B60", 24), ("Arc Pro B70", 32)], str(hw["cards"]))
    for ram in (24, 29, 58, 59, 256):
        hw = hw_env(lib, s1, m1, ram=ram, disk=500)
        check("BLINE_FAKE_RAM_GB=%d -> ram_total == ram_available == %d" % (ram, ram),
              hw["ram_total_gib"] == ram and hw["ram_available_gib"] == ram,
              "%s/%s" % (hw["ram_total_gib"], hw["ram_available_gib"]))
    hw = hw_env(lib, s2, m2, disk=500, ram=None)             # no BLINE_FAKE_RAM_GB: the meminfo path
    check("meminfo path reads the fake machine (256 GiB)", hw["ram_total_gib"] == 256, str(hw["ram_total_gib"]))
    tri = os.path.join(work, "meminfo-truncate")
    open(tri, "w", encoding="ascii").write("MemTotal: %d kB\nMemAvailable: %d kB\n"
                                           % (58 * 1048576 + 524288, 58 * 1048576 + 524288))
    hw = hw_env(lib, s1, tri, disk=500, ram=None)
    check("meminfo kB truncated to whole GiB (58.5 -> 58)", hw["ram_total_gib"] == 58, str(hw["ram_total_gib"]))
    mroot = os.path.join(work, "models-s1")
    os.makedirs(os.path.join(mroot, "qwen4-35b-a3b-w4"))
    open(os.path.join(mroot, "qwen4-35b-a3b-w4", "weights.safetensors"), "w").close()
    os.makedirs(os.path.join(mroot, "empty-folder"))
    open(os.path.join(mroot, "stray-file"), "w").close()
    home = os.path.join(work, "home-nolayout"); os.makedirs(home)
    found = lib.detect_installed_models(models_root=mroot, bline_home=home)
    check("installed without layout, active false", found.get("qwen4-35b-a3b-w4", {}).get("installed") is True
          and found["qwen4-35b-a3b-w4"]["active"] is False, str(found))
    check("empty folder and stray file are not checkpoints",
          "empty-folder" not in found and "stray-file" not in found, str(sorted(found)))
    home2 = os.path.join(work, "home-layout"); os.makedirs(home2)
    open(os.path.join(home2, "layout"), "w", encoding="utf-8").write(
        "model=%s\n" % os.path.join(mroot, "qwen4-35b-a3b-w4"))
    found = lib.detect_installed_models(models_root=mroot, bline_home=home2)
    check("active true with the layout model= line", found["qwen4-35b-a3b-w4"]["active"] is True, str(found))
    home3 = os.path.join(work, "home-running"); os.makedirs(os.path.join(home3, "run"))
    sup = subprocess.Popen(["/usr/bin/env", "BLINE_TAG=%s:supervisor" % home3, "sleep", "60"]); procs.append(sup)
    open(os.path.join(home3, "run", "supervisor.pid"), "w").write("%d\n" % sup.pid)
    for _ in range(50):                                # setup: the tagged supervisor must be visible first
        if lib._supervisor_pid(home3) is not None:
            break
        time.sleep(0.1)
    split = os.path.join(work, "meminfo-split")
    open(split, "w", encoding="ascii").write("MemTotal: %d kB\nMemAvailable: %d kB\n"
                                             % (256 * 1048576, 100 * 1048576))
    hw = hw_env(lib, s1, split, disk=500, ram=None, home=os.path.join(work, "empty-home"))
    check("stopped: ram_available is the meminfo figure (100 of 256)",
          hw["layout_running"] is False and hw["ram_available_gib"] == 100 and hw["ram_total_gib"] == 256,
          "%s %s/%s" % (hw["layout_running"], hw["ram_available_gib"], hw["ram_total_gib"]))
    hw = hw_env(lib, s1, split, disk=500, ram=None, home=home3)
    check("running layout: layout_running true, ram_available == ram_total (install.sh:527)",
          hw["layout_running"] is True and hw["ram_available_gib"] == hw["ram_total_gib"] == 256,
          "%s %s/%s" % (hw["layout_running"], hw["ram_available_gib"], hw["ram_total_gib"]))

def section2(lib, entries):
    print("section 2: the fit matrix - the five exact source verdicts")
    e8, e4 = entries["qwen4-35b-a3b-int8"], entries["qwen4-35b-a3b-int4"]
    s1, m1 = M["1b70"]; s2, m2 = M["2b70"]; s60, m60 = M["1b60"]
    hw = hw_env(lib, s1, m1, ram=58, disk=500)
    fit = lib.evaluate_fit(e8, hw, None)
    check("1x B70 / 58 GiB / int8 -> does-not-fit", fit["status"] == "does-not-fit", str(fit))
    check("  ...names the exact 59 GiB need", any("59 GiB" in r for r in fit["reasons"]), str(fit["reasons"]))
    check("  ...hints 2 cards per copy needs only 29 GiB", any("29 GiB" in n for n in fit["notes"]), str(fit["notes"]))
    hw = hw_env(lib, s1, m1, ram=64, disk=500)
    fit = lib.evaluate_fit(e8, hw, None)
    check("1x B70 / 64 GiB / int8 -> fits-slower at tp 1",
          fit["status"] == "fits-slower" and fit["recommended_tp"] == 1, str(fit))
    check("  ...names the measured 152 tok/s", any("152 tok/s" in n for n in fit["notes"]), str(fit["notes"]))
    hw = hw_env(lib, s2, m2, ram=32, disk=500)
    fit = lib.evaluate_fit(e8, hw, None)
    check("2x B70 / 32 GiB / int8 -> fits at tp 2 (29 GiB)",
          fit["status"] == "fits" and fit["recommended_tp"] == 2 and fit["reasons"] == [], str(fit))
    hw = hw_env(lib, s60, m60, ram=256, disk=500)
    fit = lib.evaluate_fit(e4, hw, None)
    check("1x B60 / int4 -> not refused (rc2 supports the 24 GB B60 with its smaller preset)",
          fit["status"] in ("fits", "fits-slower"), str(fit))
    check("  ...no reason names a 32 GB card requirement", not any("32 GB" in r for r in fit["reasons"]), str(fit["reasons"]))
    fit = lib.evaluate_fit(e8, hw, None)
    check("1x B60 / int8 -> does-not-fit (the 8-bit experts need a 32 GB card)", fit["status"] == "does-not-fit", str(fit))
    check("  ...names the 32 GB card requirement vs the 24 GB found",
          any("32 GB" in r and "24 GB" in r for r in fit["reasons"]), str(fit["reasons"]))
    hw = hw_env(lib, s2, m2, ram=256, disk=20)
    fit = lib.evaluate_fit(e4, hw, None)
    check("low disk / int4 -> needs-disk", fit["status"] == "needs-disk", str(fit))
    check("  ...names %d GiB needed vs 20 free" % e4["disk_need_gib"],
          any(("needs %d GiB disk" % e4["disk_need_gib"]) in r and "20 GiB free" in r for r in fit["reasons"]),
          str(fit["reasons"]))
    mroot = os.path.join(work, "models-fit")
    os.makedirs(os.path.join(mroot, e4["local_dir_name"]))
    open(os.path.join(mroot, e4["local_dir_name"], "weights.safetensors"), "w").close()
    found = lib.detect_installed_models(models_root=mroot, bline_home=os.path.join(work, "empty-home"))
    fit = lib.evaluate_fit(e4, hw_env(lib, s2, m2, ram=256, disk=20), found)
    check("installed model skips the disk check (still fits on 20 GiB free)", fit["status"] == "fits", str(fit))

    # Gap 7 regression tests: min_vram_per_card_gib_by_tp, small cards (B580/B570/B50), 32 GB desktop low-RAM, qwen38, RadixArk licence
    s2b60, m2b60 = M["2b60"]; sb580, mb580 = M["1b580"]; s4, m4 = M["4b70"]
    hw_1b60 = hw_env(lib, s60, m60, ram=256, disk=500)
    for mid in ("flint-int4", "qwen38-27b-swift15", "qwen38-27b-autoround", "nanbeige43-33b-int4"):
        f_1b60 = lib.evaluate_fit(entries[mid], hw_1b60, None)
        check("1x B60 (24 GB) / %s -> does-not-fit (tp1 needs 32 GB, tp2 needs 2x24 GB)" % mid,
              f_1b60["status"] == "does-not-fit" and any("32 GB" in r for r in f_1b60["reasons"]), str(f_1b60))
    hw_2b60 = hw_env(lib, s2b60, m2b60, ram=256, disk=500)
    f_flint2 = lib.evaluate_fit(entries["flint-int4"], hw_2b60, None)
    check("2x B60 (24 GB) / flint-int4 -> fits at tp 2 (24 GB per card)",
          f_flint2["status"] == "fits" and f_flint2["recommended_tp"] == 2, str(f_flint2))

    hw_b580 = hw_env(lib, sb580, mb580, ram=64, disk=500)
    f_b580 = lib.evaluate_fit(e4, hw_b580, None)
    check("1x B580 (12 GB) / int4 -> detects 12 GB Arc B580 (not 0 cards) and hints --small-cards",
          f_b580["status"] == "does-not-fit"
          and any("12 GB" in r and "B580" in r for r in f_b580["reasons"])
          and any("--small-cards" in n for n in f_b580["notes"]), str(f_b580))

    # 32 GB desktop (MemTotal=31 GiB, MemAvailable=24 GiB): Qwen4 fits via --low-ram auto (11 GiB floor)
    mem32 = os.path.join(work, "meminfo-32g-desktop")
    open(mem32, "w", encoding="ascii").write("MemTotal: %d kB\nMemAvailable: %d kB\n" % (31 * 1048576, 24 * 1048576))
    hw_32g = hw_env(lib, s60, mem32, ram=None, disk=500)
    f_32g = lib.evaluate_fit(e4, hw_32g, None)
    check("32 GB desktop (31 total / 24 avail) + 1x B60 / int4 -> fits-slower via --low-ram auto (11 GiB floor)",
          f_32g["status"] == "fits-slower" and f_32g["recommended_tp"] == 1
          and any("low-RAM" in n and "11 GiB" in n for n in f_32g["notes"]), str(f_32g))
    mem32_tight = os.path.join(work, "meminfo-32g-tight")
    open(mem32_tight, "w", encoding="ascii").write("MemTotal: %d kB\nMemAvailable: %d kB\n" % (31 * 1048576, 8 * 1048576))
    f_32g_tight = lib.evaluate_fit(e4, hw_env(lib, s60, mem32_tight, ram=None, disk=500), None)
    check("32 GB desktop with only 8 GiB free / int4 -> does-not-fit (needs 11 GiB)",
          f_32g_tight["status"] == "does-not-fit" and any("11 GiB" in r for r in f_32g_tight["reasons"]), str(f_32g_tight))

    # qwen38-flash-next-w4a16 wired to bline_install_sh + real sizes + Apache-2.0 RadixArk licence
    eq38 = entries["qwen38-flash-next-w4a16"]
    check("qwen38-flash-next-w4a16 wired to bline_install_sh with --model qwen38 and 181/175 sizes",
          eq38["tier"] == "bline" and eq38["install_mode"] == "bline_install_sh"
          and eq38["install_args"] == ["--model", "qwen38"]
          and eq38["download_gib"] == 181 and eq38["disk_need_gib"] == 175
          and eq38["download_gib_approx"] is False and eq38["ram_gib_by_tp"] == {"1": 64, "2": 48, "4": 32},
          str({k: eq38.get(k) for k in ("tier", "install_mode", "install_args", "download_gib", "disk_need_gib", "ram_gib_by_tp")}))
    f_q38_4 = lib.evaluate_fit(eq38, hw_env(lib, s4, m4, ram=64, disk=500), None)
    check("4x B70 / qwen38-flash-next-w4a16 -> fits at tp 4",
          f_q38_4["status"] == "fits" and f_q38_4["recommended_tp"] == 4, str(f_q38_4))
    check("RadixArk DFlash2 licence updated to Apache-2.0 across all Qwen4 entries",
          all("Apache-2.0" in entries[k]["license_note"] and "no licence published" not in entries[k]["license_note"]
              for k in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "qwen4-35b-a3b-bf16")))

def section2_drift(entries):
    print("section 2b: drift check - install.sh RAM constants vs the catalog")
    text = open(os.path.join(SCRIPTS, "install.sh"), encoding="utf-8", errors="replace").read()
    vals = {}
    for name in ("ENGRAM_GIB", "RAM_MARGIN_GIB", "W8_ONE_CARD_EXPERTS_GIB"):
        m = re.search(r"^%s=(\d+)" % name, text, re.M)
        check("install.sh defines %s" % name, m is not None, "no ^%s=<n> line" % name)
        vals[name] = int(m.group(1)) if m else None
    if any(v is None for v in vals.values()):
        return
    eng, margin, w8 = vals["ENGRAM_GIB"], vals["RAM_MARGIN_GIB"], vals["W8_ONE_CARD_EXPERTS_GIB"]
    m = re.search(r"^compute_layout\(\)\s*\{.*?^\}", text, re.M | re.S)
    body = m.group(0) if m else ""
    check("compute_layout() still exercises all three constants",
          bool(m) and all(n in body for n in vals), "constants missing from compute_layout()")
    two, one8 = eng + margin, eng + w8 + margin
    check("parsed floors match the spec figures (29 / 59 GiB)", (two, one8) == (29, 59), "%d / %d" % (two, one8))
    for mid in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "qwen4-35b-a3b-bf16"):
        e, ram = entries[mid], entries[mid]["ram_gib_by_tp"]
        want1 = one8 if e.get("install_args") == ["--bits", "8"] else two
        check("catalog %s ram_gib_by_tp %s matches install.sh (%d 1c / %d 2c)" % (mid, ram, want1, two),
              ram.get("1") == want1 and ram.get("2") == two, str(ram))

STUB_SH = "#!/bin/sh\nprintf '%%s\\037' \"$@\" >> \"%s\"\nprintf '\\n' >> \"%s\"\nexit 0\n"

def calls(log):
    """One recorded argv per line, arguments \\037-separated (the stub format below)."""
    if not os.path.exists(log):
        return []
    out = []
    with open(log, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                out.append(line.rstrip("\x1f").split("\x1f"))
    return out

def cli_tree():
    """A repo copy whose install.sh / download-model.sh are recording stubs (argv -> log, exit 0)."""
    d = os.path.join(work, "cli")
    os.makedirs(os.path.join(d, "scripts", "data"), exist_ok=True)
    for f in ("bline-models.py", "bline_models_lib.py"):
        shutil.copyfile(os.path.join(SCRIPTS, f), os.path.join(d, "scripts", f))
    shutil.copyfile(os.path.join(SCRIPTS, "data", "models-catalog.json"),
                    os.path.join(d, "scripts", "data", "models-catalog.json"))
    for name in ("install.sh", "download-model.sh"):
        log = os.path.join(d, name + ".log")
        with open(os.path.join(d, "scripts", name), "w", encoding="utf-8") as fh:
            fh.write(STUB_SH % (log, log))
        os.chmod(os.path.join(d, "scripts", name), 0o755)
    return d

def run_cli(clid, args, env):
    return subprocess.run([sys.executable, "-I", os.path.join(clid, "scripts", "bline-models.py")] + args,
                          env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)

def section3(entries):
    print("section 3: CLI - exact forwarded argv, refusals, exit codes")
    clid = cli_tree()
    s2, m2 = M["2b70"]; s0, m0 = M["0card"]
    home = os.path.join(work, "cli-home"); os.makedirs(home, exist_ok=True)
    models = os.path.join(work, "cli-models"); os.makedirs(models, exist_ok=True)
    env = base_env(s2, m2, ram=256, disk=500, models=models, home=home)
    ilog, dlog = os.path.join(clid, "install.sh.log"), os.path.join(clid, "download-model.sh.log")
    e8, e4, ef = entries["qwen4-35b-a3b-int8"], entries["qwen4-35b-a3b-int4"], entries["flint-int4"]
    r = run_cli(clid, ["install", "qwen4-35b-a3b-int8", "--dry-run"], env)
    check("int8 --dry-run exits 0", r.returncode == 0, (r.stdout + r.stderr)[-400:])
    check("  install.sh stub got exactly --bits 8 --dry-run", calls(ilog) == [["--bits", "8", "--dry-run"]],
          str(calls(ilog)))
    check("  catalog int8 install_args is --bits 8", e8["install_args"] == ["--bits", "8"], str(e8["install_args"]))
    folder = os.path.join(models, "already-here")
    r = run_cli(clid, ["install", "qwen4-35b-a3b-int4", "--dry-run", "--no-serve",
                       "--models-dir", models, "--model-dir", folder], env)
    want = ["--bits", "4", "--dry-run", "--no-serve", "--models-dir", models, "--model-dir", folder]
    check("install_args + every forwarded flag arrive in order", calls(ilog)[-1:] == [want], str(calls(ilog)[-1:]))
    r = run_cli(clid, ["install", "flint-int4", "--yes"], env)
    check("flint-int4 --yes exits 0", r.returncode == 0, (r.stdout + r.stderr)[-400:])
    check("  download-model.sh stub got exactly the repo + folder",
          calls(dlog) == [[ef["repo"], ef["local_dir_name"]]], str(calls(dlog)))
    check("  an upstream model never touches install.sh", len(calls(ilog)) == 2, str(calls(ilog)))
    check("  the launch command is printed", ("XEN_MODEL_ENV=%s" % ef["preset"]) in r.stdout, r.stdout[-300:])
    imp = os.path.join(models, "usb-copy")
    r = run_cli(clid, ["install", "qwen4-35b-a3b-int4", "--dry-run", "--downloader", "native", "--import-dir", imp,
                       "--import-dir", imp + "2", "--mirror", "huggingface"], env)
    check("downloads: --downloader/--import-dir/--mirror reach install.sh (B-Line pre-baked models)",
          calls(ilog)[-1:] == [["--bits", "4", "--dry-run", "--downloader", "native", "--import-dir", imp, "--import-dir", imp + "2",
                                "--mirror", "huggingface"]], str(calls(ilog)[-1:]))
    r = run_cli(clid, ["install", "qwen4-35b-a3b-int4", "--dry-run", "--mirror", "bad name;rm"], env)
    check("downloads: a mirror name that is not plain is refused", r.returncode == 2, str(r.returncode) + r.stderr[-200:])
    n_i = len(calls(ilog))
    r = run_cli(clid, ["install", "flint-int4", "--yes", "--downloader", "native"], env)
    check("downloads: for an upstream model they are ignored with a warning, install.sh is not touched",
          r.returncode == 0 and "apply to B-Line pre-baked models only" in (r.stdout + r.stderr) and len(calls(ilog)) == n_i,
          (r.stdout + r.stderr)[-300:])
    s4, m4 = M["4b70"]
    env4 = base_env(s4, m4, ram=128, disk=500, models=models, home=home)
    r = run_cli(clid, ["install", "qwen38-flash-next-w4a16", "--dry-run"], env4)
    check("qwen38-flash-next-w4a16 --dry-run routes through install.sh --model qwen38",
          r.returncode == 0 and calls(ilog)[-1:] == [["--model", "qwen38", "--dry-run"]], str(calls(ilog)[-1:]))
    before = (len(calls(ilog)), len(calls(dlog)))
    r = run_cli(clid, ["install", "no-such-model"], env)
    check("unknown id exits 2", r.returncode == 2, str(r.returncode))
    check("  ...and lists the valid ids", "flint-int4" in r.stderr and "qwen4-35b-a3b-int8" in r.stderr,
          (r.stderr + r.stdout)[-300:])
    check("  stubs never invoked", (len(calls(ilog)), len(calls(dlog))) == before, str(before))
    r = run_cli(clid, ["install", "qwen4-35b-a3b-int8", "--yes"], base_env(s0, m0, ram=256, disk=500,
                                                                             models=models, home=home))
    check("0-card machine: does-not-fit refusal exits 1", r.returncode == 1, str(r.returncode))
    check("  ...refusal happens before any stub runs", (len(calls(ilog)), len(calls(dlog))) == before,
          str(calls(ilog) + calls(dlog)))
    r = run_cli(clid, ["install", "flint-int4"], env)
    check("non-TTY upstream without --yes exits 2", r.returncode == 2 and "--yes" in r.stderr,
          "%d %s" % (r.returncode, r.stderr[-200:]))
    r = run_cli(clid, ["install", "qwen4-35b-a3b-int8"], env)
    check("non-TTY bline install without --yes exits 2", r.returncode == 2 and "--yes" in r.stderr,
          "%d %s" % (r.returncode, r.stderr[-200:]))
    check("  stubs still never invoked", (len(calls(ilog)), len(calls(dlog))) == before, str(before))
    for with_layout in (False, True):
        h = os.path.join(work, "ctl-home-%d" % with_layout); os.makedirs(h, exist_ok=True)
        if with_layout:
            open(os.path.join(h, "layout"), "w", encoding="utf-8").write("model=%s\n" % os.path.join(models, "x"))
        e = base_env(s2, m2, ram=256, disk=500, models=models, home=h)
        r = subprocess.run([os.path.join(SCRIPTS, "bline-ctl.sh"), "models", "list"], env=e,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        check("bline-ctl.sh models list exits 0 %s a layout" % ("with" if with_layout else "without"),
              r.returncode == 0 and "qwen4-35b-a3b-int8" in r.stdout,
              "%d %s" % (r.returncode, (r.stdout + r.stderr)[-300:]))

def section4(entries):
    print("section 4: GET /ui/api/models on ephemeral bline-router.py + bline-ui.py")
    keyfile = os.path.join(work, "api-key")
    open(keyfile, "w", encoding="utf-8").write(KEY + "\n")
    s2, m2 = M["2b70"]
    models = os.path.join(work, "api-models"); os.makedirs(models, exist_ok=True)
    home = os.path.join(work, "api-home"); os.makedirs(home, exist_ok=True)
    env = base_env(s2, m2, ram=256, disk=500, models=models, home=home)
    bport = free_port()
    spawn([sys.executable, "-I", os.path.join(HERE, "fake-backend.py"), "--port", str(bport),
           "--name", "sub6", "--key-file", keyfile])
    wait_health(bport)
    ports = []
    for script in ("bline-router.py", "bline-ui.py"):
        p = free_port()
        spawn([sys.executable, "-I", os.path.join(SCRIPTS, script), "--listen", "127.0.0.1:%d" % p,
               "--key-file", keyfile, "--backend", "http://127.0.0.1:%d" % bport, "--sysfs", "",
               "--health-interval", "0.5", "--health-fails", "3"], env=env)
        wait_health(p)
        ports.append((script, p))
    for name, port in ports:
        code, body = get(port, "/ui/api/models")
        check("%s: 401 without a key" % name, code == 401, "%d %s" % (code, body[:120]))
        wrong, _ = get(port, "/ui/api/models", key="not-the-fake-key-000000")
        check("%s: 401 with a wrong key" % name, wrong == 401, str(wrong))
        code, body = get(port, "/ui/api/models", key=KEY)
        check("%s: 200 with the fake key" % name, code == 200, "%d %s" % (code, body[:200]))
        if code != 200:
            continue
        payload = json.loads(body)
        hw = payload["hardware"]
        check("%s: payload reflects the fake machine" % name,
              hw["card_count"] == 2 and hw["ram_total_gib"] == 256 and hw["disk_free_gib"] == 500
              and hw["models_dir"] == "api-models" and hw["layout_running"] is False, str(hw))
        check("%s: %d models, each with id/fit/installed/active" % (name, len(entries)),
              len(payload["models"]) == len(entries)
              and all({"id", "fit", "installed", "active"} <= set(m) for m in payload["models"])
              and all(m["fit"]["status"] in VERDICTS for m in payload["models"]), "")
        check("%s: nothing installed on an empty models dir" % name,
              all(m["installed"] is False and m["active"] is False for m in payload["models"]), "")
        _, body401 = get(port, "/ui/api/models")
        scan = body + body401
        check("%s: payload carries neither the key nor the key file path" % name,
              KEY not in scan and keyfile not in scan, "")
        check("%s: no absolute local path in the payload" % name,
              work not in scan and models not in scan and "/home/" not in scan and "/root/" not in scan, "")

def section5():
    print("section 5: review fixes (null sizes, index.html picker)")
    spec = importlib.util.spec_from_file_location("bline_models_cli", os.path.join(REPO, "scripts/bline-models.py"))
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    line = cli.sizes({"download_gib": None, "disk_need_gib": None})
    check("sizes(): null download/disk never prints None", "None" not in line and "?" in line, line)
    ui_src = (
        open(os.path.join(REPO, "scripts/ui/index.html"), encoding="utf-8").read()
        + "\n"
        + open(os.path.join(REPO, "scripts/ui/app.js"), encoding="utf-8").read()
    )
    check("Fits-my-box filter excludes needs-disk and does-not-fit",
          'fit.status === "fits" || fit.status === "fits-slower"' in ui_src)
    check("copy-install text names the repo folder", "cd <your B-Line folder> && scripts/bline-ctl.sh models install" in ui_src)

def section6_unified(entries):
    print("section 6: unified flagship hubs, GPU tier auto-select, modular --with add-ons & shared engram_tables_dir")
    clid = cli_tree()
    # Stub `hf` executable on PATH for testing live unified install execution without network
    bin_dir = os.path.join(clid, "stub-bin")
    os.makedirs(bin_dir, exist_ok=True)
    hf_log = os.path.join(clid, "hf.log")
    hf_stub = os.path.join(bin_dir, "hf")
    with open(hf_stub, "w", encoding="utf-8") as fh:
        fh.write(STUB_SH % (hf_log, hf_log))
    os.chmod(hf_stub, 0o755)

    # 1. Legacy 3 install.sh-pinned entries are untouched & all 4 unified hubs exist
    check("legacy 3 install.sh-pinned repos preserved intact",
          entries["qwen4-35b-a3b-int4"]["repo"] == "nxtlvltech/Qwen4-35B-A3B-B-Line-int4"
          and entries["qwen4-35b-a3b-int8"]["repo"] == "nxtlvltech/Qwen4-35B-A3B-B-Line-int8"
          and entries["deepseek41-flash-1214-iq"]["repo"] == "nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ")
    for uid, repo in (
        ("bline-mini", "nxtlvltech/B-Line-Mini-Inkling-2-Mini"),
        ("cascade3", "nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line"),
        ("muse-glimmer", "nxtlvltech/Muse-Glimmer-1.5-30B-B-Line"),
        ("nemochonk", "nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line"),
    ):
        e = entries.get(uid) or {}
        check("unified hub %s registered -> %s" % (uid, repo),
              e.get("install_mode") == "unified_hf" and e.get("repo") == repo and bool(e.get("tiers")) and bool(e.get("addons")),
              str(e.get("repo")))

    models = os.path.join(work, "u-models"); os.makedirs(models, exist_ok=True)
    home = os.path.join(work, "u-home"); os.makedirs(home, exist_ok=True)
    settings_file = os.path.join(work, "u-bline-settings", "settings")

    def uenv(tag, ram=256, disk=500):
        s, m = M[tag]
        e = base_env(s, m, ram=ram, disk=disk, models=models, home=home)
        e["BLINE_SETTINGS_FILE"] = settings_file
        e["PATH"] = bin_dir + os.pathsep + e.get("PATH", "")
        return e

    # 2. GPU tier auto-selection across 12 / 16 / 24 / 32 GB, 2x B60, 2x B70, 4x B70
    auto_cases = (
        ("1b580", "bline-mini", "B580-12GB-IQ2_S-Mix", 1),
        ("1b50", "bline-mini", "B50-16GB-IQ3_S", 1),
        ("1b60", "bline-mini", "B70-B60-NVFP4-MXFP8-Q8", 1),
        ("1b70", "bline-mini", "B70-B60-NVFP4-MXFP8-Q8", 1),
        ("1b580", "cascade3", "B580-12GB-IQ2_S", 1),
        ("1b50", "cascade3", "B50-16GB-IQ3_S", 1),
        ("1b70", "cascade3", "B70-B60-NVFP4-Q8", 1, ["B70-B60-NVFP4-Q8/*"]),
        ("2b70", "cascade3", "B70-B60-NVFP4-Q8", 2, ["B70-B60-NVFP4-Q8/*"]),
        ("1b50", "muse-glimmer", "IQ4-XS", 1, ["IQ4-XS/*"]),
        ("1b60", "muse-glimmer", "W4-g32", 1, ["W4-g32/*"]),
        ("2b70", "muse-glimmer", "QAT-g256", 2, ["W4-g32/*", "QAT-g256/*"]),
        ("2b60", "nemochonk", "2xB60-Mixed", 2, ["2xB60-Mixed/*"]),
        ("2b70", "nemochonk", "MXFP4-Q8", 2, ["MXFP4-Q8/*"]),
        ("4b70", "nemochonk", "MXFP4-Q8", 4, ["MXFP4-Q8/*"]),
    )
    for item in auto_cases:
        tag, mid, want_tier, want_tp = item[:4]
        want_inc = item[4] if len(item) > 4 else [want_tier + "/*"]
        r = run_cli(clid, ["install", mid, "--dry-run", "--json"], uenv(tag))
        ok = r.returncode == 0
        plan = json.loads(r.stdout) if ok else {}
        check("auto-tier %s on %s -> %s (tp %d)" % (mid, tag, want_tier, want_tp),
              ok and plan.get("tier") == want_tier and plan.get("tp") == want_tp
              and plan.get("includes") == want_inc,
              (r.stdout + r.stderr)[-250:])

    # 3. Hardware refusal on too-small card or incompatible explicit tier
    r = run_cli(clid, ["install", "muse-glimmer", "--dry-run"], uenv("1b580"))
    check("muse-glimmer (30B dense, >= 13.8 GiB) on 1x B580 (12 GB) refused (exit 1)", r.returncode == 1, str(r.returncode))
    r = run_cli(clid, ["install", "nemochonk", "--dry-run"], uenv("1b580"))
    check("nemochonk on 1x B580 refused (exit 1)", r.returncode == 1, str(r.returncode))
    r = run_cli(clid, ["install", "nemochonk", "--tier", "MXFP4-Q8", "--dry-run"], uenv("2b60"))
    check("nemochonk explicit --tier MXFP4-Q8 on 2x B60 (24 GB) refused (exit 1)",
          r.returncode == 1 and "32 GB" in r.stdout, "%d %s" % (r.returncode, r.stdout[-200:]))

    # 4. Shared global engram_tables_dir persistence (~/.bline/settings) across ALL 4 hubs
    eng_dir = os.path.join(work, "shared-engram-l1")
    os.makedirs(eng_dir, exist_ok=True)
    open(os.path.join(eng_dir, "engram-L1.json"), "w", encoding="utf-8").write("{}\n")
    r = run_cli(clid, ["set-engram-dir", eng_dir], uenv("2b70"))
    check("set-engram-dir exits 0 and writes settings file",
          r.returncode == 0 and os.path.isfile(settings_file), r.stdout + r.stderr)
    r = run_cli(clid, ["get-engram-dir"], uenv("2b70"))
    check("get-engram-dir returns exact saved shared path",
          r.returncode == 0 and r.stdout.strip() == os.path.realpath(eng_dir), r.stdout)

    # Dry-run with --engram-tables MUST NOT overwrite saved settings
    other_eng = os.path.join(work, "other-engram-dir")
    r = run_cli(clid, ["install", "bline-mini", "--with", "engram", "--engram-tables", other_eng, "--dry-run", "--json"], uenv("1b70"))
    plan_other = json.loads(r.stdout) if r.returncode == 0 else {}
    r_chk = run_cli(clid, ["get-engram-dir"], uenv("1b70"))
    check("--dry-run --engram-tables previews override without mutating saved settings",
          r.returncode == 0 and plan_other.get("engram_tables_dir") == os.path.abspath(other_eng)
          and r_chk.stdout.strip() == os.path.realpath(eng_dir), str(plan_other.get("engram_tables_dir")))

    # Reusing the ONE saved engram_tables_dir across all 4 unified hubs
    for mid, tag, graft_sub in (
        ("bline-mini", "1b70", "Engram-L18-Coda-V3"),
        ("cascade3", "2b70", "Engram-L1-V3"),
        ("muse-glimmer", "2b70", "Engram-L1-Graft-V3"),
        ("nemochonk", "4b70", "Engram-L1-Graft-V3"),
    ):
        r = run_cli(clid, ["install", mid, "--with", "drafter,vision,engram", "--dry-run", "--json"], uenv(tag))
        pl = json.loads(r.stdout) if r.returncode == 0 else {}
        check("shared engram_tables_dir auto-wired into %s launch cmd" % mid,
              r.returncode == 0
              and (graft_sub + "/*") in (pl.get("includes") or [])
              and ("--engram-tables %s" % os.path.realpath(eng_dir)) in (pl.get("launch_cmd") or "")
              and "build/bline-server" in (pl.get("launch_cmd") or ""),
              str(pl.get("launch_cmd")))

    # 5. Deduplication (--tier QAT-g256 --with qat,drafter,kvqsa) + invalid args exit 2
    r = run_cli(clid, ["install", "muse-glimmer", "--tier", "QAT-g256", "--with", "qat,drafter,kvqsa", "--dry-run", "--json"], uenv("2b70"))
    pl_m = json.loads(r.stdout) if r.returncode == 0 else {}
    check("muse-glimmer QAT-g256 includes W4-g32 base, deduplicates QAT-g256/*, and serves W4-g32",
          r.returncode == 0 and pl_m.get("includes") == ["W4-g32/*", "QAT-g256/*", "DBlaze-P8/*", "KVQSA-13Global/*"]
          and pl_m.get("serve_subfolder") == "W4-g32"
          and "--drafter-model" in pl_m.get("launch_cmd", "") and "--qsa-model" in pl_m.get("launch_cmd", ""),
          str(pl_m.get("includes")))

    check("unknown --tier exits 2",
          run_cli(clid, ["install", "bline-mini", "--tier", "NO-SUCH-TIER", "--dry-run"], uenv("1b70")).returncode == 2)
    check("unknown --with add-on exits 2",
          run_cli(clid, ["install", "bline-mini", "--with", "bogus", "--dry-run"], uenv("1b70")).returncode == 2)
    check("--with none,drafter exits 2",
          run_cli(clid, ["install", "bline-mini", "--with", "none,drafter", "--dry-run"], uenv("1b70")).returncode == 2)
    check("set-engram-dir rejects newline injection (exit 2)",
          run_cli(clid, ["set-engram-dir", "/tmp/good\n/tmp/evil"], uenv("1b70")).returncode == 2)

    # 6. Non-TTY without --yes exits 2 (hf stub untouched), --yes invokes exact hf download argv
    check("non-TTY unified install without --yes exits 2",
          run_cli(clid, ["install", "bline-mini", "--with", "selfspec,vision"], uenv("1b580")).returncode == 2
          and calls(hf_log) == [])
    r = run_cli(clid, ["install", "bline-mini", "--tier", "B580-12GB-IQ2_S-128K",
                       "--with", "selfspec,vision", "--yes"], uenv("1b580"))
    want_hf = ["download", "nxtlvltech/B-Line-Mini-Inkling-2-Mini",
               "--include", "B580-12GB-IQ2_S-128K/*",
               "--include", "SelfSpec-1Loop-LoRA/*",
               "--include", "Vision-Q8/*",
               "--local-dir", os.path.join(models, "bline-mini")]
    check("unified install --yes executes exact hf download --include argv and prints bline-server",
          r.returncode == 0 and calls(hf_log) == [want_hf]
          and "build/bline-server" in r.stdout and "--selfspec-lora" in r.stdout and "--vision-model" in r.stdout,
          "%d %s" % (r.returncode, str(calls(hf_log)) + r.stdout[-250:]))

    # 6b. dory2 unified hub: auto picks Q8_0 on 1x B580 (12 GB), falls back to W4_G32-Q8 on 1x B570 (10 GB),
    #     handles --tier auto, case-normalized tier id, and auto-wires --engram-tables + --engram-graft
    r = run_cli(clid, ["info", "dory2", "--json"], uenv("1b580"))
    dory_info = json.loads(r.stdout) if r.returncode == 0 else {}
    check("models info dory2 --json recommends Q8_0 on 1x B580 (12 GB)",
          r.returncode == 0 and dory_info.get("recommended_tier") == "Q8_0" and dory_info.get("recommended_tier_tp") == 1,
          str(dory_info.get("recommended_tier")))
    r_b570 = run_cli(clid, ["info", "dory2", "--json"], uenv("1b570"))
    dory_b570 = json.loads(r_b570.stdout) if r_b570.returncode == 0 else {}
    check("models info dory2 --json falls back to W4_G32-Q8 on 1x B570 (10 GB)",
          r_b570.returncode == 0 and dory_b570.get("recommended_tier") == "W4_G32-Q8" and dory_b570.get("recommended_tier_tp") == 1,
          str(dory_b570.get("recommended_tier")))
    open(hf_log, "w").close()
    r_auto = run_cli(clid, ["install", "dory2", "--tier", "auto", "--yes"], uenv("1b580"))
    want_dory_auto = ["download", "nxtlvltech/NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line",
                      "--include", "Q8_0/*",
                      "--local-dir", os.path.join(models, "dory2-4b")]
    check("dory2 unified install --tier auto --yes on 1x B580 downloads Q8_0",
          r_auto.returncode == 0 and calls(hf_log) == [want_dory_auto] and "build/bline-server" in r_auto.stdout,
          "%d %s" % (r_auto.returncode, str(calls(hf_log)) + r_auto.stdout[-250:]))
    open(hf_log, "w").close()
    r = run_cli(clid, ["install", "dory2", "--tier", "w4_g32-q8", "--with", "engram", "--yes"], uenv("1b580"))
    want_dory_hf = ["download", "nxtlvltech/NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line",
                    "--include", "W4_G32-Q8/*",
                    "--include", "Engram-L1/*",
                    "--local-dir", os.path.join(models, "dory2-4b")]
    check("dory2 unified install --tier w4_g32-q8 --with engram --yes executes exact hf argv & wires --engram-tables",
          r.returncode == 0 and calls(hf_log) == [want_dory_hf]
          and "--engram-graft" in r.stdout
          and ("--engram-tables %s" % os.path.realpath(eng_dir)) in r.stdout,
          "%d %s" % (r.returncode, str(calls(hf_log)) + r.stdout[-250:]))

    # 7. models info --json on unified hub exposes recommended_tier with zero local paths
    r = run_cli(clid, ["info", "cascade3", "--json"], uenv("1b50"))
    info_j = json.loads(r.stdout) if r.returncode == 0 else {}
    check("models info cascade3 --json recommends B50-16GB-IQ3_S on 1x B50",
          r.returncode == 0 and info_j.get("recommended_tier") == "B50-16GB-IQ3_S" and info_j.get("recommended_tier_tp") == 1,
          str(info_j.get("recommended_tier")))


def section7_wizard_and_ptl(lib, entries):
    print("section 7: Panther Lake iGPU detection + First-Launch Setup Wizard build_wizard_catalog() API")
    spec = importlib.util.spec_from_file_location("bline_models_cli_wiz", os.path.join(REPO, "scripts/bline-models.py"))
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)

    # Panther Lake 64 GB laptop (0 cards discrete, 0xb080 iGPU)
    s_ptl, m_ptl = fake_machine("ptl64", 0, ram=64)
    open(os.path.join(s_ptl, "bus", "pci", "devices", "0000:00:02.0", "device"), "w", encoding="ascii").write("0xb080\n")
    hw_ptl64 = hw_env(lib, s_ptl, m_ptl, ram=None, disk=500)
    check("Panther Lake 0xb080 (64 GiB RAM) -> 1 integrated card with 56 GB unified budget",
          hw_ptl64["card_count"] == 1 and hw_ptl64["cards"][0].get("integrated") is True
          and hw_ptl64["cards"][0]["card_vram_gib"] == 56,
          str(hw_ptl64["cards"]))

    # Discrete card overrides Panther Lake iGPU when both are present
    s_mix, m_mix = fake_machine("ptl-plus-b70", 1, ram=64)
    open(os.path.join(s_mix, "bus", "pci", "devices", "0000:00:02.0", "device"), "w", encoding="ascii").write("0xb080\n")
    hw_mix = hw_env(lib, s_mix, m_mix, ram=None, disk=500)
    check("Discrete B70 takes priority over Panther Lake iGPU when both exist",
          hw_mix["card_count"] == 1 and not hw_mix["cards"][0].get("integrated")
          and hw_mix["cards"][0]["model"] == "Arc Pro B70",
          str(hw_mix["cards"]))

    # build_wizard_catalog() zero-duplication snapshot
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        os.environ["BLINE_FAKE_DISK_GB"] = "500"
        os.environ["BLINE_SETTINGS_FILE"] = os.path.join(work, "wiz-settings.json")
        snap_ptl = cli.build_wizard_catalog(
            models_dir=os.path.join(work, "empty-models"),
            sysfs=s_ptl,
            meminfo=m_ptl,
            bline_home=os.path.join(work, "empty-home"),
            include_non_fitting=False,
        )
        s4, m4 = M["4b70"]
        snap_4b70 = cli.build_wizard_catalog(
            models_dir=os.path.join(work, "empty-models"),
            sysfs=s4,
            meminfo=m4,
            bline_home=os.path.join(work, "empty-home"),
            include_non_fitting=True,
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    check("build_wizard_catalog() returns schema_version 1, credit, banner, and recommended_model_id",
          snap_ptl.get("schema_version") == 1
          and snap_ptl.get("credit") == lib.CREDIT
          and "Panther Lake" in snap_ptl.get("hardware_banner", "")
          and snap_ptl.get("recommended_model_id") == "hy41-flash",
          str({k: snap_ptl.get(k) for k in ("schema_version", "hardware_banner", "recommended_model_id")}))
    ptl_ids = {m["id"] for m in snap_ptl["models"]}
    check("Panther Lake 64 GB filters out discrete-only multi-GPU models (nemochonk, deepseek41, qwen38)",
          "hy41-flash" in ptl_ids and "cascade3" in ptl_ids and "bline-mini" in ptl_ids
          and "nemochonk" not in ptl_ids and "deepseek41-flash-1214-iq" not in ptl_ids,
          str(sorted(ptl_ids)))
    check("build_wizard_catalog(include_non_fitting=True) on 4x B70 returns all %d entries with plain-English UX fields" % len(entries),
          len(snap_4b70["models"]) == len(entries)
          and snap_4b70.get("recommended_model_id") == "hy41-flash"
          and all(bool(m.get("best_for")) and bool(m.get("summary")) and bool(m.get("recommended_install_cmd"))
                  for m in snap_4b70["models"]),
          str(len(snap_4b70["models"])))

    # Exercise recommend_model_for_box priority chains across 3x, 2x, 1x 32G, 1x 12G, and 1x 10G cards
    s3, m3 = fake_machine("3b70-wiz", 3, ram=256)
    rec_matrix = (
        ("3x B70", s3, m3, "hy41-flash"),
        ("2x B70", M["2b70"][0], M["2b70"][1], "qwen4-35b-a3b-int4"),
        ("1x B70", M["1b70"][0], M["1b70"][1], "qwen4-35b-a3b-int4"),
        ("1x B580 (12 GB)", M["1b580"][0], M["1b580"][1], "cascade3"),
        ("1x B570 (10 GB)", M["1b570"][0], M["1b570"][1], "dory2"),
    )
    for label, s_dir, m_file, want_rec in rec_matrix:
        hw_box = hw_env(lib, s_dir, m_file, ram=256, disk=500)
        pls = [cli.payload(e, {"installed": False, "active": False}, lib.evaluate_fit(e, hw_box, None), hw=hw_box)
               for e in entries.values()]
        got_rec = cli.recommend_model_for_box(pls, hw=hw_box)
        check("recommend_model_for_box on %s -> %s" % (label, want_rec), got_rec == want_rec, str(got_rec))

    # group_addons_by_slot() helper groups mutually exclusive slots cleanly for wizard radio UIs
    hy_groups = cli.group_addons_by_slot(entries["hy41-flash"])
    check("group_addons_by_slot(hy41-flash) groups engram/drafter/vision as exclusive radio slots",
          [(g["slot"], g["exclusive"], [a["id"] for a in g["addons"]]) for g in hy_groups]
          == [("engram", True, ["engram", "engram-nf4"]),
              ("drafter", True, ["drafter", "dfly"]),
              ("vision", True, ["vision", "vision-q8"])],
          str(hy_groups))

def main():
    missing = [rel for rel in REQUIRED if not os.path.exists(os.path.join(REPO, rel))]
    for rel in missing:
        check("required file %s" % rel, False, "absent - land the owning sub-task first")
    if missing:
        print("%d checks, %d failures" % (checks, len(failures)))
        return 1
    lib = load("scripts/bline_models_lib.py")
    entries = catalog_entries()
    try:
        section1(lib)
        section2(lib, entries)
        section2_drift(entries)
        section3(entries)
        section4(entries)
        section5()
        section6_unified(entries)
        section7_wizard_and_ptl(lib, entries)
    finally:
        cleanup()
    print("%d checks, %d failures" % (checks, len(failures)))
    for f in failures:
        print("FAIL %s" % f)
    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
