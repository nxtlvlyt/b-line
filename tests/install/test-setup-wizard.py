#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Offline unit, simulation, and security tests for scripts/bline-setup.py (First-Launch Setup Wizard).

Covers 8 realistic hardware/OS user profiles + static AST security checks:
  1. 1x Arc Pro B70 (32 GB) + 64 GB RAM (Ubuntu 26.04) -> Hy4.1 IQ2_XXS + Engram-NF4 (pread) + DBlaze-V3
  2. 2x Arc Pro B70 (64 GB) + 128 GB RAM -> Hy4.1 2xB70 pure-VRAM pack + PCIe RC check + Engram-FP8 (mmap)
  3. 2x Arc Pro B60 (48 GB) + 64 GB RAM -> Hy4.1 2xB60 pure-VRAM pack + Engram-NF4 (pread)
  4. 1x Arc B580 (12 GB) + 32 GB RAM -> small-card pack (Inkling-2-Mini B580-12GB + Hy4.1 12 GB Hybrid option)
  5. Intel Panther Lake Arc B390 iGPU (64 GB unified RAM) -> iGPU-safe ptl-h + 0 double-alloc recommendation
  6. Ubuntu 24.04 host -> auto-recommends prebuilt GHCR Docker (ghcr.io/nxtlvlyt/b-line:latest)
  7. Windows 11 WSL2 (/dev/dxg) -> auto-recommends WSL2 Docker flow (compose.wsl.yaml + 128K cap)
  8. Invalid input recovery, Ctrl-C (SIGINT) & EOF clean exit, --dry-run zero-side-effect proof,
     mocked execution mode (0600/0700 permissions), forward catalog-ux compatibility, and 0-shell=True AST audit.

Standard library only, zero network, zero GPU, zero writes outside a self-cleaning mkdtemp folder.
Run: PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-setup-wizard.py
"""
import ast
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
WIZARD = os.path.join(REPO, "scripts", "bline-setup.py")
CTL_SH = os.path.join(REPO, "scripts", "bline-ctl.sh")
INSTALL_SH = os.path.join(REPO, "scripts", "install.sh")
CATALOG_PATH = os.path.join(REPO, "scripts", "data", "models-catalog.json")

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        extra = ("\n      " + str(detail).strip().replace("\n", "\n      ")) if detail else ""
        print("FAIL  %s%s" % (name, extra))


def write_text(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)


def make_fake_host(
    work,
    tag,
    cards=(),
    ram_gib=64,
    disk_gib=500,
    os_id="ubuntu",
    os_ver="26.04",
    os_pretty=None,
    kernel="7.3.8-generic",
    wsl2=False,
    cpu_model="AMD EPYC 7543 32-Core Processor",
    cross_rc=False,
    engine_built=False,
    docker_present=True,
):
    """Build a hermetic sysfs / meminfo / os-release / wsl tree for one hardware profile."""
    root = os.path.join(work, "host-" + tag)
    shutil.rmtree(root, ignore_errors=True)
    sysfs = os.path.join(root, "sys")
    pci_devices = os.path.join(sysfs, "bus", "pci", "devices")
    os.makedirs(pci_devices, exist_ok=True)

    for idx, pci_hex in enumerate(cards):
        rc_bus = ("80" if (cross_rc and idx % 2 == 1) else "00")
        ep_bus = "%02x" % (3 + idx)
        bdf = "0000:%s:00.0" % ep_bus
        real_dir = os.path.join(sysfs, "devices", "pci0000:%s" % rc_bus, "0000:%s:01.%d" % (rc_bus, idx + 1), bdf)
        os.makedirs(real_dir, exist_ok=True)
        write_text(os.path.join(real_dir, "vendor"), "0x8086\n")
        write_text(os.path.join(real_dir, "class"), "0x030000\n")
        write_text(os.path.join(real_dir, "device"), "0x%s\n" % pci_hex.lower().removeprefix("0x"))
        drv_target = os.path.join(sysfs, "bus", "pci", "drivers", "xe")
        os.makedirs(drv_target, exist_ok=True)
        os.symlink(drv_target, os.path.join(real_dir, "driver"))
        os.symlink(real_dir, os.path.join(pci_devices, bdf))

    mem_kb = int(ram_gib) * 1048576 + 8192
    meminfo = os.path.join(root, "meminfo")
    write_text(
        meminfo,
        "MemTotal:       %d kB\nMemFree:        %d kB\nMemAvailable:   %d kB\n" % (mem_kb, mem_kb, mem_kb),
    )

    os_rel = os.path.join(root, "os-release")
    pretty = os_pretty or ("%s %s LTS" % (os_id.capitalize(), os_ver))
    write_text(
        os_rel,
        'ID=%s\nVERSION_ID="%s"\nPRETTY_NAME="%s"\n' % (os_id, os_ver, pretty),
    )

    cpuinfo = os.path.join(root, "cpuinfo")
    write_text(cpuinfo, "processor\t: 0\nmodel name\t: %s\n" % cpu_model)

    wsl_root = os.path.join(root, "wsl")
    os.makedirs(os.path.join(wsl_root, "proc"), exist_ok=True)
    os.makedirs(os.path.join(wsl_root, "dev"), exist_ok=True)
    os.makedirs(os.path.join(wsl_root, "sys", "module"), exist_ok=True)
    if wsl2:
        write_text(
            os.path.join(wsl_root, "proc", "version"),
            "Linux version 6.6.87.2-microsoft-standard-WSL2 (root@build) #1 SMP PREEMPT_DYNAMIC\n",
        )
        write_text(os.path.join(wsl_root, "dev", "dxg"), "")
    else:
        write_text(os.path.join(wsl_root, "proc", "version"), "Linux version %s\n" % kernel)
        os.makedirs(os.path.join(wsl_root, "sys", "module", "xe"), exist_ok=True)

    build_dir = os.path.join(root, "build")
    if engine_built:
        srv = os.path.join(build_dir, "bline-server")
        write_text(srv, "#!/bin/sh\nexit 0\n")
        os.chmod(srv, 0o755)

    docker_bin = "none"
    if docker_present:
        docker_stub = os.path.join(root, "bin", "docker")
        write_text(docker_stub, "#!/bin/sh\nexit 0\n")
        os.chmod(docker_stub, 0o755)
        docker_bin = docker_stub

    home_dir = os.path.join(root, "home")
    bline_home = os.path.join(home_dir, ".local", "share", "bline")
    models_dir = os.path.join(home_dir, "models")

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": home_dir,
        "LANG": "en_US.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "BLINE_SYSFS": sysfs,
        "BLINE_MEMINFO": meminfo,
        "BLINE_OS_RELEASE": os_rel,
        "BLINE_CPUINFO": cpuinfo,
        "BLINE_WSL_ROOT": wsl_root,
        "BLINE_KERNEL": "6.6.87.2-microsoft-standard-WSL2" if wsl2 else kernel,
        "BLINE_FAKE_DISK_GB": str(disk_gib),
        "BLINE_BUILD": build_dir,
        "BLINE_DOCKER_BIN": docker_bin,
        "BLINE_HF_BIN": "none",
        "BLINE_HOME": bline_home,
        "MODELS_DIR": models_dir,
    }
    return {"root": root, "env": env, "home": home_dir, "bline_home": bline_home, "models_dir": models_dir}


def run_wizard(args, host, stdin_text=None, extra_env=None, entrypoint=None):
    env = dict(host["env"])
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    cmd = entrypoint or [sys.executable, "-I", WIZARD]
    proc = subprocess.run(
        cmd + list(args),
        cwd=REPO,
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc


def run_wizard_json(host, answers=None, extra_args=()):
    args = ["--dry-run", "--json"] + list(extra_args)
    if answers is not None:
        args += ["--answers", json.dumps(answers)]
    proc = run_wizard(args, host)
    data = {}
    if proc.returncode == 0 and proc.stdout.strip():
        data = json.loads(proc.stdout)
    return proc, data


def test_static_security_and_hygiene():
    check("scripts/bline-setup.py exists and is executable", os.path.isfile(WIZARD) and os.access(WIZARD, os.X_OK))
    with open(WIZARD, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=WIZARD)

    # 1. Zero shell=True, zero os.system/popen, zero eval/bare exec
    shell_true_hits = []
    banned_calls = []
    non_stdlib_imports = []
    stdlib_names = set(getattr(sys, "stdlib_module_names", ())) | {
        "argparse", "importlib", "inspect", "json", "os", "platform",
        "re", "shlex", "shutil", "subprocess", "sys", "tempfile",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib_names:
                    non_stdlib_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top not in stdlib_names:
                non_stdlib_imports.append(node.module)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "shell" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    shell_true_hits.append(ast.dump(node))
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec", "compile"):
                banned_calls.append("%s@L%d" % (node.func.id, node.lineno))
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen"):
                banned_calls.append("%s@L%d" % (node.func.attr, node.lineno))

    check("AST check: zero non-stdlib imports", not non_stdlib_imports, non_stdlib_imports)
    check("AST check: zero shell=True anywhere in bline-setup.py", not shell_true_hits, shell_true_hits)
    check("AST check: zero eval/exec/os.system/os.popen calls", not banned_calls, banned_calls)
    check("bytecode suppression: sys.dont_write_bytecode = True set", "sys.dont_write_bytecode = True" in src)

    # 2. Zero banned substrings (pkill -f, private hosts/paths/IPs)
    low = src.lower()
    check("hygiene: zero pkill references", "pkill" not in low)
    for forbidden in ("octoserver", "192.168.", "nas.lan", "/mnt/kvssd", "/mnt/nas", "cookbook", "cuda", "tier3", "tier-3", "aorus", "victus", "blt3"):
        check("hygiene: zero private string %r in bline-setup.py" % forbidden, forbidden not in low)

    # 3. Secret scrubbing helper unit test via importlib
    import importlib.util
    spec = importlib.util.spec_from_file_location("bline_setup_mod", WIZARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sample = "https://user:pass123@example.com/x?token=abc999 hf_AbCdEfGhIjKl123456 bline-9988776655443322 sk-proj1234567890"
    scrubbed = mod.scrub_secrets(sample)
    check(
        "secret scrubber redacts URL credentials, query tokens, hf_*, bline-*, and sk-* tokens",
        all(leak not in scrubbed for leak in ("pass123", "abc999", "AbCdEfGhIjKl123456", "9988776655443322", "proj1234567890")),
        scrubbed,
    )


def test_entrypoints_and_styling(work):
    host = make_fake_host(work, "entrypoints", cards=("e223",), ram_gib=64)

    # bline-ctl.sh setup works BEFORE any layout exists
    p_ctl = run_wizard(["setup", "--dry-run", "--json"], host, entrypoint=["bash", CTL_SH])
    check("bline-ctl.sh setup --dry-run --json exits 0 without a layout", p_ctl.returncode == 0, p_ctl.stderr)
    j_ctl = json.loads(p_ctl.stdout) if p_ctl.returncode == 0 else {}
    check("bline-ctl.sh setup returns valid dry-run JSON plan", j_ctl.get("dry_run") is True and "plan" in j_ctl)

    # install.sh --wizard (both flag orders + --model shorthand forwarding)
    p_inst1 = run_wizard(["--wizard", "--dry-run", "--json"], host, entrypoint=["bash", INSTALL_SH])
    p_inst2 = run_wizard(["--dry-run", "--wizard", "--json"], host, entrypoint=["bash", INSTALL_SH])
    p_inst_m = run_wizard(["--wizard", "--model", "qwen38", "--dry-run", "--json"], host, entrypoint=["bash", INSTALL_SH])
    check("install.sh --wizard --dry-run --json exits 0", p_inst1.returncode == 0, p_inst1.stderr)
    check("install.sh --dry-run --wizard --json exits 0", p_inst2.returncode == 0, p_inst2.stderr)
    check("install.sh --wizard --model qwen38 maps shorthand to qwen38-flash-next-w4a16",
          p_inst_m.returncode == 0
          and json.loads(p_inst_m.stdout).get("plan", {}).get("model_id") == "qwen38-flash-next-w4a16",
          p_inst_m.stderr)

    p_help = subprocess.run(["bash", INSTALL_SH, "--help"], cwd=REPO, capture_output=True, text=True, timeout=15)
    check("install.sh --help lists --wizard", p_help.returncode == 0 and "--wizard" in p_help.stdout)

    # ANSI vs NO_COLOR / piped plain-text check
    p_plain = run_wizard(["--dry-run"], host)
    check("piped --dry-run emits plain text with zero ANSI escape sequences", p_plain.returncode == 0 and "\033[" not in p_plain.stdout)

    p_color = run_wizard(["--dry-run"], host, extra_env={"BLINE_FORCE_COLOR": "1", "NO_COLOR": None, "TERM": "xterm-256color"})
    check("TTY color mode emits ANSI styling when NO_COLOR is unset", p_color.returncode == 0 and "\033[" in p_color.stdout)

    p_nocolor = run_wizard(["--dry-run"], host, extra_env={"BLINE_FORCE_COLOR": "1", "NO_COLOR": "1", "TERM": "xterm-256color"})
    check("NO_COLOR=1 suppresses ANSI styling even when forced", p_nocolor.returncode == 0 and "\033[" not in p_nocolor.stdout)


def test_profile_1_1xb70_64gb_ubuntu2604(work):
    """Profile 1: 1x Arc Pro B70 (32 GB) + 64 GB RAM (Ubuntu 26.04) -> Hy4.1 IQ2_XXS + Engram-NF4 (pread) + DBlaze-V3."""
    host = make_fake_host(work, "p1-1xb70-64g", cards=("e223",), ram_gib=64, os_id="ubuntu", os_ver="26.04")
    proc, data = run_wizard_json(host)
    check("P1 (1x B70 + 64 GB): exits 0", proc.returncode == 0, proc.stderr)
    plan = data.get("plan", {})
    hw = data.get("hardware", {})
    check("P1: detects 1x Arc Pro B70 (32 GB) and 64 GiB RAM",
          hw.get("card_count") == 1 and hw.get("total_vram_gib") == 32 and hw.get("ram_total_gib") == 64, hw)
    check("P1: recommends Ubuntu 26.04 native runtime", plan.get("runtime") == "native", plan)
    check("P1: recommends hy41-flash with IQ2_XXS pack (2xB60-48GB-IQ2XXS-Mix, TP=1)",
          plan.get("model_id") == "hy41-flash"
          and "IQ2XXS" in str(plan.get("tier_subfolder", ""))
          and plan.get("tp") == 1, plan)
    check("P1: auto-picks Engram-NF4-G32 (33.2 GiB) + pread on 64 GB RAM",
          plan.get("engram", {}).get("subfolder") == "Engram-NF4-G32"
          and plan.get("engram", {}).get("backend") == "pread"
          and "XEN_HY41_ENGRAM_BACKEND=pread" in plan.get("launch_cmd", ""), plan)
    check("P1: auto-picks lossless DBlaze-V3 speculative drafter",
          plan.get("drafter", {}).get("enabled") is True
          and plan.get("drafter", {}).get("name") == "DBlaze-V3", plan)
    p1_steps = " ; ".join(s.get("display", "") for s in plan.get("steps", []))
    check("P1: delegates download cleanly to scripts/bline-ctl.sh models install (zero raw hf download drift)",
          "scripts/bline-ctl.sh models install hy41-flash --tier 2xB60-48GB-IQ2XXS-Mix" in p1_steps
          and "engram-nf4" in p1_steps and "drafter" in p1_steps, p1_steps)

    # Full interactive walkthrough pressing Enter at every prompt -> verifies plain-English explanations
    p_int = run_wizard(["--interactive", "--dry-run"], host, stdin_text="\n" * 12)
    out = p_int.stdout
    check("P1 interactive: exits 0 on all-Enter defaults", p_int.returncode == 0, p_int.stderr)
    check("P1 interactive: explains speculative drafter lossless 1.5-2.5x speed boost",
          "100% lossless" in out and "speed boost" in out, out)
    check("P1 interactive: explains Engram 0 GPU VRAM lookup table",
          "0 GPU VRAM" in out or "0.00 GiB GPU VRAM" in out, out)
    check("P1 interactive: explains Vision GPU vs CPU (0 VRAM) vs Off",
          "GPU Vision" in out and "CPU Vision" in out and "0.00 GiB GPU VRAM" in out and "Off" in out, out)
    check("P1 interactive: explains INT4 vs INT8 KV cache & Web UI + coding tools",
          "INT4 KV Cache" in out and "INT8 KV Cache" in out and "127.0.0.1:8000/ui" in out and "Claude Code" in out, out)


def test_profile_2_2xb70_128gb(work):
    """Profile 2: 2x Arc Pro B70 (64 GB) + 128 GB RAM -> 2x B70 pure-VRAM pack + PCIe topology check."""
    host = make_fake_host(work, "p2-2xb70-128g", cards=("e223", "e223"), ram_gib=128, cross_rc=False)
    proc, data = run_wizard_json(host)
    check("P2 (2x B70 + 128 GB): exits 0", proc.returncode == 0, proc.stderr)
    plan = data.get("plan", {})
    hw = data.get("hardware", {})
    check("P2: detects 2x Arc Pro B70 (64 GiB total VRAM) on same PCIe root complex",
          hw.get("card_count") == 2 and hw.get("total_vram_gib") == 64
          and hw.get("pcie_topology", {}).get("status") == "same_rc", hw)
    check("P2: recommends 2xB70-64GB-IQ2S-Mix pure-VRAM pack (TP=2)",
          plan.get("model_id") == "hy41-flash"
          and plan.get("tier_subfolder") == "2xB70-64GB-IQ2S-Mix"
          and plan.get("tp") == 2
          and "ZE_AFFINITY_MASK=0,1" in plan.get("launch_cmd", ""), plan)
    check("P2: 128 GB RAM auto-selects full Engram-FP8 + mmap",
          plan.get("engram", {}).get("subfolder") == "Engram-FP8"
          and plan.get("engram", {}).get("backend") == "mmap", plan)

    # Cross-RC multi-socket check -> auto-adds XEN_P2P_MODE=host
    host_xrc = make_fake_host(work, "p2-2xb70-xrc", cards=("e223", "e223"), ram_gib=128, cross_rc=True)
    _px, dx = run_wizard_json(host_xrc)
    check("P2 cross-RC: check-pcie-topo.py detects cross_rc and sets XEN_P2P_MODE=host",
          dx.get("hardware", {}).get("pcie_topology", {}).get("status") == "cross_rc"
          and "XEN_P2P_MODE=host" in dx.get("plan", {}).get("launch_cmd", ""), dx)


def test_profile_3_2xb60_64gb(work):
    """Profile 3: 2x Arc Pro B60 (48 GB) + 64 GB RAM -> 2x B60 pure-VRAM pack + Engram-NF4 (pread)."""
    host = make_fake_host(work, "p3-2xb60-64g", cards=("e211", "e211"), ram_gib=64)
    proc, data = run_wizard_json(host)
    check("P3 (2x B60 + 64 GB): exits 0", proc.returncode == 0, proc.stderr)
    plan = data.get("plan", {})
    hw = data.get("hardware", {})
    check("P3: detects 2x Arc Pro B60 (48 GiB total VRAM)",
          hw.get("card_count") == 2 and hw.get("total_vram_gib") == 48, hw)
    check("P3: recommends 2xB60-48GB-IQ2XXS-Mix pure-VRAM pack (TP=2)",
          plan.get("model_id") == "hy41-flash"
          and plan.get("tier_subfolder") == "2xB60-48GB-IQ2XXS-Mix"
          and plan.get("tp") == 2, plan)
    check("P3: 64 GB RAM auto-selects Engram-NF4-G32 + pread",
          plan.get("engram", {}).get("subfolder") == "Engram-NF4-G32"
          and plan.get("engram", {}).get("backend") == "pread", plan)


def test_profile_4_1xb580_32gb(work):
    """Profile 4: 1x Arc B580 (12 GB) + 32 GB RAM -> small-card pack (Inkling-2-Mini B580-12GB & Hy4.1 12 GB option)."""
    host = make_fake_host(work, "p4-1xb580-32g", cards=("e20b",), ram_gib=32)
    proc, data = run_wizard_json(host)
    check("P4 (1x B580 + 32 GB): exits 0", proc.returncode == 0, proc.stderr)
    plan = data.get("plan", {})
    hw = data.get("hardware", {})
    check("P4: detects 1x Arc B580 (12 GB) and 32 GiB RAM",
          hw.get("card_count") == 1 and hw.get("total_vram_gib") == 12 and hw.get("ram_total_gib") == 32, hw)
    check("P4: recommends bline-mini (Inkling-2-Mini) B580-12GB-IQ2_S-Mix pure-VRAM small-card pack",
          plan.get("model_id") == "bline-mini"
          and plan.get("tier_subfolder") == "B580-12GB-IQ2_S-Mix"
          and plan.get("tp") == 1
          and plan.get("drafter", {}).get("enabled") is True, plan)

    # On 12 GB + 32 GiB RAM (44 GiB combined < 54 GiB Hy4.1 floor), hy41-flash is honestly refused, while cascade3 fits
    p_hy_low, _ = run_wizard_json(host, answers={"model": "hy41-flash"})
    check("P4: 1x B580 + 32 GB RAM honestly refuses hy41-flash (44 GiB < 54 GiB combined VRAM+RAM floor)",
          p_hy_low.returncode == 1)
    p_casc12, d_casc12 = run_wizard_json(host, answers={"model": "cascade3"})
    check("P4: 1x B580 + 32 GB RAM supports cascade3 B580-12GB-IQ2_S",
          p_casc12.returncode == 0 and d_casc12.get("plan", {}).get("tier_subfolder") == "B580-12GB-IQ2_S")

    # On 1x B580 (12 GB) + 64 GB RAM (76 GiB >= 54 GiB combined), hy41-flash 12 GB Auto-Fit Hybrid succeeds cleanly
    host_b580_64 = make_fake_host(work, "p4-1xb580-64g", cards=("e20b",), ram_gib=64)
    p_hy, d_hy = run_wizard_json(host_b580_64, answers={"model": "hy41-flash"})
    plan_hy = d_hy.get("plan", {})
    check("P4: 1x B580 + 64 GB RAM configures hy41-flash 32K Auto-Fit Hybrid + Engram-NF4 pread",
          p_hy.returncode == 0
          and plan_hy.get("model_id") == "hy41-flash"
          and plan_hy.get("tier_subfolder") == "2xB60-48GB-IQ2XXS-Mix"
          and plan_hy.get("context") == 32768
          and plan_hy.get("engram", {}).get("subfolder") == "Engram-NF4-G32"
          and plan_hy.get("engram", {}).get("backend") == "pread", plan_hy)


def test_profile_5_panther_lake_b390_igpu(work):
    """Profile 5: Intel Panther Lake Arc B390 iGPU (64 GB unified RAM) -> iGPU-safe recommendation."""
    host = make_fake_host(
        work,
        "p5-ptl-b390-64g",
        cards=("b080",),
        ram_gib=64,
        cpu_model="Intel(R) Core(TM) Ultra X7 358H",
    )
    proc, data = run_wizard_json(host)
    check("P5 (Panther Lake Arc B390 iGPU, 64 GB): exits 0", proc.returncode == 0, proc.stderr)
    hw = data.get("hardware", {})
    plan = data.get("plan", {})
    check("P5: detects integrated Arc B390 iGPU via bline_models_lib with shared unified RAM",
          hw.get("is_igpu") is True and "Arc B390 iGPU" in hw.get("gpus", ""), hw)
    steps_disp = " ; ".join(s.get("display", "") for s in plan.get("steps", []))
    launch_cmd = plan.get("launch_cmd", "")
    check("P5: aligns with recommend_model_for_box (hy41-flash 2xB60-48GB-IQ2XXS-Mix + Engram-NF4-G32 pread + ptl-h + --slots 1)",
          plan.get("model_id") == "hy41-flash"
          and plan.get("catalog_recommended_model_id") == "hy41-flash"
          and plan.get("tier_subfolder") == "2xB60-48GB-IQ2XXS-Mix"
          and plan.get("engram", {}).get("subfolder") == "Engram-NF4-G32"
          and plan.get("engram", {}).get("backend") == "pread"
          and "XEN_SYCL_DEVICE=ptl-h" in steps_disp
          and "--slots 1" in launch_cmd
          and "XEN_IGPU_MARGIN_GIB=4" in launch_cmd,
          {"steps": steps_disp, "launch": launch_cmd, "plan": plan})

    # Also verify Qwen4 on B390 iGPU enforces XEN_PLE_RESIDENT=0 (no 21 GB table pinned in shared RAM)
    p_q4, d_q4 = run_wizard_json(host, answers={"model": "qwen4-35b-a3b-int4"})
    plan_q4 = d_q4.get("plan", {})
    check("P5: qwen4-35b-a3b-int4 on B390 iGPU enforces XEN_PLE_RESIDENT=0, --kv int8-v4 default, and --slots 1",
          p_q4.returncode == 0
          and plan_q4.get("kv") == "int8-v4"
          and "XEN_PLE_RESIDENT=0" in plan_q4.get("launch_cmd", "")
          and "--slots 1" in plan_q4.get("launch_cmd", ""), plan_q4)

    # P1-2: Explicit kv="int8" on B390 iGPU Qwen4 is respected (never forced back to int8-v4)
    p_q4_i8, d_q4_i8 = run_wizard_json(host, answers={"model": "qwen4-35b-a3b-int4", "kv": "int8"})
    plan_q4_i8 = d_q4_i8.get("plan", {})
    check("P5 (P1-2): explicit kv=int8 on B390 iGPU Qwen4 is honored (--kv int8)",
          p_q4_i8.returncode == 0
          and plan_q4_i8.get("kv") == "int8"
          and "--kv int8 " in plan_q4_i8.get("launch_cmd", ""), plan_q4_i8)


def test_profile_6_ubuntu_2404_docker(work):
    """Profile 6: Ubuntu 24.04 host -> auto-recommends prebuilt GHCR Docker image."""
    host = make_fake_host(
        work,
        "p6-ubuntu2404",
        cards=("e223",),
        ram_gib=64,
        os_id="ubuntu",
        os_ver="24.04",
        os_pretty="Ubuntu 24.04.2 LTS",
    )
    proc, data = run_wizard_json(host)
    check("P6 (Ubuntu 24.04): exits 0", proc.returncode == 0, proc.stderr)
    hw = data.get("hardware", {})
    plan = data.get("plan", {})
    steps_disp = " ; ".join(s.get("display", "") for s in plan.get("steps", []))
    check("P6: auto-recommends prebuilt Docker runtime on Ubuntu 24.04",
          hw.get("recommended_runtime") == "docker" and plan.get("runtime") == "docker", data)
    check("P6: plan runs scripts/docker.sh pull and scripts/docker.sh --profile ui up -d with gitignored server.env.wizard",
          "scripts/docker.sh pull" in steps_disp
          and "XEN_SETTINGS=/work/server.env.wizard" in plan.get("launch_cmd", "")
          and "scripts/docker.sh --profile ui up -d" in plan.get("launch_cmd", "")
          and plan.get("web_ui_url") == "http://127.0.0.1:8001/ui", plan)
    # Docker mode does not offer explicit CPU-only vision (no silent downgrade)
    p_dk_cpu = run_wizard(["--dry-run", "--answers", '{"runtime":"docker","vision":"cpu"}'], host)
    check("P6: Docker mode rejects explicit vision=cpu instead of silently downgrading to GPU XEN_VISION=1",
          p_dk_cpu.returncode == 2 and "invalid answer" in p_dk_cpu.stderr)

    # P1-2: Non-unified qwen4-35b-a3b-int4 in Ubuntu 24.04 Docker uses download-model.sh (never install.sh),
    # sets XEN_KV=int8-v4, and sets XEN_DRAFTER_MODEL in docker_settings_lines
    p_q4_dk, d_q4_dk = run_wizard_json(host, answers={"model": "qwen4-35b-a3b-int4", "runtime": "docker"})
    q4_dk_plan = d_q4_dk.get("plan", {})
    q4_dk_steps = " ; ".join(s.get("display", "") for s in q4_dk_plan.get("steps", []))
    q4_dk_env = "\n".join(q4_dk_plan.get("docker_settings_lines", []))
    check("P6 (P1-2): qwen4-35b-a3b-int4 in Ubuntu 24.04 Docker uses download-model.sh (never install.sh), XEN_KV=int8-v4, and XEN_DRAFTER_MODEL",
          p_q4_dk.returncode == 0
          and q4_dk_plan.get("kv") == "int8-v4"
          and "scripts/download-model.sh" in q4_dk_steps
          and "qwen4-35b-a3b-dflash2" in q4_dk_steps
          and "scripts/install.sh" not in q4_dk_steps
          and "XEN_KV=int8-v4" in q4_dk_env
          and "XEN_DRAFTER_MODEL=" in q4_dk_env
          and "qwen4-35b-a3b-dflash2" in q4_dk_env,
          {"steps": q4_dk_steps, "docker_env": q4_dk_env})

    # P1-3: 12 GB B580 in Docker mode emits XEN_SELFSPEC_LORA for bline-mini and XEN_VISION_BRIDGE for cascade3
    host_b580_dk = make_fake_host(
        work, "p6-b580-dk", cards=("e20b",), ram_gib=32, os_id="ubuntu", os_ver="24.04"
    )
    p_bm_dk, d_bm_dk = run_wizard_json(host_b580_dk)
    bm_dk_env = "\n".join(d_bm_dk.get("plan", {}).get("docker_settings_lines", []))
    check("P6 (P1-3): 12 GB B580 Docker bline-mini emits XEN_SELFSPEC_LORA in server.env.wizard",
          p_bm_dk.returncode == 0
          and d_bm_dk.get("plan", {}).get("model_id") == "bline-mini"
          and "XEN_SELFSPEC_LORA=" in bm_dk_env
          and "SelfSpec-1Loop-LoRA" in bm_dk_env,
          bm_dk_env)

    p_c3_dk, d_c3_dk = run_wizard_json(host, answers={"model": "cascade3", "runtime": "docker", "vision": "gpu"})
    c3_dk_env = "\n".join(d_c3_dk.get("plan", {}).get("docker_settings_lines", []))
    check("P6 (P1-3): cascade3 Docker vision=gpu emits XEN_VISION_BRIDGE and XEN_DRAFTER_MODEL in server.env.wizard",
          p_c3_dk.returncode == 0
          and "XEN_VISION_BRIDGE=" in c3_dk_env
          and "Vision-Graft" in c3_dk_env
          and "XEN_DRAFTER_MODEL=" in c3_dk_env,
          c3_dk_env)


def test_profile_7_windows11_wsl2(work):
    """Profile 7: Windows 11 WSL2 (/dev/dxg) -> auto-recommends WSL2 Docker flow + 128K cap."""
    # Realistic WSL2: /dev/dxg exists, Linux /sys/bus/pci/devices has 0 PCI GPUs
    host = make_fake_host(work, "p7-wsl2", cards=(), ram_gib=64, wsl2=True)
    proc, data = run_wizard_json(
        host,
        answers={"wsl_gpu": "b60", "context": 131072, "connect_tools": ["claude-code", "codex"]},
    )
    check("P7 (Windows 11 WSL2 /dev/dxg): exits 0", proc.returncode == 0, proc.stderr)
    hw = data.get("hardware", {})
    plan = data.get("plan", {})
    steps_disp = " ; ".join(s.get("display", "") for s in plan.get("steps", []))
    check("P7: detects WSL2 and auto-recommends WSL2 Docker runtime",
          hw.get("is_wsl2") is True and hw.get("recommended_runtime") == "docker" and plan.get("runtime") == "docker", data)
    check("P7: passes XEN_COMPOSE_WSL=1 to scripts/docker.sh pull and up",
          "XEN_COMPOSE_WSL=1 scripts/docker.sh pull" in steps_disp
          and "XEN_COMPOSE_WSL=1" in plan.get("launch_cmd", "")
          and plan.get("context") <= 131072, plan)
    cc_map = {c["tool"]: c["display"] for c in plan.get("connect_commands", [])}
    check("P7: wires Claude Code (/v1/messages) and Codex CLI without exposing raw API keys",
          "ANTHROPIC_BASE_URL=http://127.0.0.1:8001" in cc_map.get("claude-code", "")
          and "$(cat ./api-key)" in cc_map.get("claude-code", "")
          and "scripts/bline-ctl.sh connect codex --dry-run" in cc_map.get("codex", ""), cc_map)
    check("P7 (P1-1): WSL2 download step exports BLINE_WSL_GPU=b60 to child bline-ctl.sh models install",
          "BLINE_WSL_GPU=b60 scripts/bline-ctl.sh models install" in steps_disp, steps_disp)

    # P1-2: qwen4-35b-a3b-int4 on WSL2 uses download-model.sh (never install.sh), XEN_KV=int8-v4, and XEN_DRAFTER_MODEL
    p_wsl_q4, d_wsl_q4 = run_wizard_json(host, answers={"wsl_gpu": "b70", "model": "qwen4-35b-a3b-int4"})
    wsl_q4_plan = d_wsl_q4.get("plan", {})
    wsl_q4_steps = " ; ".join(s.get("display", "") for s in wsl_q4_plan.get("steps", []))
    wsl_q4_env = "\n".join(wsl_q4_plan.get("docker_settings_lines", []))
    check("P7 (P1-2): WSL2 qwen4-35b-a3b-int4 uses download-model.sh (never install.sh), XEN_KV=int8-v4, and XEN_DRAFTER_MODEL",
          p_wsl_q4.returncode == 0
          and wsl_q4_plan.get("kv") == "int8-v4"
          and "scripts/download-model.sh" in wsl_q4_steps
          and "scripts/install.sh" not in wsl_q4_steps
          and "XEN_KV=int8-v4" in wsl_q4_env
          and "XEN_DRAFTER_MODEL=" in wsl_q4_env,
          {"steps": wsl_q4_steps, "docker_env": wsl_q4_env})

    # P1-1: Real non-dry-run WSL2 execute="run" test with mocked hf + mocked docker.sh in a scratch repo copy
    host_wsl_run = make_fake_host(work, "p7-wsl2-exec-run", cards=(), ram_gib=64, wsl2=True)
    scratch_repo = os.path.join(work, "scratch-repo-wsl")
    os.makedirs(os.path.join(scratch_repo, "scripts"), exist_ok=True)
    for item in os.listdir(os.path.join(REPO, "scripts")):
        src_item = os.path.join(REPO, "scripts", item)
        dst_item = os.path.join(scratch_repo, "scripts", item)
        if item == "docker.sh":
            write_text(
                dst_item,
                "#!/usr/bin/env bash\nprintf 'docker.sh %s\\n' \"$*\" >> \"$MOCK_DOCKER_LOG\"\nexit 0\n",
            )
            os.chmod(dst_item, 0o755)
        else:
            os.symlink(src_item, dst_item)
    fake_bin = os.path.join(host_wsl_run["root"], "mock-bin")
    os.makedirs(fake_bin, exist_ok=True)
    hf_log = os.path.join(host_wsl_run["root"], "hf.log")
    dk_log = os.path.join(host_wsl_run["root"], "docker.log")
    hf_stub = os.path.join(fake_bin, "hf")
    write_text(
        hf_stub,
        "#!/usr/bin/env bash\nprintf 'hf %s\\n' \"$*\" >> " + repr(hf_log) + "\nexit 0\n",
    )
    os.chmod(hf_stub, 0o755)
    p_wsl_exec = run_wizard(
        [
            "--repo", scratch_repo,
            "--answers", json.dumps({"wsl_gpu": "b60", "execute": "run"}),
        ],
        host_wsl_run,
        extra_env={
            "PATH": fake_bin + ":" + host_wsl_run["env"]["PATH"],
            "MOCK_DOCKER_LOG": dk_log,
        },
    )
    hf_logged = open(hf_log, encoding="utf-8").read() if os.path.isfile(hf_log) else ""
    dk_logged = open(dk_log, encoding="utf-8").read() if os.path.isfile(dk_log) else ""
    srv_env_f = os.path.join(scratch_repo, "server.env.wizard")
    check("P7 (P1-1): real WSL2 execute=run succeeds (child bline-models.py honors BLINE_WSL_GPU=b60, runs hf download, writes 0600 server.env.wizard)",
          p_wsl_exec.returncode == 0
          and "docker.sh pull" in dk_logged
          and "hf download nxtlvltech/Tencent-Hy4.1-Flash-B-Line" in hf_logged
          and os.path.isfile(srv_env_f)
          and stat.S_IMODE(os.stat(srv_env_f).st_mode) == 0o600,
          {"rc": p_wsl_exec.returncode, "stderr": p_wsl_exec.stderr, "hf": hf_logged, "dk": dk_logged})


def test_profile_8_resilience_dryrun_exec_and_catalog_compat(work):
    """Profile 8: Invalid input recovery, Ctrl-C / EOF clean exit, --dry-run 0 side effects, & catalog-ux compat."""
    host = make_fake_host(work, "p8-resilience", cards=("e223",), ram_gib=64)

    # 8a. Invalid interactive input recovery ("99", "banana", then valid defaults)
    bad_then_good = "99\nbanana\n1\n" + ("\n" * 12)
    p_rec = run_wizard(["--interactive", "--dry-run"], host, stdin_text=bad_then_good)
    check("P8a: recovers politely from out-of-range ('99') and text ('banana') input without crashing",
          p_rec.returncode == 0
          and "Please enter a number 1-6" in p_rec.stdout
          and "Traceback" not in p_rec.stderr,
          p_rec.stderr)

    # 8b. Bad --answers JSON or unknown option fails with exit code 2 and no traceback
    p_bad_json = run_wizard(["--dry-run", "--answers", "{not-json"], host)
    p_bad_goal = run_wizard(["--dry-run", "--answers", '{"goal":"teleport"}'], host)
    check("P8b: malformed --answers JSON exits 2 cleanly without traceback",
          p_bad_json.returncode == 2 and "Traceback" not in p_bad_json.stderr)
    check("P8b: invalid --answers choice exits 2 cleanly without traceback",
          p_bad_goal.returncode == 2 and "invalid answer" in p_bad_goal.stderr and "Traceback" not in p_bad_goal.stderr)

    # 8c. EOF mid-interview exits cleanly (code 130, zero traceback, zero files written)
    host_eof = make_fake_host(work, "p8-eof", cards=("e223",), ram_gib=64)
    p_eof = run_wizard(["--interactive"], host_eof, stdin_text="1\n")
    check("P8c: EOF mid-interview exits 130 with clean cancellation message and zero files created",
          p_eof.returncode == 130
          and "cancelled" in p_eof.stderr.lower()
          and "Traceback" not in p_eof.stderr
          and not os.path.exists(host_eof["bline_home"]),
          p_eof.stderr)

    # 8d. Real SIGINT (Ctrl-C) during interactive prompt exits 130 cleanly with zero files written
    host_sig = make_fake_host(work, "p8-sigint", cards=("e223",), ram_gib=64)
    proc = subprocess.Popen(
        [sys.executable, "-I", WIZARD, "--interactive"],
        cwd=REPO,
        env=host_sig["env"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait until first prompt reaches stdout
        deadline = time.time() + 10.0
        buf = ""
        while time.time() < deadline:
            chunk = proc.stdout.readline()
            if not chunk:
                break
            buf += chunk
            if "1. What do you want to use B-Line for first?" in buf:
                break
        proc.send_signal(signal.SIGINT)
        _out_rest, err_sig = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
    check("P8d: real SIGINT (Ctrl-C) exits 130 with clean message, zero traceback, and zero files created",
          proc.returncode == 130
          and "cancelled" in err_sig.lower()
          and "Traceback" not in err_sig
          and not os.path.exists(host_sig["bline_home"]),
          f"rc={proc.returncode} err={err_sig!r}")

    # 8e. --dry-run strict zero-side-effect proof
    host_dry = make_fake_host(work, "p8-dryrun", cards=("e223", "e223"), ram_gib=128)
    assert not os.path.exists(host_dry["home"]), "precondition: home must not exist yet"
    p_dry = run_wizard(["--dry-run"], host_dry)
    check("P8e: --dry-run creates zero directories and writes zero files under HOME / BLINE_HOME / MODELS_DIR",
          p_dry.returncode == 0
          and not os.path.exists(host_dry["home"])
          and not os.path.exists(host_dry["bline_home"])
          and not os.path.exists(host_dry["models_dir"]))

    # 8f. Non-dry-run "save" mode writes 0600 wizard-plan.json & 0700 wizard-launch.sh cleanly
    host_save = make_fake_host(work, "p8-save", cards=("e223",), ram_gib=64, engine_built=True)
    p_save = run_wizard(["--answers", '{"execute":"save"}'], host_save)
    plan_f = os.path.join(host_save["bline_home"], "wizard-plan.json")
    launch_f = os.path.join(host_save["bline_home"], "wizard-launch.sh")
    check("P8f: execute=save writes wizard-plan.json (0600) and wizard-launch.sh (0700) without running network tools",
          p_save.returncode == 0
          and os.path.isfile(plan_f)
          and os.path.isfile(launch_f)
          and stat.S_IMODE(os.stat(plan_f).st_mode) == 0o600
          and stat.S_IMODE(os.stat(launch_f).st_mode) == 0o700,
          p_save.stderr)

    # 8g. Verify overlay/serve_subfolder & special server flags (Muse QAT-g256 -> W4-g32, Cascade3 --vision-bridge, B-Line Mini --selfspec-lora)
    p_muse, d_muse = run_wizard_json(host, answers={"model": "muse-glimmer", "tier": "QAT-g256"})
    muse_plan = d_muse.get("plan", {})
    check("P8g: muse-glimmer QAT-g256 delegates to plan_unified_hf (serve_subfolder=W4-g32)",
          p_muse.returncode == 0
          and muse_plan.get("tier_subfolder") == "QAT-g256"
          and muse_plan.get("serve_subfolder") == "W4-g32"
          and "--model " in muse_plan.get("launch_cmd", "")
          and "/W4-g32" in muse_plan.get("launch_cmd", ""),
          muse_plan)

    p_casc, d_casc = run_wizard_json(host, answers={"model": "cascade3", "vision": "gpu"})
    check("P8h: cascade3 vision addon uses catalog's exact --vision-bridge server_flag",
          p_casc.returncode == 0 and "--vision-bridge" in d_casc.get("plan", {}).get("launch_cmd", ""),
          d_casc.get("plan", {}))

    # 8i. P2-1: dory2 vision=gpu pairs BOTH vision (--vision-model) AND vision-graft (--vision-bridge) + loop draft
    p_dory, d_dory = run_wizard_json(host, answers={"model": "dory2", "vision": "gpu"})
    dory_plan = d_dory.get("plan", {})
    check("P8i (P2-1): dory2 vision=gpu pairs DeepSeek-Vision-Q8 (--vision-model) + Vision-Graft (--vision-bridge) + --dory-loop-draft 1",
          p_dory.returncode == 0
          and "vision" in dory_plan.get("addons", [])
          and "vision-graft" in dory_plan.get("addons", [])
          and "--vision-model" in dory_plan.get("launch_cmd", "")
          and "--vision-bridge" in dory_plan.get("launch_cmd", "")
          and "--dory-loop-draft 1" in dory_plan.get("launch_cmd", ""),
          dory_plan)

    p_dory_dk, d_dory_dk = run_wizard_json(host, answers={"model": "dory2", "runtime": "docker", "vision": "gpu"})
    dory_dk_env = "\n".join(d_dory_dk.get("plan", {}).get("docker_settings_lines", []))
    check("P8i (P1-3 + P2-1): dory2 Docker vision=gpu emits XEN_VISION_MODEL, XEN_VISION_BRIDGE, and XEN_DORY_LOOP_DRAFT=1",
          p_dory_dk.returncode == 0
          and "XEN_VISION_MODEL=" in dory_dk_env
          and "XEN_VISION_BRIDGE=" in dory_dk_env
          and "XEN_DORY_LOOP_DRAFT=1" in dory_dk_env,
          dory_dk_env)

    # 8j. P1-2 & P1-1 unit checks: per-arch resolve_arch_kv & BLINE_WSL_GPU strict allow-list
    import importlib.util
    spec_w = importlib.util.spec_from_file_location("bline_setup_kv_test", WIZARD)
    mod_w = importlib.util.module_from_spec(spec_w)
    spec_w.loader.exec_module(mod_w)
    check("P8j (P1-2): resolve_arch_kv maps every C++ arch strictly to valid --kv tokens",
          mod_w.resolve_arch_kv("qwen38", None, "int4") == "int8-v4"
          and mod_w.resolve_arch_kv("qwen38", None, "int8") == "int8"
          and mod_w.resolve_arch_kv("qwen35", None, "int4") == "int8-v4"
          and mod_w.resolve_arch_kv("llama", None, "int4") == "int8"
          and mod_w.resolve_arch_kv("flint", None, "int8") == "int8"
          and mod_w.resolve_arch_kv("ds41", None, "int4") == "nvfp4"
          and mod_w.resolve_arch_kv("deepseek41", None, "bf16") == "bf16"
          and mod_w.resolve_arch_kv("hy41", "int4-swa8", "int4") == "int4-swa8"
          and mod_w.resolve_arch_kv("hy41", "int4-swa8", "int8") == "int8"
          and mod_w.resolve_arch_kv("muse", "int4", "int4") == "int4"
          and mod_w.resolve_arch_kv("nemotron_h", "int4", "int8") == "int8")

    p_nanb, d_nanb = run_wizard_json(host, answers={"model": "nanbeige43-33b-int4", "runtime": "docker"})
    p_flint, d_flint = run_wizard_json(host, answers={"model": "flint-int4", "runtime": "docker"})
    check("P8j (P1-2): llama (nanbeige43-33b-int4) and flint (flint-int4) default to valid --kv int8 (never invalid int4)",
          p_nanb.returncode == 0 and d_nanb.get("plan", {}).get("kv") == "int8"
          and p_flint.returncode == 0 and d_flint.get("plan", {}).get("kv") == "int8"
          and "scripts/download-model.sh" in " ".join(s.get("display", "") for s in d_nanb.get("plan", {}).get("steps", [])))

    spec_l = importlib.util.spec_from_file_location("bline_models_lib_wsl_test", os.path.join(REPO, "scripts", "bline_models_lib.py"))
    mod_l = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(mod_l)
    empty_sys = os.path.join(work, "nonexistent-wsl-sysfs")
    old_wsl_env = os.environ.get("BLINE_WSL_GPU")
    try:
        os.environ["BLINE_WSL_GPU"] = "rtx4090; rm -rf /"
        bad_cards = mod_l._scan_cards(empty_sys, 64)
        os.environ["BLINE_WSL_GPU"] = "b580"
        good_cards = mod_l._scan_cards(empty_sys, 64)
    finally:
        if old_wsl_env is None:
            os.environ.pop("BLINE_WSL_GPU", None)
        else:
            os.environ["BLINE_WSL_GPU"] = old_wsl_env
    check("P8k (P1-1): bline_models_lib._scan_cards rejects arbitrary BLINE_WSL_GPU values and accepts exact allow-list on missing sysfs",
          bad_cards == []
          and len(good_cards) == 1
          and good_cards[0]["pci"] == "e20b"
          and good_cards[0]["driver"] == "dxg",
          {"bad": bad_cards, "good": good_cards})

    # 8l. Client / Harness Settings Card across 32K, 64K, 128K, 1M contexts & vision=True vs vision=False
    host_b580_64 = make_fake_host(work, "p8-card-32k", cards=("e20b",), ram_gib=64)
    p_c32, d_c32 = run_wizard_json(host_b580_64, answers={"model": "hy41-flash", "vision": "off"})
    sc_32 = d_c32.get("plan", {}).get("client_settings_card", {})
    check("P8l (32K, vision=off): client_settings_card computes context_window=32768, max_output_tokens=8192, input_types=['text']",
          p_c32.returncode == 0
          and d_c32.get("plan", {}).get("vision", {}).get("enabled") is False
          and sc_32.get("base_url") == "http://127.0.0.1:8000/v1"
          and sc_32.get("model_id") == "hy41-flash"
          and sc_32.get("display_name") == "Hy4.1-Flash (B-Line Local)"
          and sc_32.get("context_window") == 32768
          and sc_32.get("max_output_tokens") == 8192
          and sc_32.get("input_types") == ["text"]
          and "[ ] Image (off" in sc_32.get("input_types_display", ""),
          sc_32)

    p_c64, d_c64 = run_wizard_json(host, answers={"model": "hy41-flash", "context": 65536, "vision": "cpu"})
    sc_64 = d_c64.get("plan", {}).get("client_settings_card", {})
    check("P8l (64K, vision=cpu): client_settings_card computes context_window=65536, max_output_tokens=16384, input_types=['text','image']",
          p_c64.returncode == 0
          and d_c64.get("plan", {}).get("vision", {}).get("enabled") is True
          and sc_64.get("context_window") == 65536
          and sc_64.get("max_output_tokens") == 16384
          and sc_64.get("input_types") == ["text", "image"]
          and sc_64.get("input_types_display") == "[x] Text  [x] Image",
          sc_64)

    p_c128, d_c128 = run_wizard_json(
        host, answers={"model": "qwen4-35b-a3b-int4", "runtime": "docker", "context": 131072, "vision": "gpu"}
    )
    sc_128 = d_c128.get("plan", {}).get("client_settings_card", {})
    check("P8l (128K Docker, vision=gpu): client_settings_card computes port 8001, model_id=qwen4-35b-a3b, context=131072, max_output=32768",
          p_c128.returncode == 0
          and sc_128.get("base_url") == "http://127.0.0.1:8001/v1"
          and sc_128.get("model_id") == "qwen4-35b-a3b"
          and sc_128.get("display_name") == "Qwen4-35B-A3B (B-Line Local)"
          and sc_128.get("context_window") == 131072
          and sc_128.get("max_output_tokens") == 32768
          and sc_128.get("input_types") == ["text", "image"]
          and "bline-local" in sc_128.get("api_key", ""),
          sc_128)

    p_c1m, d_c1m = run_wizard_json(host, answers={"model": "hy41-flash", "context": 1048576, "vision": "off"})
    sc_1m = d_c1m.get("plan", {}).get("client_settings_card", {})
    check("P8l (1M, vision=off): client_settings_card computes context_window=1048576, max_output_tokens=32768 (<= ctx//2), input_types=['text']",
          p_c1m.returncode == 0
          and sc_1m.get("context_window") == 1048576
          and sc_1m.get("max_output_tokens") == 32768
          and sc_1m.get("max_output_tokens") <= sc_1m.get("context_window") // 2
          and sc_1m.get("input_types") == ["text"],
          sc_1m)

    p_box_txt = run_wizard(["--dry-run", "--answers", '{"vision":"gpu"}'], host)
    check("P8l terminal box: prints Client / Harness Settings Card with all 7 fields & bline-ctl.sh connect reminder",
          p_box_txt.returncode == 0
          and "Client / Harness Settings Card" in p_box_txt.stdout
          and "DeepSeek Harness" in p_box_txt.stdout
          and "Max output tokens" in p_box_txt.stdout
          and "[x] Text  [x] Image" in p_box_txt.stdout
          and "scripts/bline-ctl.sh connect" in p_box_txt.stdout,
          p_box_txt.stdout[-800:])


def main():
    work = tempfile.mkdtemp(prefix="bline-setup-wizard-test-")
    try:
        test_static_security_and_hygiene()
        test_entrypoints_and_styling(work)
        test_profile_1_1xb70_64gb_ubuntu2604(work)
        test_profile_2_2xb70_128gb(work)
        test_profile_3_2xb60_64gb(work)
        test_profile_4_1xb580_32gb(work)
        test_profile_5_panther_lake_b390_igpu(work)
        test_profile_6_ubuntu_2404_docker(work)
        test_profile_7_windows11_wsl2(work)
        test_profile_8_resilience_dryrun_exec_and_catalog_compat(work)
        print("\ntest-setup-wizard: %d checks, %d failed" % (PASS + FAIL, FAIL))
        return 1 if FAIL else 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
