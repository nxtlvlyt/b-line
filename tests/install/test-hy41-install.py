#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Offline unit & CLI contract tests for the Hy4.1-Flash v1.5.7 unified HF catalog entry and docs.

Standard library only, no network, no GPU.
"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CLI = os.path.join(REPO, "scripts", "bline-models.py")
CATALOG_PATH = os.path.join(REPO, "scripts", "data", "models-catalog.json")
FAKE_MACHINE = os.path.join(HERE, "make-fake-machine.sh")
DOC_PATH = os.path.join(REPO, "docs", "hy41-flash.md")

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", name, ("- " + detail) if detail else "", file=sys.stderr)


def make_machine(work, tag, count, ram_gib=256, pci_rewrite=None, igpu_pci=None):
    d = os.path.join(work, "machine-" + tag)
    r = subprocess.run(["bash", FAKE_MACHINE, d, str(count), str(ram_gib)], capture_output=True, text=True)
    assert r.returncode == 0, "make-fake-machine failed: %s" % r.stderr
    sysdir = os.path.join(d, "sys")
    meminfo = os.path.join(d, "meminfo")
    pci_root = os.path.join(sysdir, "bus", "pci", "devices")
    if pci_rewrite:
        for addr in sorted(os.listdir(pci_root)):
            f = os.path.join(pci_root, addr, "device")
            if os.path.isfile(f) and open(f, encoding="ascii").read().strip() == "0xe223":
                open(f, "w", encoding="ascii").write("0x%s\n" % pci_rewrite)
    if igpu_pci:
        f = os.path.join(pci_root, "0000:00:02.0", "device")
        open(f, "w", encoding="ascii").write("0x%s\n" % igpu_pci)
    return sysdir, meminfo


def run_cli(args, machine, extra_env=None):
    sysdir, meminfo = machine
    env = os.environ.copy()
    for k in ("BLINE_FAKE_RAM_GB", "BLINE_FAKE_DISK_GB"):
        env.pop(k, None)
    env["BLINE_SYSFS"] = sysdir
    env["BLINE_MEMINFO"] = meminfo
    env["BLINE_FAKE_DISK_GB"] = "500"
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-I", CLI] + args, env=env, capture_output=True, text=True, cwd=REPO)


def main():
    work = tempfile.mkdtemp(prefix="bline-hy41-test-")
    try:
        # 1. Catalog invariants (hy41-flash v1.5.7 + 3 legacy install.sh entries preserved)
        cat = json.load(open(CATALOG_PATH, encoding="utf-8"))
        by_id = {m["id"]: m for m in cat["models"]}
        for legacy in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "deepseek41-flash-1214-iq"):
            check("legacy catalog entry %s preserved" % legacy, legacy in by_id)
        entry = by_id.get("hy41-flash", {})
        check("hy41-flash exists in catalog", isinstance(entry, dict) and bool(entry))
        check("hy41-flash is marked flagship + igpu_supported",
              entry.get("flagship") is True and entry.get("igpu_supported") is True)
        check("hy41-flash install_mode is unified_hf", entry.get("install_mode") == "unified_hf")
        check("hy41-flash repo is nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
              entry.get("repo") == "nxtlvltech/Tencent-Hy4.1-Flash-B-Line")
        check("hy41-flash arch is hy41", entry.get("arch") == "hy41")
        check("hy41-flash supports 1,2,3,4 cards", entry.get("cards_supported") == [1, 2, 3, 4])

        tier_subs = [t["subfolder"] for t in entry.get("tiers", [])]
        for req_sub in ("INT4-Main", "3xB70-96GB-IQ3S-Flagship", "2xB70-64GB-IQ2S-Mix", "2xB60-48GB-IQ2XXS-Mix"):
            check("hy41-flash tier includes " + req_sub, req_sub in tier_subs, str(tier_subs))
        check("all hy41-flash tiers and kv_note specify int4-swa8 KV precision",
              "int4-swa8" in entry.get("kv_note", "")
              and all(t.get("kv") == "int4-swa8" for t in entry.get("tiers", [])),
              str([t.get("kv") for t in entry.get("tiers", [])]))
        addon_map = {a["id"]: a["subfolder"] for a in entry.get("addons", [])}
        for aid, sub in (
            ("engram", "Engram-FP8"),
            ("engram-nf4", "Engram-NF4-G32"),
            ("drafter", "DBlaze-V3"),
            ("vision", "Vision-Hy41"),
            ("dfly", "DFly2.1"),
            ("vision-q8", "Vision-SigLIP2-Q8"),
        ):
            check(f"hy41-flash addon {aid} -> {sub}", addon_map.get(aid) == sub, str(addon_map))
        for eng_id, sub in (("engram", "Engram-FP8"), ("engram-nf4", "Engram-NF4-G32")):
            eng_addon = next((a for a in entry.get("addons") or [] if a["id"] == eng_id), {})
            check(f"hy41-flash {eng_id} uses --engram-tables and does NOT hijack shared DeepSeek engram_tables_dir",
                  eng_addon.get("subfolder") == sub
                  and eng_addon.get("server_flag") == "--engram-tables"
                  and eng_addon.get("needs_engram_tables") is False)
        check("hy41-flash catalog entry has zero dollar GPU prices",
              re.search(r"\$[0-9]", json.dumps(entry)) is None)

        # 2. Fake machines across the full v1.5.7 discrete + Panther Lake iGPU matrix
        machines = {
            "4b70": make_machine(work, "4b70", 4, ram_gib=256),
            "3b70": make_machine(work, "3b70", 3, ram_gib=256),
            "4b60": make_machine(work, "4b60", 4, ram_gib=256, pci_rewrite="e211"),
            "2b70": make_machine(work, "2b70", 2, ram_gib=256),
            "2b60": make_machine(work, "2b60", 2, ram_gib=256, pci_rewrite="e211"),
            "1b70": make_machine(work, "1b70", 1, ram_gib=128),
            "1b60": make_machine(work, "1b60", 1, ram_gib=64, pci_rewrite="e211"),
            "1b50": make_machine(work, "1b50", 1, ram_gib=64, pci_rewrite="e212"),
            "1b580_64g": make_machine(work, "1b580_64g", 1, ram_gib=64, pci_rewrite="e20b"),
            "1b580_24g": make_machine(work, "1b580_24g", 1, ram_gib=24, pci_rewrite="e20b"),
            "1b570": make_machine(work, "1b570", 1, ram_gib=64, pci_rewrite="e20c"),
            "ptl64": make_machine(work, "ptl64", 0, ram_gib=64, igpu_pci="b080"),
            "ptl32": make_machine(work, "ptl32", 0, ram_gib=32, igpu_pci="b080"),
            "0card": make_machine(work, "0card", 0, ram_gib=256),
        }

        settings_file = os.path.join(work, "settings.env")
        models_dir = os.path.join(work, "models")
        base_env = {"BLINE_SETTINGS_FILE": settings_file, "MODELS_DIR": models_dir}

        # 3. Auto-select matrix across all 10 viable v1.5.7 Intel Arc Pro / Arc / Panther Lake setups
        auto_cases = [
            ("4x B70", "4b70", "INT4-Main", 4),
            ("3x B70", "3b70", "3xB70-96GB-IQ3S-Flagship", 3),
            ("4x B60", "4b60", "3xB70-96GB-IQ3S-Flagship", 4),
            ("2x B70", "2b70", "2xB70-64GB-IQ2S-Mix", 2),
            ("2x B60", "2b60", "2xB60-48GB-IQ2XXS-Mix", 2),
            ("1x B70", "1b70", "2xB60-48GB-IQ2XXS-Mix", 1),
            ("1x B60 (64G RAM)", "1b60", "2xB60-48GB-IQ2XXS-Mix", 1),
            ("1x B50 (16G, 64G RAM)", "1b50", "2xB60-48GB-IQ2XXS-Mix", 1),
            ("1x B580 (12G, 64G RAM)", "1b580_64g", "2xB60-48GB-IQ2XXS-Mix", 1),
            ("64 GB Panther Lake", "ptl64", "2xB60-48GB-IQ2XXS-Mix", 1),
        ]
        for label, key, want_tier, want_tp in auto_cases:
            r = run_cli(["install", "hy41-flash", "--tier", "auto", "--with", "engram,drafter,vision",
                         "--dry-run", "--json"], machines[key], base_env)
            check(f"{label} dry-run json rc=0", r.returncode == 0, r.stderr)
            if r.returncode == 0:
                p = json.loads(r.stdout)
                check(f"{label} auto tier={want_tier} tp={want_tp}",
                      p["tier"] == want_tier and p["tp"] == want_tp,
                      f"got tier={p.get('tier')} tp={p.get('tp')}")
                check(f"{label} includes tier + v1.5.7 addons (Engram-FP8, DBlaze-V3, Vision-Hy41)",
                      p["includes"] == [f"{want_tier}/*", "Engram-FP8/*", "DBlaze-V3/*", "Vision-Hy41/*"],
                      str(p["includes"]))
                check(f"{label} launch_cmd has --tp {want_tp}, --kv int4-swa8, and all 3 addon flags",
                      f"--tp {want_tp}" in p["launch_cmd"]
                      and "--kv int4-swa8" in p["launch_cmd"]
                      and "--engram-tables" in p["launch_cmd"]
                      and "--drafter-model" in p["launch_cmd"]
                      and "--vision-model" in p["launch_cmd"],
                      p["launch_cmd"])

        # 3b. Hardware-aware recommended_addons & slot-conflict protection
        r_info_ptl = run_cli(["info", "hy41-flash", "--json"], machines["ptl64"], base_env)
        j_ptl = json.loads(r_info_ptl.stdout) if r_info_ptl.returncode == 0 else {}
        check("64 GB Panther Lake recommends engram-nf4 + drafter + vision",
              j_ptl.get("recommended_addons") == ["engram-nf4", "drafter", "vision"],
              str(j_ptl.get("recommended_addons")))
        r_info_4b70 = run_cli(["info", "hy41-flash", "--json"], machines["4b70"], base_env)
        j_4b70 = json.loads(r_info_4b70.stdout) if r_info_4b70.returncode == 0 else {}
        check("4x B70 (256 GB RAM) recommends engram (FP8) + drafter + vision",
              j_4b70.get("recommended_addons") == ["engram", "drafter", "vision"],
              str(j_4b70.get("recommended_addons")))
        r_all = run_cli(["install", "hy41-flash", "--with", "all", "--dry-run", "--json"], machines["4b70"], base_env)
        p_all = json.loads(r_all.stdout) if r_all.returncode == 0 else {}
        check("--with all selects default non-conflicting v1.5.7 addons",
              r_all.returncode == 0 and p_all.get("addons") == ["engram", "drafter", "vision"],
              str(p_all.get("addons")))
        r_conflict = run_cli(["install", "hy41-flash", "--with", "engram,engram-nf4", "--dry-run"], machines["4b70"], base_env)
        check("--with engram,engram-nf4 exits 2 (mutually exclusive engram slot)", r_conflict.returncode == 2)

        # 4. Explicit --tier INT4-Main override works on 1x B70, 2x B70, and 3x B70 (Hybrid offload)
        for label, key, want_tp in [("1x B70", "1b70", 1), ("2x B70", "2b70", 2), ("3x B70", "3b70", 3)]:
            r = run_cli(["install", "hy41-flash", "--tier", "INT4-Main", "--with", "engram",
                         "--dry-run", "--json"], machines[key], base_env)
            check(f"{label} explicit --tier INT4-Main rc=0", r.returncode == 0, r.stderr)
            if r.returncode == 0:
                p = json.loads(r.stdout)
                check(f"{label} explicit INT4-Main selects tp={want_tp}",
                      p["tier"] == "INT4-Main" and p["tp"] == want_tp,
                      f"got tier={p.get('tier')} tp={p.get('tp')}")

        # 5. Incompatible boxes must cleanly reject hy41-flash
        for label, key in [
            ("1x B570 (10 GB)", "1b570"),
            ("1x B580 with only 24 GiB RAM", "1b580_24g"),
            ("32 GB Panther Lake", "ptl32"),
            ("0-card box", "0card"),
        ]:
            r = run_cli(["install", "hy41-flash", "--tier", "auto", "--dry-run"], machines[key], base_env)
            check(f"{label} rejects hy41-flash cleanly", r.returncode != 0,
                  f"rc={r.returncode} out={r.stdout}")

        # 6. Stub `hf` executable verification for 3x B70 pure-VRAM IQ3S + v1.5.7 addons
        bin_dir = os.path.join(work, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        hf_log = os.path.join(work, "hf_calls.jsonl")
        hf_stub = os.path.join(bin_dir, "hf")
        with open(hf_stub, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env python3\nimport json, os, sys\n"
                    "open(os.environ['HF_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n")
        os.chmod(hf_stub, stat.S_IRWXU)
        stub_env = dict(base_env)
        stub_env["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        stub_env["HF_LOG"] = hf_log
        r_yes = run_cli(["install", "hy41-flash", "--tier", "auto", "--with", "engram,drafter,vision",
                         "--yes"], machines["3b70"], stub_env)
        logged = [json.loads(line) for line in open(hf_log, encoding="utf-8")] if os.path.exists(hf_log) else []
        want_argv = [
            "download", "nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
            "--include", "3xB70-96GB-IQ3S-Flagship/*",
            "--include", "Engram-FP8/*",
            "--include", "DBlaze-V3/*",
            "--include", "Vision-Hy41/*",
            "--local-dir", os.path.join(models_dir, "hy41-flash"),
        ]
        check("3x B70 install --yes executes exact v1.5.7 IQ3S hf download argv and prints --tp 3",
              r_yes.returncode == 0 and logged == [want_argv] and "--tp 3" in r_yes.stdout,
              f"rc={r_yes.returncode} logged={logged}")

        # 7. Docs verification
        check("docs/hy41-flash.md exists", os.path.isfile(DOC_PATH))
        doc = open(DOC_PATH, encoding="utf-8").read()
        for needle in (
            "Tencent Hy License, Version 1.0",
            "INT4-Main",
            "3xB70-96GB-IQ3S-Flagship",
            "2xB70-64GB-IQ2S-Mix",
            "2xB60-48GB-IQ2XXS-Mix",
            "Engram-FP8",
            "DFly2.1",
            "Vision-SigLIP2-Q8",
            "HY41ENG1",
            "XEN_HY41_ENGRAM_BACKEND=pread",
        ):
            check("docs/hy41-flash.md documents " + needle, needle in doc)
        check("docs/hy41-flash.md has zero dollar GPU prices", re.search(r"\$[0-9]", doc) is None)

        print("test-hy41-install: %d checks, %d failed" % (PASS + FAIL, FAIL))
        return 1 if FAIL else 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
