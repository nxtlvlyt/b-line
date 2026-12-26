#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Standalone schema and reference validator for scripts/data/models-catalog.json.

Standard library only, no network, no GPU, nothing written. Run it from anywhere:

    PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/check-catalog.py
    PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/check-catalog.py /path/to/repo   # optional root

Exits 0 when the catalog is whole, 1 otherwise. Every failure is one line,
`FAIL: <model id>: <what is wrong>`, so a corrupt catalog names the offending entry.
"""

import json
import os
import re
import sys

CREDIT = "B-Line, built on Niluthon's Xenithium"
CATALOG = os.path.join("scripts", "data", "models-catalog.json")
INSTALL_SH = os.path.join("scripts", "install.sh")
PRESET_DIR = os.path.join("models", "presets")
DATA_DIR = os.path.join("scripts", "data")
ID_RE = re.compile(r"^[a-z0-9-]+$")
TIER_ID_RE = re.compile(r"^[a-z0-9_-]+$")
SUBFOLDER_RE = re.compile(r"^[A-Za-z0-9._-]+$")

WANTED_IDS = [
    "qwen4-35b-a3b-int4",
    "qwen4-35b-a3b-int8",
    "qwen4-35b-a3b-bf16",
    "qwen38-flash-next-w4a16",
    "qwen38-27b-swift15",
    "qwen38-27b-autoround",
    "swift15-27b-int4-baked",
    "nanbeige43-33b-int4",
    "flint-int4",
    "deepseek41-flash-1214-iq",
    "bline-mini",
    "cascade3",
    "muse-glimmer",
    "nemochonk",
    "dory2",
    "hy41-flash",
]

REQUIRED = {
    "id": str, "name": str, "family": str, "variant": str, "tier": str, "arch": str,
    "flagship": bool, "igpu_supported": bool,
    "best_for": str, "summary": str, "recommended_hardware": str,
    "footprint_summary": str, "kv_note": str,
    "preset": str, "local_dir_name": str, "repo": str,
    "manifest": (str, type(None)),
    "download_gib": (int, type(None)), "download_gib_approx": bool,
    "disk_need_gib": (int, type(None)),
    "cards_supported": list, "cards_recommended": int, "multi_copy_supported": bool,
    "min_vram_per_card_gib": int, "min_vram_per_card_gib_by_tp": dict,
    "ram_gib_by_tp": dict, "measured": bool, "measured_speeds": dict,
    "license_note": str, "install_mode": str, "install_args": list, "install_cmd": str,
    "size_source": str, "ram_source": str, "vram_source": str, "verbatim_cites": list,
}
NONEMPTY = (
    "id", "name", "family", "variant", "tier", "arch",
    "best_for", "summary", "recommended_hardware", "footprint_summary", "kv_note",
    "preset", "local_dir_name", "repo", "license_note", "install_cmd",
    "size_source", "ram_source", "vram_source",
)
TIERS = ("bline", "upstream")
INSTALL_MODES = ("bline_install_sh", "upstream_download", "ds41_iq", "unified_hf")
ADDON_KINDS = ("drafter", "engram", "vision", "kv", "quant")

failures = []
checks = 0


def fail(entry_id, message):
    failures.append("FAIL: %s: %s" % (entry_id, message))


def ok(line):
    print("ok: " + line)


def repo_root(argv):
    if len(argv) > 1:
        return os.path.abspath(argv[1])
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_tp_map(entry, field, where):
    """A *_by_tp map must key exactly the supported card counts, as strings, with int values."""
    global checks
    mapping = entry[field]
    supported = {str(c) for c in entry["cards_supported"]}
    keys = set(mapping)
    if keys != supported:
        fail(entry["id"], "%s keys %s do not cover exactly cards_supported %s"
             % (field, sorted(keys), sorted(supported)))
        return
    for key, value in sorted(mapping.items()):
        checks += 1
        if not is_int(value):
            fail(entry["id"], "%s[%r] is %r, not an integer number of GiB" % (field, key, value))
    if where == "vram":
        rec = str(entry["cards_recommended"])
        if rec in mapping and mapping[rec] != entry["min_vram_per_card_gib"]:
            fail(entry["id"], "min_vram_per_card_gib %r is not the value at cards_recommended "
                              "%s (%r)" % (entry["min_vram_per_card_gib"], rec, mapping.get(rec)))


def check_unified_schema(entry):
    """Validate tiers[*] and addons[*] on unified_hf entries."""
    global checks
    eid = entry["id"]
    if is_int(entry["download_gib"]) and is_int(entry["disk_need_gib"]):
        checks += 1
        if entry["disk_need_gib"] < entry["download_gib"]:
            fail(eid, "disk_need_gib (%d) < download_gib (%d)"
                 % (entry["disk_need_gib"], entry["download_gib"]))
    tiers = entry.get("tiers")
    checks += 1
    if not isinstance(tiers, list) or not tiers:
        fail(eid, "unified_hf entry must define a non-empty 'tiers' list")
    else:
        seen_tids = set()
        entry_sup = set(entry["cards_supported"])
        for t in tiers:
            checks += 1
            if not isinstance(t, dict):
                fail(eid, "tier entry is not an object: %r" % (t,))
                continue
            tid = t.get("id")
            if not isinstance(tid, str) or not TIER_ID_RE.match(tid) or tid in seen_tids:
                fail(eid, "tier id %r is invalid or duplicated" % (tid,))
            seen_tids.add(tid)
            for sfield in ("subfolder", "label", "summary", "kv"):
                if not isinstance(t.get(sfield), str) or not t[sfield].strip():
                    fail(eid, "tier %r field %r is missing or empty" % (tid, sfield))
            if isinstance(t.get("subfolder"), str) and not SUBFOLDER_RE.match(t["subfolder"]):
                fail(eid, "tier %r subfolder %r has invalid characters" % (tid, t["subfolder"]))
            for extra in (t.get("also_includes") or []):
                if not isinstance(extra, str) or not SUBFOLDER_RE.match(extra):
                    fail(eid, "tier %r also_includes %r is invalid" % (tid, extra))
            if "serve_subfolder" in t and (not isinstance(t["serve_subfolder"], str)
                                           or not SUBFOLDER_RE.match(t["serve_subfolder"])):
                fail(eid, "tier %r serve_subfolder %r is invalid" % (tid, t.get("serve_subfolder")))
            if not is_int(t.get("min_vram_per_card_gib")) or t["min_vram_per_card_gib"] <= 0:
                fail(eid, "tier %r min_vram_per_card_gib must be a positive int" % (tid,))
            tsup = t.get("cards_supported")
            if not isinstance(tsup, list) or not tsup or not all(is_int(c) and c in entry_sup for c in tsup):
                fail(eid, "tier %r cards_supported %r must be a non-empty subset of %r"
                     % (tid, tsup, entry["cards_supported"]))
            if not is_num(t.get("download_gib")) or t["download_gib"] <= 0:
                fail(eid, "tier %r download_gib must be positive" % (tid,))
            if not is_num(t.get("disk_need_gib")) or t["disk_need_gib"] < t.get("download_gib", 0):
                fail(eid, "tier %r disk_need_gib (%r) must be >= download_gib (%r)"
                     % (tid, t.get("disk_need_gib"), t.get("download_gib")))
            if not is_int(t.get("context")) or t["context"] <= 0:
                fail(eid, "tier %r context must be a positive int" % (tid,))
            if not isinstance(t.get("extra_env"), dict):
                fail(eid, "tier %r extra_env must be a dict" % (tid,))

    addons = entry.get("addons")
    checks += 1
    if not isinstance(addons, list) or not addons:
        fail(eid, "unified_hf entry must define a non-empty 'addons' list")
    else:
        seen_aids = set()
        all_slots = set()
        for a in addons:
            checks += 1
            if not isinstance(a, dict):
                fail(eid, "addon entry is not an object: %r" % (a,))
                continue
            aid = a.get("id")
            if not isinstance(aid, str) or not ID_RE.match(aid) or aid in seen_aids:
                fail(eid, "addon id %r is invalid or duplicated" % (aid,))
            seen_aids.add(aid)
            for sfield in ("subfolder", "label", "summary", "kind", "slot"):
                if not isinstance(a.get(sfield), str) or not a[sfield].strip():
                    fail(eid, "addon %r field %r is missing or empty" % (aid, sfield))
            if isinstance(a.get("subfolder"), str) and not SUBFOLDER_RE.match(a["subfolder"]):
                fail(eid, "addon %r subfolder %r has invalid characters" % (aid, a["subfolder"]))
            if a.get("kind") not in ADDON_KINDS:
                fail(eid, "addon %r kind %r not in %r" % (aid, a.get("kind"), ADDON_KINDS))
            for bfield in ("recommended", "default_in_all", "needs_engram_tables"):
                if not isinstance(a.get(bfield), bool):
                    fail(eid, "addon %r field %r must be bool" % (aid, bfield))
            if not is_num(a.get("download_gib")) or a["download_gib"] <= 0:
                fail(eid, "addon %r download_gib must be positive" % (aid,))
            sflag = a.get("server_flag")
            if sflag is not None and (not isinstance(sflag, str) or not sflag.startswith("--")):
                fail(eid, "addon %r server_flag %r must be None or start with '--'" % (aid, sflag))
            if a.get("default_in_all") is True and isinstance(a.get("slot"), str):
                if a["slot"] in all_slots:
                    fail(eid, "multiple default_in_all addons share slot %r" % (a["slot"],))
                all_slots.add(a["slot"])


def check_feature_notes(entry):
    """Non-unified entries must expose feature_notes[*] for Drafter/Engram/Vision/KV explanations."""
    global checks
    eid = entry["id"]
    notes = entry.get("feature_notes")
    checks += 1
    if not isinstance(notes, list) or not notes:
        fail(eid, "non-unified entry must define a non-empty 'feature_notes' list")
        return
    for n in notes:
        checks += 1
        if not isinstance(n, dict):
            fail(eid, "feature_notes item is not an object: %r" % (n,))
            continue
        if n.get("kind") not in ADDON_KINDS:
            fail(eid, "feature_notes kind %r not in %r" % (n.get("kind"), ADDON_KINDS))
        for sfield in ("name", "summary"):
            if not isinstance(n.get(sfield), str) or not n[sfield].strip():
                fail(eid, "feature_notes %r is missing or empty" % sfield)


def parse_install_sh_ram(path):
    """Re-parse the RAM constants scripts/install.sh computes its layout from."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    constants = {}
    for name in ("ENGRAM_GIB", "RAM_MARGIN_GIB", "W8_ONE_CARD_EXPERTS_GIB"):
        match = re.search(r"^%s=(\d+)" % name, text, re.M)
        if match is None:
            return None, "%s: cannot find a '%s=<int>' assignment" % (INSTALL_SH, name)
        constants[name] = int(match.group(1))
    body = re.search(r"^compute_layout\(\)\s*\{.*?^\}", text, re.M | re.S)
    if body is None:
        return None, "%s: cannot find the compute_layout() function body" % INSTALL_SH
    for name in ("ENGRAM_GIB", "RAM_MARGIN_GIB", "W8_ONE_CARD_EXPERTS_GIB"):
        if name not in body.group(0):
            return None, ("%s: compute_layout() no longer uses %s, so the catalog's RAM rule and "
                          "the installer's have drifted" % (INSTALL_SH, name))
    constants["two_card_gib"] = constants["ENGRAM_GIB"] + constants["RAM_MARGIN_GIB"]
    constants["one_card_w8_gib"] = (constants["ENGRAM_GIB"] + constants["W8_ONE_CARD_EXPERTS_GIB"]
                                    + constants["RAM_MARGIN_GIB"])
    return constants, None


def main(argv):
    global checks
    sys.dont_write_bytecode = True
    root = repo_root(argv)
    catalog_path = os.path.join(root, CATALOG)

    try:
        with open(catalog_path, encoding="utf-8") as handle:
            raw_text = handle.read()
        catalog = json.loads(raw_text)
    except OSError as exc:
        print("FAIL: <catalog>: cannot read %s: %s" % (catalog_path, exc))
        return 1
    except ValueError as exc:
        print("FAIL: <catalog>: %s does not parse as JSON: %s" % (CATALOG, exc))
        return 1

    checks += 2
    if "/home/" in raw_text or "/root/" in raw_text:
        fail("<catalog>", "catalog JSON contains a local /home/ or /root/ path")
    if re.search(r"\$[0-9]", raw_text) is not None:
        fail("<catalog>", "catalog JSON contains a dollar price figure")

    if not isinstance(catalog, dict):
        fail("<catalog>", "the top level is %s, not an object" % type(catalog).__name__)
        return 1
    if catalog.get("credit") != CREDIT:
        fail("<catalog>", "credit is %r, it must be exactly %r" % (catalog.get("credit"), CREDIT))
    if catalog.get("schema_version") != 1:
        fail("<catalog>", "schema_version is %r, expected 1" % (catalog.get("schema_version"),))
    models = catalog.get("models")
    if not isinstance(models, list):
        fail("<catalog>", "'models' is missing or not a list")
        for line in failures:
            print(line)
        return 1

    seen = set()
    for entry in models:
        entry_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(entry_id, str):
            fail("<catalog>", "an entry has no string 'id'")
            continue
        before = len(failures)
        for field, expected in REQUIRED.items():
            checks += 1
            if field not in entry:
                fail(entry_id, "required field %r is missing" % field)
            elif not isinstance(entry[field], expected):
                fail(entry_id, "field %r is %s, expected %s"
                     % (field, type(entry[field]).__name__,
                        "/".join(t.__name__ for t in expected) if isinstance(expected, tuple)
                        else expected.__name__))
        if len(failures) > before:
            continue
        for field in NONEMPTY:
            checks += 1
            value = entry.get(field)
            if isinstance(value, str) and not value.strip():
                fail(entry_id, "field %r is empty" % field)
        if not ID_RE.match(entry["id"]):
            fail(entry_id, "id does not match ^[a-z0-9-]+$")
        if entry_id in seen:
            fail(entry_id, "duplicate id")
        seen.add(entry_id)

        # presets (for non-unified entries) and manifests must exist in this checkout
        checks += 2
        if entry["install_mode"] == "unified_hf":
            if not ID_RE.match(entry["preset"]):
                fail(entry_id, "unified_hf preset %r must match ^[a-z0-9-]+$" % entry["preset"])
        else:
            preset_path = os.path.join(root, PRESET_DIR, entry["preset"] + ".env")
            if not os.path.isfile(preset_path):
                fail(entry_id, "preset %r is not a file at %s" % (entry["preset"], preset_path))
        if entry["manifest"] is not None:
            manifest_path = os.path.join(root, DATA_DIR, entry["manifest"])
            if not os.path.isfile(manifest_path):
                fail(entry_id, "manifest %r is not a file at %s" % (entry["manifest"], manifest_path))

        # card rules
        checks += 3
        if not entry["cards_supported"] or not all(is_int(c) and c > 0 for c in entry["cards_supported"]):
            fail(entry_id, "cards_supported must be a non-empty list of positive integers")
        elif entry["cards_recommended"] not in entry["cards_supported"]:
            fail(entry_id, "cards_recommended %r is not one of cards_supported %r"
                 % (entry["cards_recommended"], entry["cards_supported"]))
        if entry["tier"] not in TIERS:
            fail(entry_id, "tier %r is not one of %r" % (entry["tier"], list(TIERS)))
        if entry["install_mode"] not in INSTALL_MODES:
            fail(entry_id, "install_mode %r is not one of %r"
                 % (entry["install_mode"], list(INSTALL_MODES)))
        check_tp_map(entry, "min_vram_per_card_gib_by_tp", "vram")
        check_tp_map(entry, "ram_gib_by_tp", "ram")

        if entry["install_mode"] == "unified_hf":
            check_unified_schema(entry)
        else:
            check_feature_notes(entry)

        # measured speeds: a number must name its document, an absence must say so
        speeds = entry["measured_speeds"]
        checks += 3
        source = speeds.get("source")
        if not isinstance(source, str) or not source.strip():
            fail(entry_id, "measured_speeds.source is missing or empty")
        card_keys = [k for k in speeds if k.endswith(("_cards", "_card"))]
        if entry["measured"]:
            if not card_keys:
                fail(entry_id, "measured is true but no '<n>_card(s)' speed is given")
            for key in card_keys:
                if "tok/s" not in speeds[key]:
                    fail(entry_id, "measured_speeds[%r] quotes no tok/s figure" % key)
        else:
            if card_keys:
                fail(entry_id, "measured is false but '%s' is given" % ", ".join(sorted(card_keys)))
            if not isinstance(speeds.get("note"), str) or not speeds["note"].strip():
                fail(entry_id, "measured is false but measured_speeds.note does not say why")

        # sizes: only this repository's own bakes may be presented as measured
        checks += 3
        if entry["tier"] == "bline" and entry["download_gib_approx"]:
            if not (entry["install_mode"] == "ds41_iq" and "ESTIMATE" in entry["size_source"] and "~" in entry["size_source"]):
                fail(entry_id, "tier is bline (a size this repository measured) but "
                               "download_gib_approx is true")
        if entry["tier"] == "upstream":
            if not entry["download_gib_approx"]:
                fail(entry_id, "tier is upstream (no size measured here) but "
                               "download_gib_approx is false")
            prose = entry["size_source"] + " " + str(entry.get("size_note", ""))
            if "~" not in prose:
                fail(entry_id, "download_gib_approx is true but no '~' marks the size as "
                               "approximate in size_source")
        if entry["download_gib"] is None and not entry["download_gib_approx"]:
            fail(entry_id, "download_gib is null but download_gib_approx is false")

        # install command and launch command
        checks += 2
        want_cmd = "scripts/bline-ctl.sh models install " + entry["id"]
        if entry["install_mode"] == "unified_hf":
            if not (entry["install_cmd"] == want_cmd or entry["install_cmd"].startswith(want_cmd + " --")):
                fail(entry_id, "unified_hf install_cmd %r must equal or extend %r" % (entry["install_cmd"], want_cmd))
        elif entry["install_cmd"] != want_cmd:
            fail(entry_id, "install_cmd is %r, expected %r" % (entry["install_cmd"], want_cmd))
        if entry["install_mode"] in ("upstream_download", "ds41_iq"):
            launch = entry.get("launch_cmd")
            if not isinstance(launch, str) or "XEN_MODEL_ENV=" not in launch:
                fail(entry_id, "%s entries need a launch_cmd naming XEN_MODEL_ENV" % entry["install_mode"])
            elif ("XEN_MODEL_ENV=" + entry["preset"] + " ") not in launch + " ":
                fail(entry_id, "launch_cmd %r does not name this entry's preset %r"
                     % (launch, entry["preset"]))

        # every verbatim cite must still be in the file it names
        for cite in entry["verbatim_cites"]:
            checks += 1
            if not isinstance(cite, dict) or "file" not in cite or "text" not in cite:
                fail(entry_id, "a verbatim cite is not {file, text}: %r" % (cite,))
                continue
            cite_path = os.path.join(root, cite["file"])
            if not os.path.isfile(cite_path):
                fail(entry_id, "verbatim cite names a file that is not here: %s" % cite["file"])
                continue
            with open(cite_path, encoding="utf-8") as handle:
                if cite["text"] not in handle.read():
                    fail(entry_id, "verbatim cite %r is not in %s any more"
                         % (cite["text"], cite["file"]))

    missing = [i for i in WANTED_IDS if i not in seen]
    extra = sorted(seen - set(WANTED_IDS))
    if missing:
        fail("<catalog>", "missing ids: %s" % ", ".join(missing))
    if extra:
        fail("<catalog>", "unexpected ids: %s" % ", ".join(extra))

    # RAM drift against scripts/install.sh
    install_path = os.path.join(root, INSTALL_SH)
    constants, problem = parse_install_sh_ram(install_path) if os.path.isfile(install_path) else (None, "%s is not a file" % INSTALL_SH)
    compared = 0
    if constants is None:
        fail("<catalog>", "RAM drift check could not run: %s" % problem)
    else:
        for entry in models:
            entry_id = entry.get("id", "<catalog>")
            if not isinstance(entry_id, str) or not entry_id.startswith("qwen4-35b-a3b"):
                continue
            ram = entry.get("ram_gib_by_tp")
            if not isinstance(ram, dict):
                continue
            want = {"2": constants["two_card_gib"]}
            if entry_id == "qwen4-35b-a3b-int8":
                want["1"] = constants["one_card_w8_gib"]
            else:
                want["1"] = constants["two_card_gib"]
            for tp, expected in sorted(want.items()):
                compared += 1
                checks += 1
                got = ram.get(tp)
                if got != expected:
                    fail(entry_id, "ram_gib_by_tp[%r] is %r but scripts/install.sh needs %d GiB "
                                   "(ENGRAM_GIB %d + RAM_MARGIN_GIB %d%s)"
                         % (tp, got, expected, constants["ENGRAM_GIB"], constants["RAM_MARGIN_GIB"],
                            " + W8_ONE_CARD_EXPERTS_GIB %d" % constants["W8_ONE_CARD_EXPERTS_GIB"]
                            if tp == "1" and entry_id == "qwen4-35b-a3b-int8" else ""))
        values = {v for e in models if isinstance(e.get("ram_gib_by_tp"), dict)
                  for v in e["ram_gib_by_tp"].values()}
        if compared < 6:
            fail("<catalog>", "the RAM drift check compared %d values, expected 6" % compared)
        if constants["two_card_gib"] not in values:
            fail("<catalog>", "no catalog ram_gib_by_tp value equals the %d GiB rule"
                 % constants["two_card_gib"])
        if constants["one_card_w8_gib"] not in values:
            fail("<catalog>", "no catalog ram_gib_by_tp value equals the %d GiB one-card 8-bit rule"
                 % constants["one_card_w8_gib"])
        install_text = open(install_path, encoding="utf-8").read()
        q38_entry = next((e for e in models if isinstance(e, dict) and e.get("id") == "qwen38-flash-next-w4a16"), None)
        if q38_entry is not None:
            for key, var in (("4", "Q38_RAM_TP4_GIB"), ("2", "Q38_RAM_TP2_GIB"), ("1", "Q38_RAM_TP1_GIB")):
                m = re.search(r"\b%s=(\d+)" % var, install_text)
                if m:
                    checks += 1
                    if q38_entry["ram_gib_by_tp"].get(key) != int(m.group(1)):
                        fail("qwen38-flash-next-w4a16", "ram_gib_by_tp[%r] is %r but %s=%s in %s"
                             % (key, q38_entry["ram_gib_by_tp"].get(key), var, m.group(1), INSTALL_SH))
            for field, var in (("download_gib", "Q38_DL_GIB"), ("disk_need_gib", "Q38_NEED_GIB")):
                m = re.search(r"\b%s=(\d+)" % var, install_text)
                if m:
                    checks += 1
                    if q38_entry.get(field) != int(m.group(1)):
                        fail("qwen38-flash-next-w4a16", "%s is %r but %s=%s in %s"
                             % (field, q38_entry.get(field), var, m.group(1), INSTALL_SH))

    # DeepSeek drift check against scripts/install-ds41.sh and models/presets/deepseek41-flash-1214-iq.env
    ds = next((e for e in models if isinstance(e, dict) and e.get("id") == "deepseek41-flash-1214-iq"), None)
    if ds is not None:
        try:
            sh_text = open(os.path.join(root, "scripts", "install-ds41.sh"), encoding="utf-8").read()
            env_text = open(os.path.join(root, PRESET_DIR, ds["preset"] + ".env"), encoding="utf-8").read()
        except OSError as exc:
            fail(ds["id"], "cannot read the installer or the preset for the drift check: %s" % exc)
            sh_text = env_text = ""
        def sh_num(name):
            m = re.search(r"^%s=(\d+)" % name, sh_text, re.M)
            return int(m.group(1)) if m else None
        for what, got, want in (("scripts/install-ds41.sh DS41_RAM_GIB", sh_num("DS41_RAM_GIB"), ds["ram_gib_by_tp"].get("4")),
                                ("scripts/install-ds41.sh DS41_DISK_NEED_GIB", sh_num("DS41_DISK_NEED_GIB"), ds["disk_need_gib"]),
                                ("scripts/install-ds41.sh DS41_CARDS", sh_num("DS41_CARDS"), 4),
                                ("preset XEN_DS41_RAM_GIB", (int(re.search(r"^XEN_DS41_RAM_GIB=(\d+)", env_text, re.M).group(1)) if re.search(r"^XEN_DS41_RAM_GIB=(\d+)", env_text, re.M) else None), ds["ram_gib_by_tp"].get("4"))):
            checks += 1
            if got != want:
                fail(ds["id"], "%s is %r, the catalog has %r" % (what, got, want))
        checks += 1
        if sh_num("DS41_RAM_GIB") is not None and sh_num("DS41_ENGRAM_GIB") is not None and sh_num("DS41_RAM_MARGIN_GIB") is not None and \
                sh_num("DS41_ENGRAM_GIB") + sh_num("DS41_RAM_MARGIN_GIB") != sh_num("DS41_RAM_GIB"):
            fail(ds["id"], "DS41_ENGRAM_GIB + DS41_RAM_MARGIN_GIB is not DS41_RAM_GIB in scripts/install-ds41.sh")

    if failures:
        for line in failures:
            print(line)
        print("FAIL: %d problem(s) in %s" % (len(failures), CATALOG))
        return 1
    ok("%d entries, %d assertions, %d verbatim cites re-found in their files"
       % (len(models), checks, sum(len(e["verbatim_cites"]) for e in models)))
    ok("RAM drift: %d GiB per copy and %d GiB for a one-card 8-bit copy match %s "
       "(ENGRAM_GIB %d + RAM_MARGIN_GIB %d + W8_ONE_CARD_EXPERTS_GIB %d), %d values compared"
       % (constants["two_card_gib"], constants["one_card_w8_gib"], INSTALL_SH,
          constants["ENGRAM_GIB"], constants["RAM_MARGIN_GIB"],
          constants["W8_ONE_CARD_EXPERTS_GIB"], compared))
    ok("credit is exactly %r; every preset, unified hub, UX field, and non-null manifest verified" % CREDIT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
