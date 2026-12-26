#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""bline_models_lib.py - the model picker's pure detection and fit functions (sub-task 5.2a+5.2b).

scripts/bline-models.py (the `bline-ctl.sh models` CLI) and /ui/api/models build on three pure
functions: detect_hardware() -> cards, RAM, free disk, running layout; detect_installed_models()
-> {folder: {"installed", "active", "path"}}; evaluate_fit(entry, hw, installed) -> the 7-step
matrix of TASK.md section 5.4. Every function is a pure read (or a pure dict transform), so the
whole matrix tests offline against fake sysfs / meminfo trees. `entry` is one dict of
scripts/data/models-catalog.json (schema TASK.md 5.4; that file belongs to sub-task 5.1, never opened here).

Env hooks (the names scripts/install.sh uses, never renamed): BLINE_SYSFS [/sys],
BLINE_MEMINFO [/proc/meminfo], BLINE_FAKE_RAM_GB (fake MemTotal+MemAvailable, as install.sh
does), BLINE_FAKE_DISK_GB (fake free disk, as free_gib does), BLINE_HOME
[~/.local/share/bline], MODELS_DIR / XEN_MODELS_DIR / ~/models. Cards (install.sh detect_cards):
Intel 0x8086, class 0x03* only; e223 = Arc Pro B70 32 GB, e222 = Arc Pro B65 32 GB, e211 =
Arc Pro B60 24 GB; the iGPU is not a compute card. RAM rules mirror install.sh: whole GiB (kB
truncated), and ram_available_gib becomes ram_total_gib while our supervisor runs (install.sh:527).
"""
import os
import shutil

CREDIT = "B-Line, built on Niluthon's Xenithium"
CARD_TABLE = {
    "e223": ("Arc Pro B70", 32),
    "e222": ("Arc Pro B65", 32),
    "e211": ("Arc Pro B60", 24),
    "e212": ("Arc Pro B50", 16),
    "e20b": ("Arc B580", 12),
    "e20c": ("Arc B570", 10),
}
WSL_GPU_PCIS = {
    "b70": "e223",
    "b65": "e222",
    "b60": "e211",
    "b50": "e212",
    "b580": "e20b",
    "b570": "e20c",
}
SMALL_CARD_PCIS = frozenset(("e212", "e20b", "e20c"))
# Intel Panther Lake (Xe3 / Arc B390) display PCI device IDs bound to the Linux `xe` driver.
# Only reported when no discrete Arc card is installed; unified-memory VRAM is budgeted as
# MemTotal - IGPU_OS_HEADROOM_GIB (matching include/xenithium/arch/hy41/scratch_arena.hpp).
PTL_IGPU_PCIS = frozenset(("b080", "b081", "b082", "b083", "b084", "b085", "b086", "b087",
                           "b08f", "b090", "b0a0", "b0b0"))
IGPU_OS_HEADROOM_GIB = 8
LOW_RAM_BELOW_GIB = 40          # install.sh LOW_RAM_BELOW_GIB=40
LOW_RAM_FLOOR_GIB = 11          # install.sh LOW_RAM_COPY_GIB (3) + RAM_MARGIN_GIB (8)
INTEL_VENDOR = "0x8086"
DISPLAY_CLASS = "0x03"          # class 0x03xxxx: display controllers
__all__ = ["CREDIT", "CARD_TABLE", "WSL_GPU_PCIS", "SMALL_CARD_PCIS", "PTL_IGPU_PCIS",
           "IGPU_OS_HEADROOM_GIB", "LOW_RAM_BELOW_GIB", "LOW_RAM_FLOOR_GIB",
           "detect_hardware", "detect_installed_models", "model_state", "evaluate_fit"]


def _env(name, default=None):
    value = os.environ.get(name, "")
    return value if value else default


def _fake_int(name):   # BLINE_FAKE_RAM_GB / BLINE_FAKE_DISK_GB: install.sh trusts them; garbage is ignored.
    try:
        return int(_env(name))
    except (TypeError, ValueError):
        return None


def _read_text(path):
    with open(path, encoding="ascii", errors="replace") as handle:
        return handle.read().strip()


def _meminfo_gib(meminfo_path, key):
    # install.sh: awk '$1==k":" {printf "%d", $2/1048576}' - the kB figure, truncated to GiB
    try:
        with open(meminfo_path, encoding="ascii", errors="replace") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) >= 2 and fields[0] == key + ":":
                    return int(fields[1]) // 1048576
    except (OSError, ValueError):
        pass
    return 0


def _supervisor_pid(bline_home):
    # install.sh sup_running()/tagged(): the pid file holds a live pid tagged "<bline_home>:supervisor".
    if not bline_home:
        return None
    try:
        pid = int(_read_text(os.path.join(bline_home, "run", "supervisor.pid")))
    except (OSError, ValueError):
        return None
    if pid <= 0:
        return None
    try:
        with open("/proc/%d/environ" % pid, "rb") as handle:
            entries = handle.read().split(b"\0")
    except OSError:
        return None
    return pid if ("BLINE_TAG=%s:supervisor" % bline_home).encode() in entries else None


def _models_root(models_root):
    return (models_root or _env("MODELS_DIR") or _env("XEN_MODELS_DIR")
            or os.path.expanduser("~/models"))


def _free_gib(path, fake_gb=None):
    # install.sh free_gib(): walk up to an existing parent, df -Pk, $4/1048576 (1 KiB blocks truncated to GiB);
    # shutil's free counts the same blocks, so // 1024**3 matches it.
    if fake_gb is not None:
        return int(fake_gb)
    probe = path or "/"
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        return shutil.disk_usage(probe or "/").free // (1024 ** 3)
    except OSError:
        return 0


def _scan_cards(sysfs, ram_total_gib=0):
    """The compute cards of $sysfs in PCI address order (install.sh detect_cards): each
    {"addr", "pci", "model", "card_vram_gib", "vram_gib" (alias), "driver"}.
    When no discrete Arc card is present, a Panther Lake Xe3 iGPU (Arc B390) is reported with its
    unified-memory budget (MemTotal - 8 GiB OS cushion, floored at 8 GiB) and integrated=True."""
    root = os.path.join(sysfs, "bus", "pci", "devices")
    cards = []
    ptl_igpus = []
    try:
        addresses = sorted(os.listdir(root))
    except OSError:
        addresses = []
    for address in addresses:
        device_dir = os.path.join(root, address)
        try:
            vendor, klass, device = (_read_text(os.path.join(device_dir, name)).lower()
                                     for name in ("vendor", "class", "device"))
        except OSError:
            continue
        if vendor != INTEL_VENDOR or not klass.startswith(DISPLAY_CLASS):
            continue
        device = device[2:] if device.startswith("0x") else device
        link = os.path.join(device_dir, "driver")
        driver = os.path.basename(os.path.realpath(link)) if os.path.islink(link) else "none"
        if device in CARD_TABLE:
            model, vram = CARD_TABLE[device]
            cards.append({"addr": address, "pci": device, "model": model,
                          "card_vram_gib": vram, "vram_gib": vram, "driver": driver})
        elif device in PTL_IGPU_PCIS:
            ptl_igpus.append((address, device, driver))
    if not cards and ptl_igpus:
        address, device, driver = ptl_igpus[0]
        eff_vram = max(int(ram_total_gib) - IGPU_OS_HEADROOM_GIB, 8) if int(ram_total_gib or 0) > 0 else 16
        cards.append({"addr": address, "pci": device, "model": "Arc B390 iGPU (Panther Lake)",
                      "card_vram_gib": eff_vram, "vram_gib": eff_vram, "driver": driver, "integrated": True})
    if not cards:
        wsl_key = (_env("BLINE_WSL_GPU") or "").strip().lower()
        wsl_pci = WSL_GPU_PCIS.get(wsl_key)
        if wsl_pci and wsl_pci in CARD_TABLE:
            model, vram = CARD_TABLE[wsl_pci]
            cards.append({"addr": "wsl2:dxg0", "pci": wsl_pci, "model": model,
                          "card_vram_gib": vram, "vram_gib": vram, "driver": "dxg"})
    return cards


def detect_hardware(sysfs=None, meminfo=None, models_root=None, bline_home=None):
    """What this machine is; arguments fall back to the env hooks, then the install.sh defaults.
    Returns {"cards", "card_count", "ram_total_gib", "ram_available_gib" (== ram_total_gib while
    the supervisor runs, install.sh:527), "disk_free_gib", "layout_running", "bline_home", "models_root"}."""
    sysfs = sysfs or _env("BLINE_SYSFS", "/sys")
    meminfo = meminfo or _env("BLINE_MEMINFO", "/proc/meminfo")
    bline_home = bline_home or _env("BLINE_HOME", os.path.expanduser("~/.local/share/bline"))
    models_root = _models_root(models_root)
    ram_total = _meminfo_gib(meminfo, "MemTotal")
    ram_available = _meminfo_gib(meminfo, "MemAvailable")
    fake_ram = _fake_int("BLINE_FAKE_RAM_GB")
    if fake_ram is not None:
        ram_total = ram_available = fake_ram   # install.sh sets both
    cards = _scan_cards(sysfs, ram_total_gib=ram_total)
    layout_running = _supervisor_pid(bline_home) is not None
    if layout_running:
        ram_available = ram_total   # install.sh:527 - our copies hold the RAM now; they restart below
    return {"cards": cards, "card_count": len(cards), "ram_total_gib": ram_total,
            "ram_available_gib": ram_available, "disk_free_gib": _free_gib(models_root, _fake_int("BLINE_FAKE_DISK_GB")),
            "layout_running": layout_running, "bline_home": bline_home, "models_root": models_root}


def detect_installed_models(models_root=None, bline_home=None):
    """{folder: {"installed": True, "active": bool, "path": realpath}} of the checkpoints on
    disk: a non-empty folder under the models folder is installed; it is active when the current
    $BLINE_HOME/layout "model=" line (the one bline-ctl.sh reads) points at that folder. A
    configured-but-stopped model is still active in that sense; hw["layout_running"] says up."""
    models_root = _models_root(models_root)
    bline_home = bline_home or _env("BLINE_HOME", os.path.expanduser("~/.local/share/bline"))
    try:
        names = sorted(os.listdir(models_root))
    except OSError:
        names = []
    found = {}
    for name in names:
        path = os.path.join(models_root, name)
        try:
            if not os.listdir(path):
                continue                 # an empty folder is not a checkpoint; a file is not one either
        except OSError:
            continue
        found[name] = {"installed": True, "active": False, "path": os.path.realpath(path)}
    served = set()
    try:
        with open(os.path.join(bline_home, "layout"), encoding="utf-8", errors="replace") as handle:
            rows = (line.strip() for line in handle
                    if line.strip().startswith("model=") and line.strip()[6:].strip())
            served = {os.path.realpath(row[6:].strip()) for row in rows}
    except OSError:
        pass
    for row in found.values():
        row["active"] = row["path"] in served
    return found


def model_state(entry, installed):
    """One catalog entry against detect_installed_models(): {"installed": bool, "active": bool}.
    `installed` may be that entry's own state row, the whole folder map, a bool, or None."""
    if installed is None or isinstance(installed, bool):   # None, or a plain yes/no
        return {"installed": bool(installed), "active": False}
    if not isinstance(installed, dict):
        return {"installed": bool(installed), "active": False}
    flag = installed.get("installed")
    if isinstance(flag, bool):                          # this entry's own state row
        return {"installed": flag, "active": bool(installed.get("active", False))}
    names = [entry.get("local_dir_name"), entry.get("id")]   # the folder names, in order of trust
    repo = entry.get("repo")
    if isinstance(repo, str) and repo:
        names.append(repo.rsplit("/", 1)[-1])
    for name in names:                                 # the whole folder map
        row = installed.get(name)
        if isinstance(row, dict):
            return {"installed": bool(row.get("installed", False)), "active": bool(row.get("active", False))}
        if row is not None:
            return {"installed": bool(row), "active": False}
    return {"installed": False, "active": False}


def _fit(status, tp, copies, reasons, notes):
    return {"status": status, "recommended_tp": tp, "max_copies": copies,
            "reasons": list(reasons), "notes": list(notes)}


def _card_vram(card):
    return int(card.get("card_vram_gib", card.get("vram_gib", 0)) or 0)


def _describe_cards(cards):
    if not cards:
        return "found no supported Intel Arc card"
    best = max(cards, key=_card_vram)
    vram = _card_vram(best)
    name = str(best.get("model", "card")).replace("Arc Pro ", "")   # "found 1 x 24 GB B60"
    return "found %d x %d GB %s" % (sum(1 for c in cards if _card_vram(c) == vram), vram, name)


def _speed_for(entry, tp):
    """The catalog's verbatim measured speed for this many cards per copy, or ""."""
    speeds = entry.get("measured_speeds")
    if not isinstance(speeds, dict):
        return ""
    for key in ("%d_cards" % tp, "%d_card" % tp, "%dc" % tp):
        value = speeds.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _max_copies(entry, tp, eligible_count, ram_available, ram_need):
    """How many independent copies the machine runs now: the cards allow eligible_count // tp,
    the RAM ram_available // ram_need (install.sh charges every copy the catalog's ram_gib_by_tp
    figure, table plus margin). Capped at 1 when multi_copy_supported is false."""
    by_cards = eligible_count // tp if tp > 0 else 0
    by_ram = ram_available // ram_need if ram_need > 0 else by_cards
    copies = min(by_cards, by_ram)
    if not entry.get("multi_copy_supported", True):
        copies = min(copies, 1)
    return max(copies, 0)


def evaluate_fit(entry, hw, installed):
    """The 7-step fit matrix of TASK.md section 5.4, pure - one catalog entry, one machine.
    Returns {"status": "fits"|"fits-slower"|"needs-disk"|"does-not-fit", "recommended_tp":
    int|None, "max_copies": int, "reasons": [...], "notes": [...]}.
    1 per-TP eligible cards = card_vram_gib >= min_vram_per_card_gib_by_tp[tp];  2 no supported TP
    has enough eligible cards -> does-not-fit;  3 tp = cards_recommended when viable, else the
    largest viable supported TP;  4 ram_available_gib < ram_need (honoring install.sh --low-ram
    auto on <40 GiB hosts for Qwen4 -> 11 GiB floor) -> does-not-fit (+ hints);  5 not installed
    and disk_free_gib < disk_need_gib -> needs-disk;  6 tp < cards_recommended -> fits-slower
    (+ the measured speed);  7 otherwise fits."""
    if not isinstance(entry, dict) or not isinstance(hw, dict):
        raise TypeError("evaluate_fit needs the catalog entry dict and the detect_hardware() dict")
    base_vram = int(entry.get("min_vram_per_card_gib", 0) or 0)
    vram_by_tp = entry.get("min_vram_per_card_gib_by_tp") or {}
    cards = hw.get("cards") or []
    any_igpu = any(isinstance(c, dict) and bool(c.get("integrated")) for c in cards)
    if cards and any_igpu and entry.get("igpu_supported") is False:
        return _fit("does-not-fit", None, 0,
                    ["requires a discrete Intel Arc Pro GPU (%s)" % _describe_cards(cards)],
                    [])
    supported = sorted({int(tp) for tp in (entry.get("cards_supported") or [1]) if int(tp) > 0})
    if not supported:
        supported = [1]
    recommended = entry.get("cards_recommended")
    recommended = int(recommended) if isinstance(recommended, (int, float)) and recommended else None

    min_igpu_vram = int(entry.get("min_igpu_vram_gib", 0) or 0)

    def need_vram_for(tp_val):
        v = vram_by_tp.get(str(tp_val))
        need = int(v) if isinstance(v, (int, float)) and v > 0 else base_vram
        if any_igpu and min_igpu_vram > need:
            need = min_igpu_vram
        return need

    eligible_by_tp = {
        tp_val: [card for card in cards if _card_vram(card) >= need_vram_for(tp_val)]
        for tp_val in supported
    }
    candidates = [tp_val for tp_val in supported if len(eligible_by_tp[tp_val]) >= tp_val]
    if not candidates:
        reqs = []
        seen_vram = set()
        for tp_val in supported:
            nv = need_vram_for(tp_val)
            if nv not in seen_vram:
                seen_vram.add(nv)
                reqs.append((tp_val, nv))
        if len(reqs) == 1:
            need_c, need_v = reqs[0]
            req_str = "%d x %d GB card%s" % (need_c, need_v, "" if need_c == 1 else "s")
        else:
            req_str = " or ".join("%d x %d GB card%s" % (tc, tv, "" if tc == 1 else "s") for tc, tv in reqs)
        notes = []
        if (entry.get("id") in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-bf16")
                and any(str(c.get("pci", "")).lower() in SMALL_CARD_PCIS for c in cards)):
            notes.append("experimental 10-16 GB support on 1 card: scripts/install.sh --small-cards (docs/SMALLCARD.md)")
        return _fit("does-not-fit", None, 0,
                    ["needs at least %s (%s)" % (req_str, _describe_cards(cards))],
                    notes)

    tp = recommended if recommended in candidates else max(candidates)
    eligible = eligible_by_tp[tp]

    ram_by_tp = entry.get("ram_gib_by_tp") or {}
    ram_need = int(ram_by_tp.get(str(tp), 0) or 0)
    ram_total = int(hw.get("ram_total_gib", 0) or 0)
    ram_available = int(hw.get("ram_available_gib", ram_total) or 0)
    low_ram_note = ""
    is_qwen4 = entry.get("family") == "Qwen4-35B-A3B"
    low_ram_eligible = is_qwen4 and not (entry.get("id") == "qwen4-35b-a3b-int8" and tp == 1)
    if low_ram_eligible and 0 < ram_total < LOW_RAM_BELOW_GIB and ram_need > LOW_RAM_FLOOR_GIB:
        ram_need = LOW_RAM_FLOOR_GIB
        low_ram_note = ("low-RAM mode (<%d GiB host RAM): XEN_PLE_RESIDENT=0, XEN_PREFIX_CACHE_GIB=3 "
                        "(needs %d GiB RAM)" % (LOW_RAM_BELOW_GIB, LOW_RAM_FLOOR_GIB))
    if ram_need and ram_available < ram_need:
        two_card = int(ram_by_tp.get("2", 0) or 0)
        notes = []
        if tp == 1 and two_card and two_card < ram_need and 2 in supported:
            notes.append("2 cards per copy needs only %d GiB RAM" % two_card)
        elif low_ram_eligible and ram_need > LOW_RAM_FLOOR_GIB and ram_available >= LOW_RAM_FLOOR_GIB:
            notes.append("pass --low-ram on to run with %d GiB RAM (XEN_PLE_RESIDENT=0)" % LOW_RAM_FLOOR_GIB)
        return _fit("does-not-fit", tp, 0,
                    ["needs %d GiB RAM, %d GiB available" % (ram_need, ram_available)],
                    notes)

    combined_by_tp = entry.get("min_combined_mem_gib_by_tp") or {}
    comb_need = int(combined_by_tp.get(str(tp), 0) or 0) if not any_igpu else 0
    if comb_need > 0 and ram_available > 0:
        tp_vram = sum(sorted((_card_vram(c) for c in eligible), reverse=True)[:tp])
        if tp_vram + ram_available < comb_need:
            return _fit("does-not-fit", tp, 0,
                        ["needs %d GiB combined GPU VRAM + free RAM, found %d GB VRAM + %d GiB RAM"
                         % (comb_need, tp_vram, ram_available)],
                        [])

    state = model_state(entry, installed)
    disk_need = int(entry.get("disk_need_gib", 0) or 0)
    disk_free = int(hw.get("disk_free_gib", 0) or 0)
    if not state["installed"] and disk_need and disk_free < disk_need:
        return _fit("needs-disk", tp, 0, ["needs %d GiB disk, %d GiB free" % (disk_need, disk_free)], [])

    copies = _max_copies(entry, tp, len(eligible), ram_available, ram_need)
    if any_igpu:
        copies = min(copies, 1)
    speed = _speed_for(entry, tp)
    notes = []
    if recommended and tp < recommended:
        note = "slower than the recommended %d-card copy" % recommended
        notes.append(note + (": measured %s" % speed if speed else " (no measured speed in the catalog)"))
        if low_ram_note:
            notes.append(low_ram_note)
        return _fit("fits-slower", tp, copies, [], notes)
    if speed:
        notes.append("measured: %s" % speed)
    if low_ram_note:
        notes.append(low_ram_note)
    return _fit("fits", tp, copies, [], notes)
