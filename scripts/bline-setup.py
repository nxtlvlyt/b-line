#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""bline-setup.py - B-Line First-Launch Setup Interview Wizard.

Interactive, zero-dependency (Python 3 standard library only) guided setup wizard built directly
on top of scripts/bline-models.py and scripts/bline_models_lib.py (zero catalog duplication):
  1. Scans Intel Arc GPUs (B70, B65, B60, B50, B580, B570, Panther Lake Arc B390 iGPU),
     PCIe topology, host RAM, free disk, OS / kernel / WSL2, native engine binary, and Docker.
  2. Walks through plain-English choices (explaining what every option does before asking):
     use-case goal, best-fitting model + quant tier from scripts/data/models-catalog.json,
     Docker vs Native build, lossless speculative drafter, zero-VRAM Engram memory tables,
     GPU/CPU/Off vision, INT4/INT8 KV cache + context length, Web UI, and coding tools.
  3. Prints a complete Setup Plan (exact download GiB, VRAM estimate, build/Docker steps,
     and launch command) and either previews safely (--dry-run) or runs existing repo scripts.

Security & hygiene:
  - Pure stdlib, works under `python3 -I`, writes zero bytecode (`sys.dont_write_bytecode = True`).
  - Never uses `shell=True`, never reads or prints API keys / tokens / secrets.
  - Handles Ctrl-C and EOF cleanly with zero partial writes on `--dry-run` or cancellation.
"""
import argparse
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

CREDIT = "B-Line, built on Niluthon's Xenithium"
GHCR_IMAGE = "ghcr.io/nxtlvlyt/b-line:latest"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.dirname(HERE)

DISCRETE_CARD_TABLE = {
    "e223": ("Arc Pro B70", 32, "b70"),
    "e222": ("Arc Pro B65", 32, "b65"),
    "e211": ("Arc Pro B60", 24, "b60"),
    "e212": ("Arc Pro B50", 16, "b50"),
    "e20b": ("Arc B580", 12, "b580"),
    "e20c": ("Arc B570", 10, "b570"),
}

PTL_IGPU_PCIS = frozenset((
    "b080", "b081", "b082", "b083", "b084", "b085", "b086", "b087",
    "b08f", "b090", "b0a0", "b0b0",
))

WSL_CARD_PRESETS = {
    "b70": ("e223", "Arc Pro B70", 32),
    "b65": ("e222", "Arc Pro B65", 32),
    "b60": ("e211", "Arc Pro B60", 24),
    "b50": ("e212", "Arc Pro B50", 16),
    "b580": ("e20b", "Arc B580", 12),
    "b570": ("e20c", "Arc B570", 10),
}

_DOCKER_FLAG_ENV = {
    "--drafter-model": "XEN_DRAFTER_MODEL",
    "--selfspec-lora": "XEN_SELFSPEC_LORA",
    "--qsa-model": "XEN_QSA_MODEL",
    "--vision-model": "XEN_VISION_MODEL",
    "--vision-bridge": "XEN_VISION_BRIDGE",
}

_SERVED_MODEL_IDS = {
    "qwen4-35b-a3b-int4": "qwen4-35b-a3b",
    "qwen4-35b-a3b-bf16": "qwen4-35b-a3b",
    "qwen4-35b-a3b-int8": "qwen4-35b-a3b-w8",
    "qwen38-flash-next-w4a16": "qwen38-flash-next-w4a16-intel",
    "qwen38-27b-swift15": "qwen38-27b-w4a16",
    "qwen38-27b-autoround": "qwen38-27b-intel",
    "swift15-27b-int4-baked": "swift15-27b-int4-baked",
    "nanbeige43-33b-int4": "nanbeige43-33b",
    "flint-int4": "flint-int4",
    "deepseek41-flash-1214-iq": "deepseek-v4.1-flash-1214",
}

_DISPLAY_NAMES = {
    "hy41-flash": "Hy4.1-Flash (B-Line Local)",
    "bline-mini": "B-Line Mini 26B (B-Line Local)",
    "cascade3": "Cascade-3 30B (B-Line Local)",
    "muse-glimmer": "Muse-Glimmer 1.5 30B (B-Line Local)",
    "nemochonk": "NemoChonk-Nano 95B (B-Line Local)",
    "dory2": "Dory2.0 4B (B-Line Local)",
    "qwen4-35b-a3b-int4": "Qwen4-35B-A3B (B-Line Local)",
    "qwen4-35b-a3b-bf16": "Qwen4-35B-A3B (B-Line Local)",
    "qwen4-35b-a3b-int8": "Qwen4-35B-A3B INT8 (B-Line Local)",
    "qwen38-flash-next-w4a16": "Qwen3.8-Flash-Next (B-Line Local)",
    "deepseek41-flash-1214-iq": "DeepSeek-V4.1-Flash (B-Line Local)",
}


def resolve_served_model_id(entry):
    """Return the /v1/models ID served for `entry` (matching presets & bline-ctl.sh connect)."""
    mid = str(entry.get("id") or "").strip()
    return _SERVED_MODEL_IDS.get(mid, mid)


def friendly_model_display_name(entry):
    """Return a concise, human-friendly display name for GUI client forms."""
    mid = str(entry.get("id") or "").strip()
    if mid in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[mid]
    base = str(entry.get("family") or entry.get("name") or mid).split("(")[0].strip()
    return "%s (B-Line Local)" % base


def compute_recommended_max_output_tokens(context_window):
    """Compute a safe max_output_tokens default: 8192 (<=32K), 16384 (<=64K), 32768 (>=128K), always <= ctx // 2."""
    ctx = int(context_window or 32768)
    if ctx <= 32768:
        cap = 8192
    elif ctx <= 65536:
        cap = 16384
    else:
        cap = 32768
    return max(1024, min(cap, ctx // 2))


def build_client_settings_card(entry, api_port, keyfile_display, context_window, vision_enabled):
    """Build the Copy-Paste Client Settings Card from the wizard's resolved plan (never prints raw secrets)."""
    ctx = int(context_window)
    max_out = compute_recommended_max_output_tokens(ctx)
    vis_on = bool(vision_enabled)
    inp_types = ["text", "image"] if vis_on else ["text"]
    inp_disp = "[x] Text  [x] Image" if vis_on else "[x] Text  [ ] Image (off — text only)"
    port_s = str(api_port)
    return {
        "base_url": "http://127.0.0.1:%s/v1" % port_s,
        "container_client_tip": "http://host.docker.internal:%s/v1 (if your client app runs in another container)" % port_s,
        "api_key": "(your %s or bline-local)" % keyfile_display,
        "model_id": resolve_served_model_id(entry),
        "display_name": friendly_model_display_name(entry),
        "context_window": ctx,
        "max_output_tokens": max_out,
        "vision_enabled": vis_on,
        "input_types": inp_types,
        "input_types_display": inp_disp,
    }

GOALS = (
    ("coding", "Coding & Agentic Tools", "Claude Code, Codex, Cline, tool-calling, and repository editing"),
    ("chat", "General Chat & Reasoning", "Everyday assistant, writing, math, research, and long documents"),
    ("speed", "Maximum Speed", "Fastest instant token/sec replies and multi-user throughput"),
    ("accuracy", "Highest Accuracy", "Largest frontier model and highest-precision quant that fits your hardware"),
    ("vision", "Multimodal & Vision", "Chat with screenshots, UI mocks, diagrams, and photos"),
    ("browse", "Browse All Models", "View every compatible model in B-Line's catalog and pick directly"),
)

CONNECT_TOOLS = (
    ("claude-code", "Claude Code", "Anthropic Messages API (/v1/messages) — native, no proxy needed"),
    ("codex", "Codex CLI", "OpenAI Responses API (~/.codex/config.toml)"),
    ("opencode", "OpenCode", "Terminal coding agent (~/.config/opencode/opencode.json)"),
    ("cline", "Cline", "VS Code autonomous coding agent"),
    ("continue", "Continue", "VS Code & JetBrains coding assistant (~/.continue/config.yaml)"),
    ("aider", "Aider", "Terminal git pair-programmer"),
    ("openwebui", "Open WebUI", "Self-hosted multi-user chat frontend"),
)

MAX_PROMPT_RETRIES = 6

_SECRET_PATTERNS = (
    (re.compile(r"(https?://)[^/@\s]+@"), r"\1***@"),
    (re.compile(r"([?&](?:token|key|api_key|access_token|auth|sig|signature)=)[^&\s]+", re.I), r"\1***"),
    (re.compile(r"\b(hf_|sk-|ghp_)[A-Za-z0-9_-]{10,}\b"), r"\1***"),
    (re.compile(r"\b(bline-)[0-9a-fA-F]{16,}\b"), r"\1***"),
)


class WizardCancelled(Exception):
    """Raised when the user presses Ctrl-C or sends EOF during an interactive prompt."""

    def __init__(self, msg="Setup cancelled — nothing was changed.", code=130):
        super().__init__(msg)
        self.code = code


class WizardError(Exception):
    """Raised on invalid CLI arguments, corrupt catalog, or non-interactive refusal."""

    def __init__(self, msg, code=2):
        super().__init__(msg)
        self.code = code


def scrub_secrets(text):
    out = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


class Style:
    """Clean ANSI terminal styling when attached to a color TTY; pure plain text when piped or NO_COLOR."""

    def __init__(self, force_no_color=False):
        no_color_env = os.environ.get("NO_COLOR", "")
        force_color = os.environ.get("BLINE_FORCE_COLOR", "") == "1"
        term = os.environ.get("TERM", "")
        is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self.color = bool(not force_no_color and not no_color_env and term != "dumb" and (is_tty or force_color))
        enc = (getattr(sys.stdout, "encoding", None) or "").lower()
        self.unicode = "utf" in enc

    def _wrap(self, code, text):
        return ("\033[%sm%s\033[0m" % (code, text)) if self.color else str(text)

    def bold(self, text):
        return self._wrap("1", text)

    def cyan(self, text):
        return self._wrap("1;36", text)

    def green(self, text):
        return self._wrap("32", text)

    def yellow(self, text):
        return self._wrap("33", text)

    def red(self, text):
        return self._wrap("31", text)

    def dim(self, text):
        return self._wrap("2", text)

    def box(self, title, rows):
        """Render a clean summary box with aligned key/value or text rows."""
        plain_rows = []
        for row in rows:
            if isinstance(row, tuple):
                k, v = row
                plain_rows.append((str(k), str(v)))
            else:
                plain_rows.append(("", str(row)))
        key_w = max([len(k) for k, _ in plain_rows if k] + [12])
        rendered_plain = []
        for k, v in plain_rows:
            if k:
                rendered_plain.append("  %-*s  %s" % (key_w, k, v))
            else:
                rendered_plain.append("  %s" % v)
        inner_w = max([len(title) + 4] + [len(line) + 2 for line in rendered_plain] + [64])
        if self.unicode:
            tl, tr, bl, br, hz, vt = "┌", "┐", "└", "┘", "─", "│"
        else:
            tl, tr, bl, br, hz, vt = "+", "+", "+", "+", "-", "|"
        top_bar = hz + " " + title + " " + (hz * max(1, inner_w - len(title) - 3))
        out = [self.cyan(tl + top_bar + tr)]
        for (k, v), plain_line in zip(plain_rows, rendered_plain):
            pad = " " * max(0, inner_w - len(plain_line))
            if k:
                styled_body = "  %s  %s%s" % (self.bold("%-*s" % (key_w, k)), v, pad)
            else:
                styled_body = "  %s%s" % (v, pad)
            out.append(self.cyan(vt) + styled_body + self.cyan(vt))
        out.append(self.cyan(bl + (hz * inner_w) + br))
        return "\n".join(out)


def _read_text(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return default


def _parse_os_release(path):
    kv = {}
    for line in _read_text(path).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def load_models_cli(repo, catalog_override=None):
    """Load scripts/bline-models.py via importlib (SETUP_WIZARD_CATALOG_SPEC.md Section 1)."""
    cli_path = os.path.join(repo, "scripts", "bline-models.py")
    if not os.path.isfile(cli_path):
        raise WizardError("missing %s (run from a complete B-Line checkout)" % cli_path, 2)
    spec = importlib.util.spec_from_file_location("bline_models_cli", cli_path)
    models_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models_cli)
    if catalog_override:
        models_cli.CATALOG_PATH = os.path.abspath(os.path.expanduser(catalog_override))
    return models_cli


def _lspci_fallback_cards(lspci_text, ram_total_gib):
    """Optional fallback when sysfs has no PCI entries (e.g. BLINE_LSPCI_OUT or minimal containers)."""
    cards = []
    igpus = []
    if not lspci_text:
        return cards
    for line in lspci_text.splitlines():
        low = line.lower()
        if "8086:" not in low and "intel" not in low:
            continue
        if not any(k in low for k in ("vga", "display", "3d controller", "0300", "0380", "arc")):
            continue
        m_bdf = re.match(r"^([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]|[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\s", low)
        bdf = m_bdf.group(1) if m_bdf else "0000:00:02.0"
        if len(bdf.split(":")) == 2:
            bdf = "0000:" + bdf
        m_id = re.search(r"8086:([0-9a-f]{4})", low)
        dev_hex = m_id.group(1) if m_id else ""
        if dev_hex in DISCRETE_CARD_TABLE:
            name, vram, _short = DISCRETE_CARD_TABLE[dev_hex]
            cards.append({
                "addr": bdf,
                "pci": dev_hex,
                "model": name,
                "card_vram_gib": vram,
                "vram_gib": vram,
                "driver": "lspci",
            })
        elif dev_hex in PTL_IGPU_PCIS or "b390" in low or "panther lake" in low:
            eff_vram = max(int(ram_total_gib) - 8, 8) if int(ram_total_gib or 0) > 0 else 16
            igpus.append({
                "addr": bdf,
                "pci": dev_hex or "b080",
                "model": "Arc B390 iGPU (Panther Lake)",
                "card_vram_gib": eff_vram,
                "vram_gib": eff_vram,
                "driver": "xe",
                "integrated": True,
            })
    return cards if cards else igpus[:1]


def _probe_pcie_topology(repo, sysfs, cards, hermetic_sysfs):
    """Run scripts/b70/check-pcie-topo.py read-only when >= 2 discrete Arc Pro cards are present."""
    discrete = [c for c in cards if not c.get("integrated")]
    if len(discrete) < 2:
        return {"checked": False, "status": "single_or_none", "summary": "Single GPU / N/A", "p2p_mode": "auto"}
    topo_script = os.path.join(repo, "scripts", "b70", "check-pcie-topo.py")
    if not os.path.isfile(topo_script):
        return {"checked": False, "status": "missing_tool", "summary": "check-pcie-topo.py not present", "p2p_mode": "auto"}
    pro_addrs = [
        c["addr"] for c in discrete
        if str(c.get("pci", "")).lower() in ("e223", "e222", "e211") and c.get("addr")
    ]
    if len(pro_addrs) < 2:
        return {"checked": False, "status": "not_multi_pro", "summary": "Single root complex / N/A", "p2p_mode": "auto"}
    env = os.environ.copy()
    if hermetic_sysfs:
        env["PATH"] = ""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", topo_script, "--json", "--sysfs", sysfs, "--pci", ",".join(pro_addrs)],
            capture_output=True,
            text=True,
            env=env,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"checked": False, "status": "error", "summary": "Topology probe skipped", "p2p_mode": "host"}
    data = {}
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        data = {}
    warnings = data.get("link_warnings") or data.get("warnings") or []
    warn_suffix = (" (%s)" % "; ".join(str(w) for w in warnings[:2])) if warnings else ""
    if proc.returncode == 0:
        return {
            "checked": True,
            "status": "same_rc",
            "summary": "All %d cards share 1 PCIe root complex (direct peer P2P ready)%s" % (len(pro_addrs), warn_suffix),
            "p2p_mode": "peer",
        }
    if proc.returncode == 3:
        return {
            "checked": True,
            "status": "cross_rc",
            "summary": "Cards span multiple PCIe root complexes (auto-selects safe XEN_P2P_MODE=host)%s" % warn_suffix,
            "p2p_mode": "host",
        }
    return {
        "checked": True,
        "status": "unknown",
        "summary": "PCIe root complex unverified (defaults to safe XEN_P2P_MODE=host)%s" % warn_suffix,
        "p2p_mode": "host",
    }


def _refresh_wizard_snapshot(models_cli, lib, models_root, sysfs, meminfo, bline_home, cards_override=None):
    """Build or refresh the zero-duplication wizard catalog snapshot from scripts/bline-models.py."""
    try:
        if callable(getattr(models_cli, "build_wizard_catalog", None)) and cards_override is None:
            return models_cli.build_wizard_catalog(
                models_dir=models_root,
                sysfs=sysfs,
                meminfo=meminfo,
                bline_home=bline_home,
                include_non_fitting=True,
            )
        catalog, entries = models_cli.load_catalog()
    except SystemExit as exc:
        raise WizardError("catalog validation failed (exit %s)" % exc.code, 2)

    hw = lib.detect_hardware(sysfs=sysfs, meminfo=meminfo, models_root=models_root, bline_home=bline_home)
    if cards_override is not None:
        hw["cards"] = list(cards_override)
        hw["card_count"] = len(cards_override)
    installed = models_cli.installed_map(lib, models_root)
    payloads = []
    for entry in entries:
        st = models_cli.state_of(entry, installed)
        ft = models_cli.fit_of(lib, entry, hw, st)
        try:
            pl = models_cli.payload(entry, st, ft, hw=hw)
        except TypeError:
            pl = models_cli.payload(entry, st, ft)
        payloads.append(pl)
    rec_id = (
        models_cli.recommend_model_for_box(payloads, hw=hw)
        if callable(getattr(models_cli, "recommend_model_for_box", None))
        else (payloads[0]["id"] if payloads else None)
    )
    return {
        "schema_version": 1,
        "credit": catalog.get("credit") or CREDIT,
        "hardware": hw,
        "hardware_banner": models_cli.banner(hw),
        "engram_tables_dir": models_cli.load_settings().get("engram_tables_dir"),
        "recommended_model_id": rec_id,
        "models": payloads,
    }


def probe_environment(repo, models_cli, models_dir=None, bline_home=None):
    """Step 1: Safe, read-only scan of GPUs, RAM, disk, OS/WSL2, engine build, Docker, and PCIe topology."""
    try:
        lib = models_cli.load_lib()
    except SystemExit as exc:
        raise WizardError("cannot load bline_models_lib.py (exit %s)" % exc.code, 2)

    hermetic_sysfs = bool(os.environ.get("BLINE_SYSFS"))
    sysfs = os.environ.get("BLINE_SYSFS") or "/sys"
    meminfo = os.environ.get("BLINE_MEMINFO") or "/proc/meminfo"
    os_release_path = os.environ.get("BLINE_OS_RELEASE") or "/etc/os-release"
    bline_home = os.path.abspath(os.path.expanduser(
        bline_home or os.environ.get("BLINE_HOME") or "~/.local/share/bline"
    ))
    models_root = os.path.abspath(os.path.expanduser(
        models_dir or os.environ.get("MODELS_DIR") or os.environ.get("XEN_MODELS_DIR") or "~/models"
    ))

    snapshot = _refresh_wizard_snapshot(models_cli, lib, models_root, sysfs, meminfo, bline_home)
    hw = snapshot["hardware"]
    cards = list(hw.get("cards") or [])
    ram_total = int(hw.get("ram_total_gib", 0) or 0)
    ram_avail = int(hw.get("ram_available_gib", ram_total) or 0)

    # Optional lspci fallback only when sysfs had 0 cards and not under hermetic fake sysfs
    lspci_override = os.environ.get("BLINE_LSPCI_OUT", "")
    if not cards:
        lspci_text = ""
        if lspci_override:
            lspci_text = _read_text(lspci_override) if os.path.isfile(lspci_override) else lspci_override
        elif not hermetic_sysfs and shutil.which("lspci"):
            try:
                r_pci = subprocess.run(["lspci", "-Dnn"], capture_output=True, text=True, timeout=3)
                if r_pci.returncode == 0:
                    lspci_text = r_pci.stdout
            except (OSError, subprocess.TimeoutExpired):
                lspci_text = ""
        fallback_cards = _lspci_fallback_cards(lspci_text, ram_total)
        if fallback_cards:
            snapshot = _refresh_wizard_snapshot(
                models_cli, lib, models_root, sysfs, meminfo, bline_home, cards_override=fallback_cards
            )
            hw = snapshot["hardware"]
            cards = list(hw.get("cards") or [])

    is_igpu = any(isinstance(c, dict) and bool(c.get("integrated")) for c in cards)
    igpu_info = next((c for c in cards if isinstance(c, dict) and c.get("integrated")), None)

    # OS & WSL2 detection (matching bline-doctor.py and scripts/docker.sh)
    os_kv = _parse_os_release(os_release_path)
    os_id = (os_kv.get("ID") or "").lower()
    os_version = os_kv.get("VERSION_ID") or ""
    os_pretty = os_kv.get("PRETTY_NAME") or (("%s %s" % (os_id, os_version)).strip() or "Linux")
    kernel = os.environ.get("BLINE_KERNEL") or platform.release()

    wsl_root = os.environ.get("BLINE_WSL_ROOT", "")
    xen_wsl_env = os.environ.get("XEN_WSL", "").strip().lower()
    if xen_wsl_env in ("1", "on", "true", "yes"):
        is_wsl2 = True
    elif xen_wsl_env in ("0", "off", "false", "no"):
        is_wsl2 = False
    elif wsl_root:
        dxg = os.path.exists(os.path.join(wsl_root, "dev", "dxg"))
        pver = _read_text(os.path.join(wsl_root, "proc", "version")).lower()
        xe_mod = os.path.exists(os.path.join(wsl_root, "sys", "module", "xe"))
        is_wsl2 = bool(dxg and ("microsoft" in pver or "wsl" in pver or not xe_mod))
    elif hermetic_sysfs:
        is_wsl2 = False
    else:
        dxg = os.path.exists("/dev/dxg")
        pver = _read_text("/proc/version").lower()
        xe_mod = os.path.exists("/sys/module/xe")
        is_wsl2 = bool(dxg and ("microsoft" in pver or "wsl" in pver or not xe_mod))

    # Build, NEO 26.44 AOT, & Docker checks
    build_dir = os.path.abspath(os.environ.get("BLINE_BUILD") or os.path.join(repo, "build"))
    bline_srv = os.path.join(build_dir, "bline-server")
    xen_srv = os.path.join(build_dir, "xenithium-server")
    engine_bin = bline_srv if (os.path.isfile(bline_srv) and os.access(bline_srv, os.X_OK)) else (
        xen_srv if (os.path.isfile(xen_srv) and os.access(xen_srv, os.X_OK)) else ""
    )
    engine_built = bool(engine_bin)

    neo_dir = os.path.abspath(os.path.expanduser(os.environ.get("NEO_DIR") or "~/neo-26.44.40734.8"))
    neo_ocloc = os.path.join(neo_dir, "root", "usr", "bin", "ocloc-26.44.1")
    neo_ready = bool(os.path.isfile(neo_ocloc) and os.access(neo_ocloc, os.X_OK))

    docker_override = os.environ.get("BLINE_DOCKER_BIN", "").strip()
    if docker_override.lower() == "none":
        docker_bin = ""
    elif docker_override:
        docker_bin = docker_override if os.path.exists(docker_override) else (shutil.which(docker_override) or "")
    else:
        docker_bin = shutil.which("docker") or ""
    docker_installed = bool(docker_bin)

    pcie_topo = _probe_pcie_topology(repo, sysfs, cards, hermetic_sysfs)

    if is_wsl2:
        rec_runtime = "docker"
        rec_runtime_reason = (
            "Windows 11 WSL2 (/dev/dxg) detected -> prebuilt Docker (%s + compose.wsl.yaml; see docs/wsl.md)"
            % GHCR_IMAGE
        )
    elif os_id == "ubuntu" and os_version.startswith("24.04"):
        rec_runtime = "docker"
        rec_runtime_reason = (
            "Ubuntu 24.04 detected -> prebuilt GHCR Docker (%s) avoids glibc 2.39 / host oneAPI conflicts"
            % GHCR_IMAGE
        )
    elif os_id and not (os_id == "ubuntu" and os_version >= "26.04") and not engine_built:
        rec_runtime = "docker"
        rec_runtime_reason = (
            "%s detected -> prebuilt GHCR Docker (%s) requires zero compiling or host oneAPI packages"
            % (os_pretty, GHCR_IMAGE)
        )
    else:
        rec_runtime = "native"
        if engine_built:
            rec_runtime_reason = "Native bare-metal (%s already built — ready immediately)" % os.path.relpath(engine_bin, repo)
        else:
            rec_runtime_reason = "Ubuntu 26.04+ native bare-metal (max speed via scripts/b70/build.sh or scripts/install.sh)"

    usable_igpu_gib = int(igpu_info.get("card_vram_gib", max(ram_total - 8, 8))) if is_igpu and igpu_info else 0
    env_wsl_key = os.environ.get("BLINE_WSL_GPU", "").strip().lower()
    preset_wsl_gpu = (
        env_wsl_key
        if (env_wsl_key in WSL_CARD_PRESETS and any(c.get("addr") == "wsl2:dxg0" for c in cards))
        else None
    )

    return {
        "repo": repo,
        "sysfs": sysfs,
        "meminfo": meminfo,
        "bline_home": bline_home,
        "models_root": models_root,
        "models_cli": models_cli,
        "lib": lib,
        "snapshot": snapshot,
        "hardware": hw,
        "cards": cards,
        "card_count": len(cards),
        "total_vram_gib": sum(int(c.get("card_vram_gib", c.get("vram_gib", 0)) or 0) for c in cards),
        "min_card_vram_gib": min([int(c.get("card_vram_gib", c.get("vram_gib", 0)) or 0) for c in cards] or [0]),
        "is_igpu": is_igpu,
        "igpu": igpu_info,
        "usable_igpu_gib": usable_igpu_gib,
        "ram_total_gib": ram_total,
        "ram_available_gib": ram_avail,
        "disk_free_gib": int(hw.get("disk_free_gib", 0) or 0),
        "os_id": os_id,
        "os_version": os_version,
        "os_pretty": os_pretty,
        "kernel": kernel,
        "is_wsl2": is_wsl2,
        "wsl_gpu": preset_wsl_gpu,
        "engine_built": engine_built,
        "engine_bin": engine_bin,
        "neo_ready": neo_ready,
        "docker_installed": docker_installed,
        "docker_bin": docker_bin,
        "pcie_topo": pcie_topo,
        "recommended_runtime": rec_runtime,
        "recommended_runtime_reason": rec_runtime_reason,
    }


def apply_wsl_assumed_card(env_info, card_key):
    """Populate a virtual GPU entry on WSL2 hosts where /sys/bus/pci/devices does not list Windows PCI IDs."""
    key = str(card_key or "b70").strip().lower()
    if key not in WSL_CARD_PRESETS:
        raise WizardError("unknown wsl_gpu %r (choose from: %s)" % (card_key, ", ".join(WSL_CARD_PRESETS)), 2)
    pci, model_name, vram = WSL_CARD_PRESETS[key]
    card = {
        "addr": "wsl2:dxg0",
        "pci": pci,
        "model": model_name,
        "card_vram_gib": vram,
        "vram_gib": vram,
        "driver": "dxg",
    }
    snapshot = _refresh_wizard_snapshot(
        env_info["models_cli"],
        env_info["lib"],
        env_info["models_root"],
        env_info["sysfs"],
        env_info["meminfo"],
        env_info["bline_home"],
        cards_override=[card],
    )
    env_info["snapshot"] = snapshot
    env_info["hardware"] = snapshot["hardware"]
    env_info["cards"] = [card]
    env_info["card_count"] = 1
    env_info["total_vram_gib"] = vram
    env_info["min_card_vram_gib"] = vram
    env_info["wsl_gpu"] = key


def format_gpu_summary(env_info):
    if env_info["is_igpu"] and env_info["igpu"]:
        return "Intel %s  [~%d GiB unified LPDDR5 budget]" % (
            env_info["igpu"]["model"],
            env_info["usable_igpu_gib"],
        )
    if env_info["cards"]:
        counts = {}
        order = []
        for c in env_info["cards"]:
            name = "%s (%d GB)" % (c.get("model", "Intel Arc GPU"), int(c.get("card_vram_gib", 0) or 0))
            if name not in counts:
                counts[name] = 1
                order.append(name)
            else:
                counts[name] += 1
        parts = ["%dx %s" % (counts[n], n) for n in order]
        return "%s  [%d GiB total VRAM]" % (", ".join(parts), env_info["total_vram_gib"])
    if env_info["is_wsl2"]:
        return "Windows 11 WSL2 DirectX GPU (/dev/dxg — select your Arc card model below)"
    return "No Intel Arc GPU detected in sysfs (preview / dry-run mode available)"


def render_hardware_box(env_info, style):
    os_line = "%s (kernel %s)%s" % (
        env_info["os_pretty"],
        env_info["kernel"],
        " [Windows 11 WSL2 /dev/dxg]" if env_info["is_wsl2"] else "",
    )
    ram_line = "%d GiB available / %d GiB total" % (env_info["ram_available_gib"], env_info["ram_total_gib"])
    disk_line = "%d GiB free at %s" % (env_info["disk_free_gib"], env_info["models_root"])
    engine_line = (
        "Ready (%s)" % os.path.relpath(env_info["engine_bin"], env_info["repo"])
        if env_info["engine_built"]
        else "Not compiled yet (prebuilt Docker or scripts/b70/build.sh)"
    )
    docker_line = "Installed (%s)" % env_info["docker_bin"] if env_info["docker_installed"] else "Not found on PATH"
    rows = [
        ("GPUs", format_gpu_summary(env_info)),
        ("PCIe Topology", env_info["pcie_topo"]["summary"]),
        ("Host RAM", ram_line),
        ("Models Disk", disk_line),
        ("OS & Kernel", os_line),
        ("Native Engine", engine_line),
        ("Docker", docker_line),
        ("Best Runtime", env_info["recommended_runtime_reason"]),
    ]
    return style.box("Step 1/3 — Hardware & Environment Scan", rows)


def quant_tradeoff_sentence(tier_or_entry):
    """Use the catalog's own plain-English tier summary first, with a 1-sentence fallback."""
    cat_sum = str(tier_or_entry.get("summary") or "").strip()
    if cat_sum:
        return cat_sum
    sub = str(tier_or_entry.get("subfolder") or tier_or_entry.get("id") or "").lower()
    label = str(tier_or_entry.get("label") or tier_or_entry.get("variant") or "").lower()
    text = sub + " " + label
    if "iq2xxs" in text or "iq2_xxs" in text:
        return "Compact ~2.2-bit importance-weighted mix: fits 48 GB dual cards or 1x 32 GB card + 64 GB RAM with strong coding/math accuracy."
    if "iq2_xs" in text or "iq2xs" in text:
        return "Ultra-compact ~2.4-bit mix: maximizes free VRAM for 128K long-context memory and speculative drafting on 12 GB cards."
    if "iq2s" in text or "iq2_s" in text:
        return "Balanced ~2.6-bit importance-weighted mix: fits 100% inside GPU VRAM with zero slow host-RAM spill."
    if "iq3s" in text or "iq3_s" in text:
        return "High-fidelity ~3.4-bit importance-weighted quant: preserves 95%+ top-token match while staying 100% GPU-resident."
    if "q8_0" in text or "int8" in text or "8-bit" in text:
        return "Near-lossless 8-bit precision: virtually identical to unquantized weights, using more VRAM and memory bandwidth."
    if "bf16" in text or "from-source" in text:
        return "Full 16-bit original weights downloaded and quantized locally on your CPU (~190 GiB temporary disk space)."
    return "4-bit precision: the sweet spot of near-original accuracy, fast XMX matrix speed, and roomy conversation context."


def resolve_arch_kv(arch, tier_kv, chosen_family):
    """Map a KV cache family choice ('int4' / 'int8' / 'bf16') to the exact --kv / XEN_KV token accepted by C++ serve.cpp."""
    a = str(arch or "").strip().lower()
    tkv = str(tier_kv or "").strip().lower()
    fam = str(chosen_family or "int4").strip().lower()
    if a in ("qwen38", "qwen35"):
        if fam in ("int4", "int8-v4"):
            return "int8-v4"
        return "bf16" if fam == "bf16" else "int8"
    if a in ("llama", "flint"):
        return "bf16" if fam == "bf16" else "int8"
    if a in ("ds41", "deepseek41"):
        return "nvfp4" if fam in ("int4", "nvfp4") else "bf16"
    if a == "hy41" or tkv == "int4-swa8":
        if fam in ("int4", "int4-swa8"):
            return "int4-swa8"
        return "bf16" if fam == "bf16" else "int8"
    if fam.startswith("int4"):
        return "int4"
    return "bf16" if fam == "bf16" else "int8"


def compatible_tiers_for_payload(model_payload, env_info):
    """Return viable GPU tiers for `model_payload` using bline-models.py's own tier evaluator."""
    models_cli = env_info["models_cli"]
    hw = env_info["hardware"]
    fit = model_payload.get("fit") or {}
    status = fit.get("status")

    if model_payload.get("install_mode") == "unified_hf":
        if status == "does-not-fit" and env_info["cards"]:
            return []
        raw_tiers = model_payload.get("tiers") or []
        if not env_info["cards"]:
            # Preview mode on a host with 0 GPUs: show top tier for dry-run inspection
            if raw_tiers:
                tc = dict(raw_tiers[0])
                tc["recommended_tp"] = 1
                return [tc]
            return []
        out = []
        rec_id = model_payload.get("recommended_tier_id")
        for t in raw_tiers:
            req_key = t.get("id") or t["subfolder"]
            try:
                matched_t, viable_tp, _reason = models_cli.select_unified_tier(model_payload, hw, requested=req_key)
            except SystemExit:
                continue
            if matched_t and viable_tp and matched_t.get("id") == t.get("id"):
                tc = dict(t)
                tc["recommended_tp"] = int(viable_tp)
                out.append(tc)
        # Ensure catalog's auto-selected tier sits at index 0
        if rec_id:
            out.sort(key=lambda x: (0 if x.get("id") == rec_id else 1))
        return out

    # Non-unified catalog entry (bline_install_sh, ds41_iq, upstream_download)
    if status == "does-not-fit" and env_info["cards"]:
        return []
    tp_val = int(fit.get("recommended_tp") or 1)
    default_ctx = 40960 if env_info["is_igpu"] else (131072 if env_info["min_card_vram_gib"] <= 24 else 262144)
    default_kv = resolve_arch_kv(model_payload.get("arch"), None, "int4")
    return [{
        "id": model_payload["id"],
        "subfolder": model_payload.get("local_dir_name") or model_payload["id"],
        "label": model_payload.get("variant") or model_payload.get("name"),
        "summary": model_payload.get("summary") or "",
        "download_gib": model_payload.get("download_gib", 0),
        "disk_need_gib": model_payload.get("disk_need_gib", 0),
        "kv": default_kv,
        "context": default_ctx,
        "recommended_tp": tp_val,
    }]


def score_candidate(model_payload, env_info, goal, catalog_rec_id):
    """Rank compatible catalog payloads for the detected hardware and user's goal."""
    mid = model_payload.get("id", "")
    min_vram = env_info["min_card_vram_gib"]
    n_cards = env_info["card_count"]
    ram_gib = env_info["ram_total_gib"]
    is_igpu = env_info["is_igpu"]
    flagship_bonus = 6 if model_payload.get("flagship") else 0
    cat_rec_bonus = 5 if mid == catalog_rec_id else 0
    has_vision = (
        any(a.get("slot") in ("vision", "vision-bridge") for a in (model_payload.get("addons") or []))
        or mid in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "qwen38-flash-next-w4a16")
    )

    if is_igpu:
        base = {
            "hy41-flash": 98,
            "cascade3": 91,
            "bline-mini": 89,
            "qwen4-35b-a3b-int4": 87,
            "dory2": 80,
        }.get(mid, 50)
        if goal == "speed" and mid in ("cascade3", "bline-mini", "qwen4-35b-a3b-int4", "dory2"):
            base += 12
        return base + flagship_bonus + cat_rec_bonus

    if 0 < min_vram <= 16:
        small = {
            "bline-mini": 96,
            "cascade3": 94,
            "hy41-flash": 89,
            "muse-glimmer": 86,
            "dory2": 82,
        }.get(mid, 45)
        if goal == "speed" and mid in ("cascade3", "dory2"):
            small += 10
        if goal == "accuracy" and mid == "hy41-flash" and ram_gib >= 48:
            small += 12
        if goal == "vision" and not has_vision:
            small -= 25
        return small + flagship_bonus

    if goal == "speed":
        spd = {
            "qwen4-35b-a3b-int4": 99,
            "flint-int4": 92,
            "cascade3": 90,
            "hy41-flash": 88,
            "bline-mini": 86,
            "muse-glimmer": 84,
            "dory2": 80,
        }.get(mid, 50)
        return spd + cat_rec_bonus

    if goal == "vision":
        vis = {
            "hy41-flash": 98,
            "qwen4-35b-a3b-int4": 92,
            "muse-glimmer": 90,
            "nemochonk": 88,
            "bline-mini": 86,
        }.get(mid, 45)
        return vis + (15 if has_vision else -25)

    pro = {
        "hy41-flash": 98,
        "qwen4-35b-a3b-int4": 93,
        "nemochonk": 90 if n_cards >= 2 else 60,
        "qwen38-flash-next-w4a16": 89 if n_cards >= 4 else 75,
        "muse-glimmer": 87,
        "cascade3": 85,
        "bline-mini": 83,
        "qwen4-35b-a3b-int8": 80,
        "deepseek41-flash-1214-iq": 95 if (n_cards >= 4 and ram_gib >= 206 and goal == "accuracy") else 68,
        "dory2": 72,
    }.get(mid, 50)
    if n_cards == 1 and min_vram == 24 and ram_gib < 48 and mid == "hy41-flash":
        pro -= 20
    return pro + flagship_bonus


def build_candidates(env_info, goal):
    """Return sorted list of (model_payload, compatible_tiers, score) from build_wizard_catalog()."""
    snapshot = env_info["snapshot"]
    cat_rec = snapshot.get("recommended_model_id")
    candidates = []
    for pl in snapshot.get("models") or []:
        tiers = compatible_tiers_for_payload(pl, env_info)
        if tiers:
            sc = score_candidate(pl, env_info, goal, cat_rec)
            candidates.append((pl, tiers, sc))
    candidates.sort(key=lambda item: (-item[2], item[0].get("id", "")))
    return candidates


class Interviewer:
    """Handles interactive TTY prompts, scripted `--answers` dicts, and `--yes` smart defaults."""

    def __init__(self, style, answers=None, assume_yes=False, interactive=False):
        self.style = style
        self.answers = dict(answers or {})
        self.assume_yes = bool(assume_yes)
        self.interactive = bool(interactive)

    def _read_line(self, prompt_text):
        try:
            return input(prompt_text)
        except KeyboardInterrupt:
            raise WizardCancelled("\nSetup cancelled (Ctrl-C) — nothing was changed.", 130)
        except EOFError:
            raise WizardCancelled("\nSetup cancelled (EOF) — nothing was changed.", 130)

    def choose(self, key, title, explanation, options, default_value):
        valid_map = {str(val).lower(): val for val, _lbl, _det in options}
        if key in self.answers and self.answers[key] is not None:
            raw_ans = self.answers[key]
            raw_str = ("on" if raw_ans else "off") if isinstance(raw_ans, bool) else str(raw_ans).strip()
            if raw_str.lower() in valid_map:
                return valid_map[raw_str.lower()]
            if raw_str.isdigit() and 1 <= int(raw_str) <= len(options):
                return options[int(raw_str) - 1][0]
            for val, lbl, _det in options:
                if raw_str.lower() == str(lbl).lower():
                    return val
            raise WizardError(
                "invalid answer for %r: %r (valid choices: %s)"
                % (key, raw_ans, ", ".join(str(v) for v, _, _ in options)),
                2,
            )

        if self.assume_yes or not self.interactive:
            return default_value

        print()
        print(self.style.bold(title))
        if explanation:
            for line in explanation.splitlines():
                print("  " + self.style.dim(line))
        default_idx = 1
        for idx, (val, lbl, det) in enumerate(options, 1):
            is_def = (val == default_value)
            if is_def:
                default_idx = idx
            badge = (" " + self.style.green("[recommended]")) if is_def else ""
            print("  %s) %s%s" % (self.style.cyan(str(idx)), self.style.bold(lbl), badge))
            if det:
                for dline in str(det).splitlines():
                    print("       %s" % dline)

        for _attempt in range(MAX_PROMPT_RETRIES):
            raw = self._read_line("  Choice [Enter = %d]: " % default_idx).strip()
            if not raw:
                return default_value
            if raw.isdigit() and 1 <= int(raw) <= len(options):
                return options[int(raw) - 1][0]
            if raw.lower() in valid_map:
                return valid_map[raw.lower()]
            print("  " + self.style.yellow(
                "Please enter a number 1-%d (or press Enter for #%d)." % (len(options), default_idx)
            ))
        raise WizardError("too many invalid inputs for %s; nothing was changed" % key, 2)

    def choose_multi(self, key, title, explanation, options):
        valid_map = {str(val).lower(): val for val, _lbl, _det in options}
        if key in self.answers and self.answers[key] is not None:
            raw_ans = self.answers[key]
            items = raw_ans if isinstance(raw_ans, list) else [p.strip() for p in str(raw_ans).split(",") if p.strip()]
            if not items or any(str(x).lower() in ("none", "off", "0", "skip") for x in items):
                return []
            picked = []
            for item in items:
                s = str(item).strip().lower()
                if s in ("all", "*"):
                    return [v for v, _, _ in options]
                if s in valid_map:
                    if valid_map[s] not in picked:
                        picked.append(valid_map[s])
                elif s.isdigit() and 1 <= int(s) <= len(options):
                    val = options[int(s) - 1][0]
                    if val not in picked:
                        picked.append(val)
                else:
                    raise WizardError(
                        "invalid tool %r in %s (valid: %s, all, none)"
                        % (item, key, ", ".join(str(v) for v, _, _ in options)),
                        2,
                    )
            return picked

        if self.assume_yes or not self.interactive:
            return []

        print()
        print(self.style.bold(title))
        if explanation:
            for line in explanation.splitlines():
                print("  " + self.style.dim(line))
        for idx, (_val, lbl, det) in enumerate(options, 1):
            print("  %s) %s — %s" % (self.style.cyan(str(idx)), self.style.bold(lbl), det))
        print("  %s) %s" % (self.style.cyan("0"), "Skip for now (you can run `scripts/bline-ctl.sh connect` anytime)"))

        for _attempt in range(MAX_PROMPT_RETRIES):
            raw = self._read_line("  Select tools (comma-separated numbers/names, 'all', or Enter to skip): ").strip()
            if not raw or raw.lower() in ("0", "none", "skip", "no", "n"):
                return []
            if raw.lower() == "all":
                return [v for v, _, _ in options]
            tokens = [t.strip() for t in raw.split(",") if t.strip()]
            picked = []
            bad = False
            for tok in tokens:
                if tok.isdigit() and 1 <= int(tok) <= len(options):
                    val = options[int(tok) - 1][0]
                elif tok.lower() in valid_map:
                    val = valid_map[tok.lower()]
                else:
                    bad = True
                    break
                if val not in picked:
                    picked.append(val)
            if not bad:
                return picked
            print("  " + self.style.yellow(
                "Please enter valid numbers 1-%d separated by commas, 'all', or Enter to skip." % len(options)
            ))
        raise WizardError("too many invalid inputs for %s; nothing was changed" % key, 2)


def run_interview(env_info, interviewer, style):
    """Step 2: Guided Plain-English Setup Interview backed by build_wizard_catalog() & group_addons_by_slot()."""
    models_cli = env_info["models_cli"]
    if interviewer.interactive:
        print()
        print(style.cyan("Step 2/3 — Plain-English Setup Interview (press Enter at any step for the recommended choice)"))

    if env_info["is_wsl2"] and not env_info["cards"] and not env_info["is_igpu"]:
        wsl_opts = [
            ("b70", "Intel Arc Pro B70 (32 GB)", "Workstation 32 GB card"),
            ("b65", "Intel Arc Pro B65 (32 GB)", "Workstation 32 GB card"),
            ("b60", "Intel Arc Pro B60 (24 GB)", "Workstation 24 GB card"),
            ("b50", "Intel Arc Pro B50 (16 GB)", "Compact workstation 16 GB card"),
            ("b580", "Intel Arc B580 (12 GB)", "Desktop 12 GB card"),
            ("b570", "Intel Arc B570 (10 GB)", "Desktop 10 GB card"),
        ]
        chosen_wsl_gpu = interviewer.choose(
            "wsl_gpu",
            "0. Which Intel Arc GPU is installed in your Windows 11 PC?",
            "WSL2 shares your GPU through /dev/dxg without exposing raw PCI IDs inside Linux.",
            wsl_opts,
            "b70",
        )
        apply_wsl_assumed_card(env_info, chosen_wsl_gpu)

    hw = env_info["hardware"]

    # 1. Primary Use-Case Goal
    goal = interviewer.choose(
        "goal",
        "1. What do you want to use B-Line for first?",
        "Every model serves the full local OpenAI & Anthropic APIs — this tunes your recommended default.",
        [(k, lbl, desc) for k, lbl, desc in GOALS],
        "coding",
    )

    candidates = build_candidates(env_info, goal)
    if not candidates:
        raise WizardError("no compatible models found in catalog for this configuration", 1)

    all_by_id = {m["id"]: m for m in (env_info["snapshot"].get("models") or [])}
    explicit_model_id = interviewer.answers.get("model")
    if explicit_model_id:
        if explicit_model_id not in all_by_id:
            raise WizardError(
                "unknown model %r in answers (valid catalog ids: %s)"
                % (explicit_model_id, ", ".join(sorted(all_by_id))),
                2,
            )
        if not any(e["id"] == explicit_model_id for e, _, _ in candidates):
            raise WizardError(
                "model %r does not fit the detected hardware (%s)" % (explicit_model_id, format_gpu_summary(env_info)),
                1,
            )

    # 2. Model Selection
    shown_candidates = candidates if goal == "browse" else candidates[:6]
    if explicit_model_id and not any(e["id"] == explicit_model_id for e, _, _ in shown_candidates):
        for item in candidates:
            if item[0]["id"] == explicit_model_id:
                shown_candidates.append(item)
                break

    model_opts = []
    for entry, tiers, _sc in shown_candidates:
        top_t = tiers[0]
        dl_g = top_t.get("download_gib", entry.get("download_gib", "?"))
        tp_v = top_t.get("recommended_tp", 1)
        best_for = entry.get("best_for") or entry.get("variant") or ""
        det = "%s · ~%s GiB weights · %d GPU%s%s" % (
            top_t.get("subfolder") or entry["id"],
            dl_g,
            tp_v,
            "" if tp_v == 1 else "s",
            ("\n" + best_for) if best_for else "",
        )
        flag_badge = " [Flagship]" if entry.get("flagship") else ""
        model_opts.append((entry["id"], "%s (%s)%s" % (entry.get("name", entry["id"]), entry["id"], flag_badge), det))

    chosen_model_id = interviewer.choose(
        "model",
        "2. Pick your AI model (from B-Line's verified model catalog):",
        "Models are filtered automatically for your detected GPUs and host RAM.",
        model_opts,
        shown_candidates[0][0]["id"],
    )
    chosen_entry, chosen_tiers, _ = next(item for item in candidates if item[0]["id"] == chosen_model_id)
    is_unified = chosen_entry.get("install_mode") == "unified_hf"

    # 3. Quant Tier Selection
    if len(chosen_tiers) > 1 or ("tier" in interviewer.answers):
        tier_opts = []
        seen_vals = set()
        for t in chosen_tiers:
            val_key = t["subfolder"] if t["subfolder"] not in seen_vals else t["id"]
            seen_vals.add(val_key)
            tradeoff = quant_tradeoff_sentence(t)
            lbl = "%s (~%s GiB, TP=%d)" % (t["subfolder"], t.get("download_gib", "?"), t.get("recommended_tp", 1))
            tier_opts.append((val_key, lbl, "%s\n%s" % (t.get("label", ""), tradeoff)))
        raw_t_ans = str(interviewer.answers.get("tier", "")).strip()
        if raw_t_ans.lower() == "auto":
            chosen_tier = chosen_tiers[0]
        else:
            # Allow matching by tier id or alias when passed in --answers
            if raw_t_ans and is_unified and callable(getattr(models_cli, "select_unified_tier", None)):
                try:
                    matched_t, matched_tp, t_err = models_cli.select_unified_tier(chosen_entry, hw, raw_t_ans)
                except SystemExit:
                    raise WizardError("unknown tier %r for %s" % (raw_t_ans, chosen_model_id), 2)
                if not matched_t or not matched_tp:
                    raise WizardError(t_err or ("tier %r does not fit this hardware" % raw_t_ans), 1)
                tc = dict(matched_t)
                tc["recommended_tp"] = matched_tp
                chosen_tier = tc
            else:
                picked_tier_key = interviewer.choose(
                    "tier",
                    "3. Choose your quantization pack (speed vs quality tradeoff):",
                    "Higher-bit packs preserve slightly more nuance; compact importance-weighted (IQ) packs run faster in pure VRAM.",
                    tier_opts,
                    tier_opts[0][0],
                )
                chosen_tier = next(
                    (t for t in chosen_tiers if picked_tier_key in (t["subfolder"], t["id"])),
                    chosen_tiers[0],
                )
    else:
        chosen_tier = chosen_tiers[0]

    tp = int(chosen_tier.get("recommended_tp") or 1)

    # 4. Runtime Mode (Prebuilt Docker vs Native Bare-Metal Build)
    runtime_opts = [
        (
            "docker",
            "Prebuilt Docker Container (%s)" % GHCR_IMAGE,
            "Zero compiling and zero host oneAPI install — pulls a ready-to-run image (best for Ubuntu 24.04 & WSL2).",
        ),
        (
            "native",
            "Native Bare-Metal Build (build/bline-server)",
            "Runs directly on Linux with Intel oneAPI 2026.2+ for maximum bare-metal performance.",
        ),
    ]
    chosen_runtime = interviewer.choose(
        "runtime",
        "4. How should B-Line run the inference engine?",
        "Recommended for this machine: %s" % env_info["recommended_runtime_reason"],
        runtime_opts,
        env_info["recommended_runtime"],
    )

    # Slot-grouped add-ons & hardware-aware defaults from scripts/bline-models.py
    slot_groups = (
        {g["slot"]: g["addons"] for g in models_cli.group_addons_by_slot(chosen_entry)}
        if (is_unified and callable(getattr(models_cli, "group_addons_by_slot", None)))
        else {}
    )
    rec_addon_ids = set(
        models_cli.recommended_addons_for(chosen_entry, hw)
        if (is_unified and callable(getattr(models_cli, "recommended_addons_for", None)))
        else (chosen_entry.get("recommended_addons") or [])
    )
    selected_addon_ids = []

    # 5. Speculative Drafter (slot == "drafter" or non-unified drafter)
    drafter_addons = slot_groups.get("drafter") or []
    if is_unified and drafter_addons:
        rec_draft_addon = next((a for a in drafter_addons if a["id"] in rec_addon_ids), drafter_addons[0])
        draft_opts = []
        for a in drafter_addons:
            asum = a.get("summary") or "100% lossless 1.5–2.5x speed boost with identical answers."
            draft_opts.append((
                a["id"],
                "ON — %s (~%s GiB)" % (a["subfolder"], a.get("download_gib", "?")),
                asum,
            ))
        draft_opts.append(("off", "OFF — Plain decode only", "Uses 0 extra VRAM; only preferred for 8+ heavy concurrent streams."))

        if "drafter" in interviewer.answers:
            raw_d = interviewer.answers["drafter"]
            s_d = ("on" if raw_d else "off") if isinstance(raw_d, bool) else str(raw_d).strip()
            if s_d.lower() in ("on", "true", "1", "yes"):
                interviewer.answers["drafter"] = rec_draft_addon["id"]
            else:
                for a in drafter_addons:
                    if s_d.lower() in (a["id"].lower(), a["subfolder"].lower()):
                        interviewer.answers["drafter"] = a["id"]
                        break

        picked_d_id = interviewer.choose(
            "drafter",
            "5. Enable Speculative Drafter?",
            "A helper network predicts several tokens ahead and verifies them in one GPU pass — 100% lossless 1.5–2.5x speed boost with identical answers.",
            draft_opts,
            rec_draft_addon["id"],
        )
        if picked_d_id != "off":
            selected_addon_ids.append(picked_d_id)
            picked_d_obj = next(a for a in drafter_addons if a["id"] == picked_d_id)
            drafter_state = {"enabled": True, "name": picked_d_obj["subfolder"], "download_gib": float(picked_d_obj.get("download_gib", 0) or 0), "vram_gib": 0.5}
        else:
            drafter_state = {"enabled": False, "name": "off", "download_gib": 0.0, "vram_gib": 0.0}
    elif chosen_model_id == "dory2":
        picked_d = interviewer.choose(
            "drafter",
            "5. Enable Self-Speculative Loop Drafter (0 extra weights)?",
            "Uses Dory2's own recurrent loop to draft ahead — 100% lossless 1.5–2.5x speed boost with identical answers.",
            [
                ("on", "ON — Loop Draft (--dory-loop-draft 1, 0.0 GiB)", "Lossless speedup with zero extra download."),
                ("off", "OFF — Plain decode", "Standard token-by-token generation."),
            ],
            "on",
        )
        drafter_state = {"enabled": picked_d == "on", "name": "loop_draft" if picked_d == "on" else "off", "download_gib": 0.0, "vram_gib": 0.0}
    elif chosen_entry.get("drafter_repo") or chosen_entry.get("drafter_local_name"):
        dname = chosen_entry.get("drafter_local_name") or (chosen_entry.get("drafter_repo") or "").rsplit("/", 1)[-1]
        picked_d = interviewer.choose(
            "drafter",
            "5. Enable Speculative Drafter (%s)?" % dname,
            "Predicts tokens ahead and verifies them in parallel — 100% lossless 1.5–2.5x speed boost with identical answers.",
            [
                ("on", "ON — %s (~1.0 GiB)" % dname, "100% lossless 1.5–2.5x speed boost with identical answers."),
                ("off", "OFF — Direct decode only", "Skips the drafter download and uses 0 extra VRAM."),
            ],
            "on",
        )
        drafter_state = {"enabled": picked_d == "on", "name": dname if picked_d == "on" else "off", "download_gib": 1.0 if picked_d == "on" else 0.0, "vram_gib": 0.6 if picked_d == "on" else 0.0}
    else:
        drafter_state = {"enabled": False, "name": "off", "download_gib": 0.0, "vram_gib": 0.0}

    # 6. Engram Memory Table (slot == "engram")
    engram_addons = slot_groups.get("engram") or []
    engram_state = {"enabled": False, "addon_id": None, "subfolder": None, "backend": None, "download_gib": 0.0}
    if is_unified and engram_addons:
        if chosen_model_id == "hy41-flash":
            rec_eng_addon = next((a for a in engram_addons if a["id"] in rec_addon_ids), engram_addons[0])
            ram_gib = env_info["ram_total_gib"]
            rec_backend = (
                "pread"
                if (env_info["is_igpu"] or ram_gib <= 64 or (env_info["card_count"] == 1 and ram_gib < 128))
                else "mmap"
            )
            nf4_a = next((a for a in engram_addons if "nf4" in a["id"] or "nf4" in a["subfolder"].lower()), engram_addons[-1])
            fp8_a = next((a for a in engram_addons if a["id"] == "engram" or "fp8" in a["subfolder"].lower()), engram_addons[0])
            eng_opts = [
                (
                    "%s:pread" % nf4_a["id"],
                    "%s (%.1f GiB) + NVMe pread" % (nf4_a["subfolder"], float(nf4_a.get("download_gib", 33.2))),
                    "4-bit compressed table read directly from SSD (0 GPU VRAM, ~256 MiB RAM cache) — ideal for <= 64 GB RAM & iGPUs.",
                ),
                (
                    "%s:pread" % fp8_a["id"],
                    "%s (%.1f GiB) + NVMe pread" % (fp8_a["subfolder"], float(fp8_a.get("download_gib", 61.5))),
                    "Full 8-bit bit-exact table read directly from SSD (0 GPU VRAM, minimal RAM).",
                ),
                (
                    "%s:mmap" % fp8_a["id"],
                    "%s (%.1f GiB) + Host-RAM mmap" % (fp8_a["subfolder"], float(fp8_a.get("download_gib", 61.5))),
                    "Full 8-bit bit-exact table mapped in spare system RAM (0 GPU VRAM, <1 ms lookups) — best for >= 128 GB RAM.",
                ),
                (
                    "%s:mmap" % nf4_a["id"],
                    "%s (%.1f GiB) + Host-RAM mmap" % (nf4_a["subfolder"], float(nf4_a.get("download_gib", 33.2))),
                    "4-bit compressed table mapped in system RAM (0 GPU VRAM) — fast RAM lookups on 96+ GB hosts.",
                ),
            ]
            default_combo = "%s:%s" % (rec_eng_addon["id"], rec_backend)
            if "engram" in interviewer.answers:
                raw_e = str(interviewer.answers["engram"]).strip().lower()
                raw_b = str(interviewer.answers.get("engram_backend") or rec_backend).strip().lower()
                if raw_b == "auto":
                    raw_b = rec_backend
                if raw_b not in ("pread", "mmap"):
                    raise WizardError("invalid engram_backend %r (choose pread or mmap)" % raw_b, 2)
                if raw_e in ("auto", "on", "true", "yes"):
                    interviewer.answers["engram_combo"] = "%s:%s" % (rec_eng_addon["id"], raw_b)
                elif raw_e in ("nf4", "engram-nf4", "engram-nf4-g32"):
                    interviewer.answers["engram_combo"] = "%s:%s" % (nf4_a["id"], raw_b)
                elif raw_e in ("fp8", "engram", "engram-fp8"):
                    interviewer.answers["engram_combo"] = "%s:%s" % (fp8_a["id"], raw_b)
                elif raw_e.replace("-", ":", 1) in [o[0] for o in eng_opts] or raw_e in [o[0] for o in eng_opts]:
                    interviewer.answers["engram_combo"] = raw_e if ":" in raw_e else raw_e.replace("-", ":", 1)
                else:
                    raise WizardError("invalid engram answer %r (use nf4, fp8, engram-nf4, or auto)" % raw_e, 2)

            picked_combo = interviewer.choose(
                "engram_combo",
                "6. Configure Engram Knowledge Memory Table (0.00 GiB GPU VRAM):",
                "Knowledge lookup table stored in Host RAM or NVMe SSD (0 GPU VRAM). On %d GiB RAM, B-Line picks %s + %s."
                % (ram_gib, rec_eng_addon["subfolder"], rec_backend),
                eng_opts,
                default_combo,
            )
            aid, be = picked_combo.split(":", 1)
            aobj = next(a for a in engram_addons if a["id"] == aid)
            selected_addon_ids.append(aid)
            engram_state = {
                "enabled": True,
                "addon_id": aid,
                "subfolder": aobj["subfolder"],
                "backend": be,
                "download_gib": float(aobj.get("download_gib", 0) or 0),
            }
        else:
            graft_a = engram_addons[0]
            default_eg = "on" if (graft_a["id"] in rec_addon_ids and env_info["snapshot"].get("engram_tables_dir")) else "off"
            if "engram" in interviewer.answers:
                raw_e = str(interviewer.answers["engram"]).strip().lower()
                if raw_e in ("true", "1", "yes", graft_a["id"].lower(), graft_a["subfolder"].lower()):
                    interviewer.answers["engram"] = "on"
                elif raw_e in ("false", "0", "no", "auto", "none"):
                    interviewer.answers["engram"] = "off"
            picked_eg = interviewer.choose(
                "engram",
                "6. Enable Optional Engram Factual-Memory Graft (0 GPU VRAM)?",
                "Knowledge lookup table stored in RAM/NVMe (0 GPU VRAM; uses shared DeepSeek Layer-1 Engram tables folder).",
                [
                    ("off", "OFF — Standard model weights only", "Simplest setup (no shared 190 GiB Engram table required)."),
                    ("on", "ON — %s (+%s GiB)" % (graft_a["subfolder"], graft_a.get("download_gib", 0.1)),
                     graft_a.get("summary") or "Zero-VRAM factual lookup via --engram-graft."),
                ],
                default_eg,
            )
            if picked_eg == "on":
                selected_addon_ids.append(graft_a["id"])
                engram_state = {
                    "enabled": True,
                    "addon_id": graft_a["id"],
                    "subfolder": graft_a["subfolder"],
                    "backend": "mmap",
                    "download_gib": float(graft_a.get("download_gib", 0.1) or 0.1),
                }

    # 7. Multimodal Vision (slot in ("vision", "vision-bridge") or built-in Qwen4/3.8)
    # Note: In Docker mode, compose.yaml invokes scripts/start-server.sh (which passes --vision $XEN_VISION and relies on
    # C++ decide_vision_cpu_fallback() when VRAM is tight rather than an explicit --vision-cpu CLI flag), so explicit
    # CPU-only vision is offered only in Native mode (zero silent downgrade of an explicit user choice).
    vis_addons = (slot_groups.get("vision") or []) + (slot_groups.get("vision-bridge") or [])
    if is_unified and vis_addons:
        # Select one recommended add-on per distinct vision slot ('vision' and 'vision-bridge'), so dory2 pairs
        # DeepSeek-Vision-Q8 + Vision-Graft while hy41-flash selects only Vision-Hy41 (without legacy Vision-SigLIP2-Q8).
        picked_vis_addons = []
        for vslot in ("vision", "vision-bridge"):
            s_list = slot_groups.get(vslot) or []
            if s_list:
                picked_vis_addons.append(next((a for a in s_list if a["id"] in rec_addon_ids), s_list[0]))
        if not picked_vis_addons:
            picked_vis_addons = [vis_addons[0]]
        rec_vis_a = picked_vis_addons[0]
        vis_sub_label = " + ".join(a["subfolder"] for a in picked_vis_addons)
        vis_dl_total = round(sum(float(a.get("download_gib", 0.0) or 0.0) for a in picked_vis_addons) or 0.6, 2)

        cpu_ok = (chosen_runtime == "native") and (chosen_entry.get("arch") in ("hy41", "inkling2", "nemochonk", "muse"))
        tight_vram = (env_info["is_igpu"] or (0 < env_info["min_card_vram_gib"] <= 16) or (tp == 1 and chosen_model_id == "hy41-flash"))
        if goal == "vision":
            rec_vis_mode = "cpu" if (tight_vram and cpu_ok) else "gpu"
        elif rec_vis_a["id"] in rec_addon_ids and not tight_vram:
            rec_vis_mode = "gpu"
        elif rec_vis_a["id"] in rec_addon_ids and tight_vram and cpu_ok:
            rec_vis_mode = "cpu"
        else:
            rec_vis_mode = "off"

        vis_vram = 0.8 if chosen_entry.get("arch") == "hy41" else 0.4
        gpu_det = (
            "Fastest image reading on GPU (container auto-falls back to 0-VRAM CPU if card VRAM is full)."
            if chosen_runtime == "docker"
            else "Fastest image reading on the GPU."
        )
        vis_opts = [("gpu", "GPU Vision (~%.1f GiB VRAM, %s)" % (vis_vram, vis_sub_label), gpu_det)]
        if cpu_ok:
            vis_opts.append(("cpu", "CPU Vision (0.00 GiB GPU VRAM, %s)" % vis_sub_label, "Runs image encoder on host CPU — saves 100% of GPU VRAM."))
        vis_opts.append(("off", "Off (Text-only, 0 VRAM)", "Skips vision weights; enable anytime later."))

        chosen_vision = interviewer.choose(
            "vision",
            "7. Multimodal Image & Screenshot Vision:",
            (
                "Choose GPU (fastest, ~0.8 GiB VRAM; auto-falls back to CPU when VRAM is tight) or Off."
                if chosen_runtime == "docker"
                else "Choose GPU (fastest, ~0.8 GiB VRAM), CPU (0 VRAM), or Off."
            ),
            vis_opts,
            rec_vis_mode,
        )
        if chosen_vision in ("gpu", "cpu"):
            for va in picked_vis_addons:
                if va["id"] not in selected_addon_ids:
                    selected_addon_ids.append(va["id"])
        vision_vram = vis_vram if chosen_vision == "gpu" else 0.0
        vision_dl = vis_dl_total if chosen_vision in ("gpu", "cpu") else 0.0
    elif chosen_model_id in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "qwen4-35b-a3b-bf16", "qwen38-flash-next-w4a16"):
        rec_vis_mode = "gpu" if (goal == "vision" or env_info["total_vram_gib"] >= 64) else "off"
        chosen_vision = interviewer.choose(
            "vision",
            "7. Multimodal Image & Screenshot Vision:",
            "Built-in vision tower: GPU (~0.9 GiB VRAM) vs Off (0 VRAM).",
            [
                ("gpu", "GPU Vision (~0.9 GiB VRAM)", "Enables built-in image input."),
                ("off", "Off (Text-only, 0 VRAM)", "Reserves maximum VRAM for experts and long context."),
            ],
            rec_vis_mode,
        )
        vision_vram = 0.9 if chosen_vision == "gpu" else 0.0
        vision_dl = 0.0
    else:
        chosen_vision = "off"
        vision_vram = 0.0
        vision_dl = 0.0

    # Include any remaining recommended non-prompted utility slots (e.g. kvqsa sparse long-context adapter)
    for slot_name, s_addons in slot_groups.items():
        if slot_name in ("drafter", "engram", "vision", "vision-bridge"):
            continue
        for a in s_addons:
            if a["id"] in rec_addon_ids and a["id"] not in selected_addon_ids:
                selected_addon_ids.append(a["id"])

    # 8. KV Cache Precision & Context Length
    arch_name = str(chosen_entry.get("arch") or "").strip().lower()
    tier_kv = str(chosen_tier.get("kv") or resolve_arch_kv(arch_name, None, "int4"))
    kv_note = chosen_entry.get("kv_note") or "INT4 holds ~2x more conversation history in tiny VRAM; INT8 maximizes precision."
    if arch_name in ("llama", "flint"):
        kv_opts = [
            ("int8", "INT8 KV Cache", "Compact 8-bit KV cache (recommended for this architecture)."),
            ("bf16", "BF16 KV Cache", "Uncompressed 16-bit KV cache (~2x VRAM per token)."),
        ]
        default_kv = "int8"
    elif arch_name in ("ds41", "deepseek41"):
        if str(interviewer.answers.get("kv", "")).strip().lower() == "nvfp4":
            interviewer.answers["kv"] = "int4"
        kv_opts = [
            ("int4", "INT4 KV Cache (--kv nvfp4)", "Compact 4-bit NVFP4 KV cache for 1M long-context concurrency (recommended)."),
            ("bf16", "BF16 KV Cache (--kv bf16)", "Uncompressed 16-bit KV cache (~4x VRAM per token)."),
        ]
        default_kv = "int4"
    elif arch_name in ("qwen38", "qwen35"):
        if str(interviewer.answers.get("kv", "")).strip().lower() == "int8-v4":
            interviewer.answers["kv"] = "int4"
        kv_opts = [
            ("int4", "INT4 KV Cache (--kv int8-v4)", "8-bit keys + 4-bit values for huge context in tiny VRAM (recommended)."),
            ("int8", "INT8 KV Cache (--kv int8)", "Full 8-bit keys & values (~1.5x VRAM per token)."),
        ]
        default_kv = "int4" if tier_kv in ("int4", "int8-v4") else "int8"
    else:
        if str(interviewer.answers.get("kv", "")).strip().lower() == "int4-swa8":
            interviewer.answers["kv"] = "int4"
        kv_opts = [
            ("int4", "INT4 KV Cache", "Huge context window in tiny GPU VRAM (recommended)."),
            ("int8", "INT8 KV Cache", "Maximum cache precision (~2x VRAM per token)."),
        ]
        default_kv = "int4" if tier_kv.startswith("int4") else ("int8" if tier_kv.startswith("int8") else "int4")

    chosen_kv_family = interviewer.choose(
        "kv",
        "8a. Conversation Memory (KV Cache) Precision:",
        kv_note,
        kv_opts,
        default_kv,
    )
    effective_kv = resolve_arch_kv(arch_name, tier_kv, chosen_kv_family)

    base_ctx = int(chosen_tier.get("context") or 65536)
    if env_info["is_wsl2"]:
        base_ctx = min(base_ctx, 131072)
    elif env_info["is_igpu"]:
        base_ctx = min(base_ctx, 65536)
    elif 0 < env_info["min_card_vram_gib"] <= 12 and chosen_model_id == "hy41-flash":
        base_ctx = min(base_ctx, 32768)
    elif 0 < env_info["min_card_vram_gib"] <= 12:
        base_ctx = min(base_ctx, 131072)

    ctx_candidates = [32768, 65536, 131072, 262144]
    if env_info["is_igpu"] and 40960 not in ctx_candidates:
        ctx_candidates.insert(1, 40960)
    if not env_info["is_wsl2"] and not env_info["is_igpu"] and env_info["min_card_vram_gib"] >= 32:
        ctx_candidates.append(1048576)
    if base_ctx not in ctx_candidates:
        ctx_candidates.append(base_ctx)
    ctx_candidates = sorted(set(ctx_candidates))
    if env_info["is_wsl2"]:
        ctx_candidates = [c for c in ctx_candidates if c <= 131072]

    ctx_labels = {
        32768: ("32K tokens (32,768)", "Lightest VRAM footprint — snappy for everyday chat and single-file edits."),
        40960: ("40K tokens (40,960)", "Verified Panther Lake Arc B390 iGPU unified-memory sweet spot (docs/ptl-b390.md)."),
        65536: ("64K tokens (65,536)", "Balanced multi-file coding and long-chat workspace with ample GPU headroom."),
        131072: ("128K tokens (131,072)", "Full repository / book-length context (WSL2 shared-memory safe ceiling)."),
        135168: ("132K tokens (135,168)", "Certified Hy4.1-flash v1.5.7 zero-flag long-context tier."),
        262144: ("256K tokens (262,144)", "Deep multi-document & large-codebase agentic context."),
        1048576: ("1M tokens (1,048,576)", "Maximum 1-million-token long-context arena (32 GB+ cards with INT4 KV)."),
    }
    ctx_opts = [
        (c, ctx_labels.get(c, ("%s tokens" % "{:,}".format(c), "Recommended tier context length"))[0],
         ctx_labels.get(c, ("", "Recommended tier context length"))[1])
        for c in ctx_candidates
    ]
    chosen_context = int(interviewer.choose(
        "context",
        "8b. Maximum Context Length (tokens):",
        "How much conversation and code B-Line keeps active at once.",
        ctx_opts,
        base_ctx,
    ))

    # 9. Web UI & Coding Tools
    ui_port_note = "http://127.0.0.1:8001/ui" if chosen_runtime == "docker" else "http://127.0.0.1:8000/ui"
    chosen_ui = interviewer.choose(
        "web_ui",
        "9a. Enable B-Line's Built-In Local Web UI (%s)?" % ui_port_note,
        "Serves a private local chat & dashboard on 127.0.0.1 only (your API key stays in its 0600 file and is never printed).",
        [
            ("on", "ON — Enable local Web UI (%s)" % ui_port_note, "Chat, upload images, inspect speeds, and view tool-setup cards."),
            ("off", "OFF — Headless API only (http://127.0.0.1:8000/v1)", "OpenAI & Anthropic local endpoints without the browser UI."),
        ],
        "on",
    )

    chosen_tools = interviewer.choose_multi(
        "connect_tools",
        "9b. Connect Local AI Coding & Chat Tools (`scripts/bline-ctl.sh connect`):",
        "Prints or writes local configuration for Claude Code, Codex, OpenCode, Cline, Continue, Aider, or Open WebUI (never printing your raw API key).",
        [(k, lbl, desc) for k, lbl, desc in CONNECT_TOOLS],
    )

    return {
        "goal": goal,
        "model_id": chosen_model_id,
        "entry": chosen_entry,
        "tier": chosen_tier,
        "tp": tp,
        "runtime": chosen_runtime,
        "selected_addon_ids": selected_addon_ids,
        "drafter": drafter_state,
        "engram": engram_state,
        "vision": chosen_vision,
        "vision_vram_gib": vision_vram,
        "vision_download_gib": vision_dl,
        "kv_family": chosen_kv_family,
        "kv": effective_kv,
        "context": chosen_context,
        "web_ui": chosen_ui == "on",
        "connect_tools": chosen_tools,
    }


def build_execution_plan(env_info, choices):
    """Step 3: Build Setup Plan delegating unified planning directly to bline-models.py's plan_unified_hf()."""
    models_cli = env_info["models_cli"]
    entry = choices["entry"]
    tier = choices["tier"]
    tp = choices["tp"]
    mid = entry["id"]
    repo = env_info["repo"]
    models_root = env_info["models_root"]
    bline_home = env_info["bline_home"]
    is_unified = entry.get("install_mode") == "unified_hf"

    docker_sh = os.path.join("scripts", "docker.sh")
    ctl_sh = os.path.join("scripts", "bline-ctl.sh")
    install_sh = os.path.join("scripts", "install.sh")
    build_sh = os.path.join("scripts", "b70", "build.sh")

    steps = []
    runtime_env = {}
    if choices["runtime"] == "docker":
        if env_info["is_wsl2"]:
            runtime_env["XEN_COMPOSE_WSL"] = "1"
        steps.append({
            "phase": "runtime",
            "description": "Pull prebuilt B-Line runtime container (%s)" % GHCR_IMAGE,
            "env": dict(runtime_env),
            "argv": ["bash", os.path.join(repo, docker_sh), "pull"],
            "display": ("%s%s pull" % ("XEN_COMPOSE_WSL=1 " if env_info["is_wsl2"] else "", docker_sh)),
        })
    else:
        if env_info["is_igpu"]:
            runtime_env["XEN_SYCL_DEVICE"] = "ptl-h"
        if not env_info["engine_built"] and (env_info["is_igpu"] or entry.get("install_mode") != "bline_install_sh"):
            if not env_info.get("neo_ready"):
                get_neo_sh = os.path.join("scripts", "b70", "get-neo-26.44.sh")
                steps.append({
                    "phase": "neo_runtime",
                    "description": "Fetch & unpack Intel Compute Runtime 26.44 AOT compiler (user-space, no sudo)",
                    "env": {},
                    "argv": ["bash", os.path.join(repo, get_neo_sh)],
                    "display": get_neo_sh,
                })
            steps.append({
                "phase": "build",
                "description": "Compile native B-Line SYCL/XMX engine (%s)" % (
                    "Panther Lake ptl-h AOT" if env_info["is_igpu"] else "Battlemage bmg AOT"
                ),
                "env": dict(runtime_env),
                "argv": ["bash", os.path.join(repo, build_sh)],
                "display": ("%s%s" % ("XEN_SYCL_DEVICE=ptl-h " if env_info["is_igpu"] else "", build_sh)),
            })

    folder_name = entry.get("local_dir_name") or mid
    target_model_dir = os.path.join(models_root, folder_name)
    engram_dir_cfg = env_info["snapshot"].get("engram_tables_dir")
    uplan = None
    resolved_addons = []
    wsl_dl_env = {"BLINE_WSL_GPU": env_info["wsl_gpu"]} if env_info.get("wsl_gpu") else {}
    wsl_dl_prefix = ("BLINE_WSL_GPU=%s " % shlex.quote(env_info["wsl_gpu"])) if env_info.get("wsl_gpu") else ""

    if is_unified:
        try:
            resolved_addons = models_cli.resolve_unified_addons(entry, choices["selected_addon_ids"])
            uplan = models_cli.plan_unified_hf(entry, tier, tp, resolved_addons, models_root, engram_dir=engram_dir_cfg)
        except SystemExit as exc:
            raise WizardError("unified model planning failed (exit %s)" % exc.code, 2)

        total_dl_gib = float(uplan["download_gib"])
        total_disk_gib = float(uplan["disk_need_gib"])
        tier_arg = tier.get("id") or tier["subfolder"]
        with_arg = ",".join(a["id"] for a in resolved_addons) if resolved_addons else "none"
        dl_argv = [
            "bash", os.path.join(repo, ctl_sh),
            "models", "install", mid,
            "--tier", tier_arg,
            "--with", with_arg,
            "--models-dir", models_root,
            "--yes",
        ]
        dl_disp = [
            ctl_sh, "models", "install", mid,
            "--tier", tier["subfolder"],
            "--with", with_arg,
            "--models-dir", models_root,
            "--yes",
        ]
        steps.append({
            "phase": "download",
            "description": "Download verified %s pack (%s)" % (entry.get("name", mid), ", ".join(uplan["includes"])),
            "env": dict(wsl_dl_env),
            "argv": dl_argv,
            "display": wsl_dl_prefix + " ".join(shlex.quote(x) for x in dl_disp),
        })
    else:
        weights_dl = float(tier.get("download_gib") or entry.get("download_gib") or 0.0)
        weights_disk = float(tier.get("disk_need_gib") or entry.get("disk_need_gib") or weights_dl)
        total_dl_gib = round(weights_dl + float(choices["drafter"]["download_gib"]), 1)
        total_disk_gib = round(weights_disk + float(choices["drafter"]["download_gib"]), 1)

        if entry.get("install_mode") == "bline_install_sh" and choices["runtime"] == "native" and not env_info["is_igpu"]:
            inst_argv = ["bash", os.path.join(repo, install_sh)] + list(entry.get("install_args") or [])
            inst_disp = [install_sh] + list(entry.get("install_args") or [])
            if not choices["drafter"]["enabled"] and mid == "qwen38-flash-next-w4a16":
                inst_argv.append("--no-drafter")
                inst_disp.append("--no-drafter")
            if not choices["web_ui"]:
                inst_argv.append("--no-ui")
                inst_disp.append("--no-ui")
            inst_argv += ["--models-dir", models_root, "--yes"]
            inst_disp += ["--models-dir", models_root, "--yes"]
            steps.append({
                "phase": "install_and_serve",
                "description": "Build engine, download verified checkpoint, and start B-Line supervisor",
                "env": {},
                "argv": inst_argv,
                "display": " ".join(shlex.quote(x) for x in inst_disp),
            })
        elif env_info["is_igpu"] or (
            choices["runtime"] == "docker"
            and entry.get("install_mode") in ("bline_install_sh", "upstream_download")
            and mid != "qwen4-35b-a3b-bf16"
        ):
            dl_sh = os.path.join("scripts", "download-model.sh")
            hf_repo = entry["repo"]
            steps.append({
                "phase": "download",
                "description": "Download verified %s checkpoint (%s)" % (entry.get("name", mid), hf_repo),
                "env": {"MODELS_DIR": models_root},
                "argv": ["bash", os.path.join(repo, dl_sh), hf_repo, folder_name],
                "display": "MODELS_DIR=%s %s" % (
                    shlex.quote(models_root),
                    " ".join(shlex.quote(x) for x in [dl_sh, hf_repo, folder_name]),
                ),
            })
            if choices["drafter"]["enabled"] and entry.get("drafter_repo") and entry.get("drafter_local_name"):
                d_repo = entry["drafter_repo"]
                d_folder = entry["drafter_local_name"]
                steps.append({
                    "phase": "download_drafter",
                    "description": "Download lossless speculative drafter (%s)" % d_repo,
                    "env": {"MODELS_DIR": models_root},
                    "argv": ["bash", os.path.join(repo, dl_sh), d_repo, d_folder],
                    "display": "MODELS_DIR=%s %s" % (
                        shlex.quote(models_root),
                        " ".join(shlex.quote(x) for x in [dl_sh, d_repo, d_folder]),
                    ),
                })
        else:
            dl_argv = ["bash", os.path.join(repo, ctl_sh), "models", "install", mid, "--models-dir", models_root, "--no-serve", "--yes"]
            dl_disp = [ctl_sh, "models", "install", mid, "--models-dir", models_root, "--no-serve", "--yes"]
            steps.append({
                "phase": "download",
                "description": "Download model checkpoint (%s)" % entry.get("name", mid),
                "env": dict(wsl_dl_env),
                "argv": dl_argv,
                "display": wsl_dl_prefix + " ".join(shlex.quote(x) for x in dl_disp),
            })

    # VRAM estimate per GPU
    card_ceil = (
        float(env_info["usable_igpu_gib"]) if env_info["is_igpu"]
        else float(env_info["min_card_vram_gib"] or 32.0)
    )
    weights_only_gib = float(tier.get("download_gib") or entry.get("download_gib") or 0.0)
    raw_weights_per_card = weights_only_gib / max(tp, 1)
    if mid == "hy41-flash" and tp == 1 and card_ceil <= 32.5:
        est_weights_vram = min(raw_weights_per_card, max(card_ceil - 5.5, 7.5))
    elif mid.startswith("qwen4-35b-a3b") and tp == 1 and card_ceil <= 32.5:
        est_weights_vram = min(22.0, max(card_ceil - 4.0, 8.0))
    else:
        est_weights_vram = min(raw_weights_per_card, max(card_ceil - 2.5, 4.0))

    kv_mult = 2.0 if choices["kv_family"] in ("int8", "bf16") else 1.0
    est_kv_vram = round(max(0.2, (choices["context"] / 65536.0) * 0.55 * kv_mult), 1)
    est_drafter_vram = round(float(choices["drafter"]["vram_gib"]), 1)
    est_vision_vram = round(float(choices["vision_vram_gib"]), 1)
    est_total_vram = round(min(card_ceil, est_weights_vram + est_kv_vram + est_drafter_vram + est_vision_vram), 1)

    # Launch command & environment
    launch_env = {}
    for k, v in sorted((tier.get("extra_env") or {}).items()):
        launch_env[str(k)] = str(v)
    if tp > 1:
        launch_env["ZE_AFFINITY_MASK"] = ",".join(str(i) for i in range(tp))
        if env_info["pcie_topo"].get("p2p_mode") == "host":
            launch_env["XEN_P2P_MODE"] = "host"
    if env_info["is_igpu"]:
        launch_env["XEN_IGPU_MARGIN_GIB"] = "4"
        if mid.startswith("qwen4"):
            launch_env["XEN_PLE_RESIDENT"] = "0"
    if mid == "hy41-flash" and choices["engram"]["enabled"] and choices["engram"]["backend"] == "pread":
        launch_env["XEN_HY41_ENGRAM_BACKEND"] = "pread"

    serve_sub = (uplan.get("serve_subfolder") if uplan else None) or tier["subfolder"]
    serve_model_path = os.path.join(target_model_dir, serve_sub) if is_unified else target_model_dir
    served_model_id = resolve_served_model_id(entry)
    vision_enabled = choices["vision"] in ("gpu", "cpu")

    docker_settings_lines = []
    ui_companion_argv = None
    ui_companion_display = ""

    if choices["runtime"] == "docker":
        if env_info["is_wsl2"]:
            launch_env["XEN_COMPOSE_WSL"] = "1"
        docker_kv = {
            "XEN_MODELS_DIR": models_root,
            "XEN_MODEL": serve_model_path,
            "XEN_SERVED_NAME": served_model_id,
            "XEN_TP": str(tp),
            "XEN_Q38_TP": str(tp),
            "XEN_CONTEXT": str(choices["context"]),
            "XEN_KV": choices["kv"],
            "XEN_VISION": "1" if vision_enabled else "0",
        }
        if is_unified:
            for addon in resolved_addons:
                ekey = _DOCKER_FLAG_ENV.get(addon.get("server_flag"))
                if ekey:
                    docker_kv[ekey] = os.path.join(target_model_dir, addon["subfolder"])
            if mid == "dory2":
                docker_kv["XEN_DORY_LOOP_DRAFT"] = "1" if choices["drafter"]["enabled"] else "0"
            elif not choices["drafter"]["enabled"]:
                docker_kv["XEN_DRAFTER"] = "0"
        else:
            if choices["drafter"]["enabled"] and entry.get("drafter_local_name"):
                docker_kv["XEN_DRAFTER_MODEL"] = os.path.join(models_root, entry["drafter_local_name"])
            elif not choices["drafter"]["enabled"]:
                docker_kv["XEN_DRAFTER"] = "0"
        if mid == "hy41-flash":
            docker_kv["XEN_ENGINE"] = "hy41"
            docker_kv["SYCL_UR_USE_LEVEL_ZERO_V2"] = "1"
            if choices["engram"]["enabled"] and choices["engram"]["subfolder"]:
                edir = os.path.join(target_model_dir, choices["engram"]["subfolder"])
                docker_kv["XEN_HY41_ENGRAM_DIR"] = edir
                docker_kv["XEN_PLE_DIR"] = edir
            if choices["engram"]["backend"] == "pread":
                docker_kv["XEN_HY41_ENGRAM_BACKEND"] = "pread"
        for k, v in sorted(docker_kv.items()):
            docker_settings_lines.append("%s=%s" % (k, shlex.quote(str(v))))
        launch_env["XEN_SETTINGS"] = "/work/server.env.wizard"
        dk_args = ["--profile", "ui", "up", "-d"] if choices["web_ui"] else ["up", "-d", "server"]
        launch_argv = ["bash", os.path.join(repo, docker_sh)] + dk_args
        env_prefix = " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in sorted(launch_env.items()))
        launch_display = (env_prefix + " " if env_prefix else "") + docker_sh + " " + " ".join(dk_args)
    elif is_unified or env_info["is_igpu"]:
        srv_bin = os.path.relpath(env_info["engine_bin"], repo) if env_info["engine_built"] else "build/bline-server"
        srv_argv = [
            os.path.join(repo, srv_bin),
            "--model", serve_model_path,
            "--served-model-name", served_model_id,
            "--tp", str(tp),
            "--kv", choices["kv"],
            "--context", str(choices["context"]),
        ]
        if env_info["is_igpu"]:
            srv_argv += ["--slots", "1"]
        else:
            srv_argv += ["--graphs", "1"]

        if is_unified:
            needs_shared_eng = False
            for addon in resolved_addons:
                flag = addon.get("server_flag")
                if flag:
                    srv_argv += [flag, os.path.join(target_model_dir, addon["subfolder"])]
                if addon.get("needs_engram_tables"):
                    needs_shared_eng = True
            if needs_shared_eng:
                srv_argv += ["--engram-tables", engram_dir_cfg or "<ENGRAM_TABLES_DIR>"]
            if mid == "dory2":
                srv_argv += ["--dory-loop-draft", "1" if choices["drafter"]["enabled"] else "0"]
            elif not choices["drafter"]["enabled"]:
                srv_argv += ["--drafter", "0"]
        else:
            if choices["drafter"]["enabled"] and entry.get("drafter_local_name"):
                srv_argv += ["--drafter-model", os.path.join(models_root, entry["drafter_local_name"])]
            elif not choices["drafter"]["enabled"]:
                srv_argv += ["--drafter", "0"]

        if choices["vision"] == "gpu":
            srv_argv += ["--vision", "1"]
        elif choices["vision"] == "cpu":
            srv_argv += ["--vision-cpu", "1"]
        else:
            srv_argv += ["--vision", "0"]

        backend_port = "8001" if choices["web_ui"] else "8000"
        srv_argv += ["--host", "127.0.0.1", "--port", backend_port]
        launch_argv = srv_argv
        disp_argv = [srv_bin] + srv_argv[1:]
        env_prefix = " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in sorted(launch_env.items()))
        launch_display = (env_prefix + " " if env_prefix else "") + " ".join(shlex.quote(a) for a in disp_argv)
        if choices["web_ui"]:
            ui_py = os.path.join("scripts", "bline-ui.py")
            ui_companion_argv = [
                sys.executable, "-I", os.path.join(repo, ui_py),
                "--listen", "127.0.0.1:8000",
                "--backend", "http://127.0.0.1:8001",
                "--bline-home", bline_home,
            ]
            ui_companion_display = "python3 -I %s --listen 127.0.0.1:8000 --backend http://127.0.0.1:8001 --bline-home %s" % (
                ui_py, shlex.quote(bline_home)
            )
    else:
        if entry.get("install_mode") == "bline_install_sh":
            launch_argv = ["bash", os.path.join(repo, ctl_sh), "status"]
            launch_display = "%s status   # supervisor started automatically by install.sh" % ctl_sh
        else:
            preset = entry.get("preset") or mid
            launch_env["XEN_MODEL_ENV"] = preset
            launch_env["XEN_CONTEXT"] = str(choices["context"])
            launch_argv = ["bash", os.path.join(repo, "scripts", "start-server.sh")]
            env_prefix = " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in sorted(launch_env.items()))
            launch_display = "%s scripts/start-server.sh" % env_prefix

    # Coding tool connect commands & Copy-Paste Client Settings Card
    connect_cmds = []
    keyfile_display = "./api-key" if choices["runtime"] == "docker" else os.path.join(bline_home, "api-key")
    default_api_port = "8001" if (choices["runtime"] == "docker" and choices["web_ui"]) else "8000"
    env_port = os.environ.get("XEN_PORT", "").strip()
    api_port = env_port if (env_port.isdigit() and 1 <= int(env_port) <= 65535) else default_api_port
    for tool in choices["connect_tools"]:
        if tool == "claude-code":
            connect_cmds.append({
                "tool": "claude-code",
                "argv": None,
                "display": (
                    "ANTHROPIC_BASE_URL=http://127.0.0.1:%s ANTHROPIC_API_KEY=\"$(cat %s)\" claude --model %s"
                    % (api_port, shlex.quote(keyfile_display), shlex.quote(served_model_id))
                ),
            })
        else:
            connect_cmds.append({
                "tool": tool,
                "argv": ["bash", os.path.join(repo, ctl_sh), "connect", tool, "--dry-run"],
                "display": "%s connect %s --dry-run" % (ctl_sh, tool),
            })

    client_settings_card = build_client_settings_card(
        entry=entry,
        api_port=api_port,
        keyfile_display=keyfile_display,
        context_window=choices["context"],
        vision_enabled=vision_enabled,
    )

    disk_warning = None
    if env_info["disk_free_gib"] < total_disk_gib:
        disk_warning = (
            "Selected setup needs ~%.1f GiB disk, but %s currently has %d GiB free (pass --models-dir <FAST_SSD>)."
            % (total_disk_gib, models_root, env_info["disk_free_gib"])
        )

    ui_url = (
        ("http://127.0.0.1:8001/ui" if choices["runtime"] == "docker" else "http://127.0.0.1:8000/ui")
        if choices["web_ui"] else "disabled (--no-ui / headless API at http://127.0.0.1:8000/v1)"
    )

    rec_install_cmd = (
        models_cli.recommended_install_cmd_for(entry, env_info["hardware"], rec_tier=tier, rec_addons=[a["id"] for a in resolved_addons])
        if (is_unified and callable(getattr(models_cli, "recommended_install_cmd_for", None)))
        else entry.get("recommended_install_cmd") or entry.get("install_cmd") or ""
    )

    return {
        "model_id": mid,
        "served_model_id": served_model_id,
        "model_name": entry.get("name", mid),
        "catalog_recommended_model_id": env_info["snapshot"].get("recommended_model_id"),
        "recommended_install_cmd": rec_install_cmd,
        "repo_id": entry.get("repo"),
        "tier_id": tier.get("id"),
        "tier_subfolder": tier.get("subfolder"),
        "serve_subfolder": serve_sub,
        "tier_label": tier.get("label"),
        "tp": tp,
        "runtime": choices["runtime"],
        "is_wsl2": env_info["is_wsl2"],
        "is_igpu": env_info["is_igpu"],
        "addons": [a["id"] for a in resolved_addons],
        "drafter": choices["drafter"],
        "engram": choices["engram"],
        "vision": {
            "enabled": vision_enabled,
            "mode": choices["vision"],
            "download_gib": choices["vision_download_gib"],
            "vram_gib": est_vision_vram,
        },
        "kv": choices["kv"],
        "context": choices["context"],
        "web_ui": choices["web_ui"],
        "web_ui_url": ui_url,
        "key_file": keyfile_display,
        "client_settings_card": client_settings_card,
        "connect_tools": choices["connect_tools"],
        "connect_commands": connect_cmds,
        "estimates": {
            "download_gib": total_dl_gib,
            "disk_need_gib": total_disk_gib,
            "disk_free_gib": env_info["disk_free_gib"],
            "vram_per_card_gib": est_total_vram,
            "card_vram_ceiling_gib": round(card_ceil, 1),
        },
        "disk_warning": disk_warning,
        "steps": steps,
        "docker_settings_lines": docker_settings_lines,
        "launch_env": launch_env,
        "launch_argv": launch_argv,
        "launch_cmd": scrub_secrets(launch_display),
        "ui_companion_argv": ui_companion_argv,
        "ui_companion_cmd": scrub_secrets(ui_companion_display),
    }


def render_plan_box(plan, style):
    eng = plan["engram"]
    if eng["enabled"]:
        eng_str = "%s (%.1f GiB, %s, 0.0 GiB VRAM)" % (eng["subfolder"], eng["download_gib"], eng["backend"])
    else:
        eng_str = "Off (0 GiB)"

    dr = plan["drafter"]
    dr_str = "ON — %s (100%% lossless 1.5–2.5x boost)" % dr["name"] if dr["enabled"] else "Off"

    vis = plan["vision"]
    if vis["mode"] == "gpu":
        vis_str = "GPU (~%.1f GiB VRAM)" % vis["vram_gib"]
    elif vis["mode"] == "cpu":
        vis_str = "CPU (0.0 GiB VRAM)"
    else:
        vis_str = "Off"

    rt_str = (
        "Prebuilt Docker (%s%s)" % (GHCR_IMAGE, " + compose.wsl.yaml" if plan["is_wsl2"] else "")
        if plan["runtime"] == "docker"
        else "Native Bare-Metal (%s)" % ("Panther Lake ptl-h" if plan["is_igpu"] else "Linux SYCL/XMX")
    )

    est = plan["estimates"]
    rows = [
        ("Model & Pack", "%s -> %s (TP=%d)" % (plan["model_name"], plan["tier_subfolder"], plan["tp"])),
        ("Runtime Mode", rt_str),
        ("Drafter", dr_str),
        ("Engram Table", eng_str),
        ("Vision", vis_str),
        ("KV & Context", "%s · %s tokens" % (plan["kv"].upper(), "{:,}".format(plan["context"]))),
        ("Download Size", "~%.1f GiB download (~%.1f GiB disk needed, %d GiB free)" % (
            est["download_gib"], est["disk_need_gib"], est["disk_free_gib"]
        )),
        ("Est. GPU VRAM", "~%.1f GiB / %.1f GiB per GPU (Engram = 0.0 GiB VRAM)" % (
            est["vram_per_card_gib"], est["card_vram_ceiling_gib"]
        )),
        ("Web UI", plan["web_ui_url"]),
        ("API Key File", "%s (mode 0600, never printed)" % plan["key_file"]),
    ]
    box_str = style.box("Step 3/3 — Your B-Line Setup Plan", rows)
    lines = [box_str]
    if plan["disk_warning"]:
        lines.append("  " + style.yellow("WARN: " + plan["disk_warning"]))
    lines.append("")
    lines.append(style.bold("Exact Commands in Execution Order:"))
    for idx, st in enumerate(plan["steps"], 1):
        lines.append("  %d. %s" % (idx, style.dim("# " + st["description"])))
        lines.append("     %s" % scrub_secrets(st["display"]))
    lines.append("  %d. %s" % (len(plan["steps"]) + 1, style.dim("# Launch / verify B-Line server")))
    lines.append("     %s" % plan["launch_cmd"])
    if plan.get("ui_companion_cmd"):
        lines.append("  %d. %s" % (len(plan["steps"]) + 2, style.dim("# Serve Web UI + single-port /v1 proxy on http://127.0.0.1:8000/ui")))
        lines.append("     %s" % plan["ui_companion_cmd"])
    if plan["connect_commands"]:
        lines.append("")
        lines.append(style.bold("Coding & Chat Tool Wiring:"))
        for cc in plan["connect_commands"]:
            lines.append("  - %-12s %s" % (cc["tool"] + ":", scrub_secrets(cc["display"])))

    card = plan.get("client_settings_card")
    if card:
        card_rows = [
            ("Base URL", scrub_secrets(card["base_url"])),
            ("API Key", scrub_secrets(card["api_key"])),
            ("Model ID", card["model_id"]),
            ("Display name", card["display_name"]),
            ("Context window", str(card["context_window"])),
            ("Max output tokens", str(card["max_output_tokens"])),
            ("Input types", card["input_types_display"]),
        ]
        lines.append("")
        lines.append(
            style.box(
                "Client / Harness Settings Card (DeepSeek Harness, Open WebUI, Cline, Continue, etc.)",
                card_rows,
            )
        )
        lines.append("  " + style.dim("Container tip : " + scrub_secrets(card["container_client_tip"])))
        lines.append("  " + style.dim("Auto-connect  : scripts/bline-ctl.sh connect [list|codex|opencode|continue|cline|aider|openwebui]"))
    return "\n".join(lines)


def _atomic_write(path, content, mode):
    parent = os.path.dirname(path)
    os.makedirs(parent, mode=0o700, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".wizard-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_wizard_artifacts(bline_home, repo, plan):
    """Persist wizard-plan.json (0600) and wizard-launch.sh (0700) under $BLINE_HOME during real runs."""
    os.makedirs(bline_home, mode=0o700, exist_ok=True)
    try:
        os.chmod(bline_home, 0o700)
    except OSError:
        pass
    plan_json_path = os.path.join(bline_home, "wizard-plan.json")
    safe_plan = {k: v for k, v in plan.items() if k not in ("steps", "launch_argv", "ui_companion_argv")}
    safe_plan["steps"] = [{"phase": s["phase"], "description": s["description"], "display": scrub_secrets(s["display"])}
                          for s in plan["steps"]]
    _atomic_write(plan_json_path, json.dumps(safe_plan, indent=2, sort_keys=True) + "\n", 0o600)

    if plan.get("runtime") == "docker" and plan.get("docker_settings_lines"):
        env_body = "# Generated by scripts/bline-setup.py for scripts/docker.sh\n" + "\n".join(plan["docker_settings_lines"]) + "\n"
        _atomic_write(os.path.join(bline_home, "wizard-server.env"), env_body, 0o600)
        # /server.env.* is ignored by .gitignore and mounted inside compose.yaml at /work/server.env.wizard
        _atomic_write(os.path.join(repo, "server.env.wizard"), env_body, 0o600)

    launch_sh_path = os.path.join(bline_home, "wizard-launch.sh")
    sh_lines = [
        "#!/usr/bin/env bash",
        "# Generated by scripts/bline-setup.py — launches your configured B-Line setup.",
        "set -euo pipefail",
    ]
    for k, v in sorted(plan["launch_env"].items()):
        sh_lines.append("export %s=%s" % (k, shlex.quote(str(v))))
    if plan.get("ui_companion_argv"):
        sh_lines.append(" ".join(shlex.quote(str(a)) for a in plan["ui_companion_argv"]) + " &")
        sh_lines.append("UI_PID=$!")
        sh_lines.append('trap \'kill "$UI_PID" 2>/dev/null || true\' EXIT INT TERM')
        sh_lines.append(" ".join(shlex.quote(str(a)) for a in plan["launch_argv"]) + ' "$@"')
    else:
        sh_lines.append("exec " + " ".join(shlex.quote(str(a)) for a in plan["launch_argv"]) + ' "$@"')
    _atomic_write(launch_sh_path, "\n".join(sh_lines) + "\n", 0o700)
    return plan_json_path, launch_sh_path


def execute_plan(env_info, plan, interviewer, style):
    """Run build/pull + download steps using existing repo scripts (never shell=True)."""
    action = interviewer.choose(
        "execute",
        "Ready to set up B-Line?",
        "Every step reuses B-Line's verified installer and Docker scripts. Press Ctrl-C anytime to stop cleanly.",
        [
            ("run", "Run setup now (build/pull + download model + save launcher)", "Executes the steps above in order."),
            ("save", "Save launch script & plan only", "Writes ~/.local/share/bline/wizard-launch.sh without downloading yet."),
            ("cancel", "Cancel (change nothing)", "Exits cleanly without writing any files."),
        ],
        "run",
    )
    if action == "cancel":
        print(style.yellow("Setup cancelled — nothing was changed."))
        return 0

    plan_path, launch_path = save_wizard_artifacts(env_info["bline_home"], env_info["repo"], plan)
    print(style.green("  ok    saved setup plan:    %s" % plan_path))
    print(style.green("  ok    saved launch script: %s" % launch_path))
    if action == "save":
        return 0

    for idx, st in enumerate(plan["steps"], 1):
        print()
        print(style.bold("[%d/%d] %s" % (idx, len(plan["steps"]), st["description"])))
        print("  + " + scrub_secrets(st["display"]))
        child_env = os.environ.copy()
        child_env.update(st.get("env") or {})
        try:
            rc = subprocess.call(st["argv"], cwd=env_info["repo"], env=child_env)
        except KeyboardInterrupt:
            raise WizardCancelled("\nSetup interrupted during %s." % st["phase"], 130)
        except OSError as exc:
            print("bline-setup: failed to run %s: %s" % (st["argv"][0], exc.strerror or exc), file=sys.stderr)
            return 1
        if rc != 0:
            print("bline-setup: step %r exited with status %d" % (st["phase"], rc), file=sys.stderr)
            return rc if rc > 0 else 1

    for cc in plan["connect_commands"]:
        if cc.get("argv"):
            print()
            try:
                subprocess.call(cc["argv"], cwd=env_info["repo"])
            except KeyboardInterrupt:
                raise WizardCancelled("\nSetup interrupted during connect (%s)." % cc["tool"], 130)

    print()
    print(style.green("Setup complete! Start B-Line anytime with:"))
    print("  %s" % launch_path)
    print("  # or directly: %s" % plan["launch_cmd"])
    return 0


def parse_answers_arg(raw):
    if not raw:
        return {}
    s = raw.strip()
    if s.startswith("@"):
        s = s[1:]
    if not s.startswith("{") and os.path.isfile(s):
        try:
            with open(s, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            raise WizardError("cannot read --answers file %s: %s" % (s, exc), 2)
    else:
        try:
            data = json.loads(s)
        except ValueError as exc:
            raise WizardError("--answers must be valid JSON (or a path to a JSON file): %s" % exc, 2)
    if not isinstance(data, dict):
        raise WizardError("--answers JSON must be an object/dict", 2)
    return data


def build_arg_parser():
    ap = argparse.ArgumentParser(
        prog="bline-setup.py",
        description="B-Line First-Launch Setup Interview Wizard (scans GPUs/RAM, explains options, sets up B-Line).",
    )
    ap.add_argument("--dry-run", action="store_true", help="print full hardware scan and setup plan without changing anything")
    ap.add_argument("--json", action="store_true", help="with --dry-run: emit structured JSON plan")
    ap.add_argument("--answers", help="JSON string or path to JSON file with pre-filled interview answers")
    ap.add_argument("--model", help="pre-select a catalog model id (also accepts install.sh shorthands 'qwen4' and 'qwen38')")
    ap.add_argument("--yes", "-y", action="store_true", help="non-interactive mode: accept recommended defaults for unanswered prompts")
    ap.add_argument("--interactive", action="store_true", help="force interactive prompt reading even when stdin is a pipe")
    ap.add_argument("--models-dir", help="directory where models live (default: $MODELS_DIR or ~/models)")
    ap.add_argument("--bline-home", help="B-Line state home (default: $BLINE_HOME or ~/.local/share/bline)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="B-Line repository root")
    ap.add_argument("--catalog", help="path to models-catalog.json (default: <repo>/scripts/data/models-catalog.json)")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI terminal colors (also honors NO_COLOR)")
    return ap


def main(argv=None):
    if hasattr(os, "geteuid") and os.geteuid() == 0 and os.environ.get("BLINE_ALLOW_ROOT") != "1":
        print("bline-setup: run as your regular user, not as root or with sudo.", file=sys.stderr)
        return 2

    ap = build_arg_parser()
    args = ap.parse_args(argv)
    style = Style(force_no_color=args.no_color)

    try:
        repo = os.path.abspath(os.path.expanduser(args.repo or DEFAULT_REPO))
        answers = parse_answers_arg(args.answers)
        if args.model:
            m_alias = {"qwen4": "qwen4-35b-a3b-int4", "qwen38": "qwen38-flash-next-w4a16"}.get(
                args.model.strip().lower(), args.model.strip()
            )
            answers.setdefault("model", m_alias)
        models_cli = load_models_cli(repo, catalog_override=args.catalog)
        env_info = probe_environment(repo, models_cli, models_dir=args.models_dir, bline_home=args.bline_home)

        stdin_tty = hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
        is_interactive = bool(args.interactive or (stdin_tty and not args.yes))

        if not is_interactive and not args.dry_run and not args.yes and args.answers is None:
            raise WizardError(
                "no interactive terminal detected; re-run with --dry-run to preview, --yes to accept defaults, or --answers <json>",
                2,
            )

        if not args.json:
            print(style.bold("B-Line First-Launch Setup Wizard") + "  " + style.dim("(%s)" % CREDIT))
            print(render_hardware_box(env_info, style))

        interviewer = Interviewer(
            style=style,
            answers=answers,
            assume_yes=(args.yes or (not is_interactive)),
            interactive=is_interactive,
        )
        choices = run_interview(env_info, interviewer, style)
        plan = build_execution_plan(env_info, choices)

        if args.dry_run:
            if args.json:
                hw_public = {
                    "gpus": format_gpu_summary(env_info),
                    "card_count": env_info["card_count"],
                    "total_vram_gib": env_info["total_vram_gib"],
                    "is_igpu": env_info["is_igpu"],
                    "is_wsl2": env_info["is_wsl2"],
                    "os_id": env_info["os_id"],
                    "os_version": env_info["os_version"],
                    "os_pretty": env_info["os_pretty"],
                    "kernel": env_info["kernel"],
                    "ram_total_gib": env_info["ram_total_gib"],
                    "ram_available_gib": env_info["ram_available_gib"],
                    "disk_free_gib": env_info["disk_free_gib"],
                    "engine_built": env_info["engine_built"],
                    "docker_installed": env_info["docker_installed"],
                    "pcie_topology": env_info["pcie_topo"],
                    "recommended_runtime": env_info["recommended_runtime"],
                }
                json_plan = dict(plan)
                json_plan["steps"] = [
                    {"phase": s["phase"], "description": s["description"], "display": scrub_secrets(s["display"])}
                    for s in plan["steps"]
                ]
                json_plan.pop("launch_argv", None)
                json_plan.pop("ui_companion_argv", None)
                print(json.dumps({
                    "credit": env_info["snapshot"].get("credit") or CREDIT,
                    "dry_run": True,
                    "hardware": hw_public,
                    "plan": json_plan,
                }, indent=2))
                return 0

            print()
            print(render_plan_box(plan, style))
            print()
            print(style.green("  ok    dry run complete: nothing was modified on disk."))
            return 0

        if args.json:
            raise WizardError("--json is only supported with --dry-run", 2)

        print()
        print(render_plan_box(plan, style))
        return execute_plan(env_info, plan, interviewer, style)

    except WizardCancelled as cancel:
        print(str(cancel), file=sys.stderr)
        return cancel.code
    except KeyboardInterrupt:
        print("\nSetup cancelled — nothing was changed.", file=sys.stderr)
        return 130
    except WizardError as werr:
        print("bline-setup: %s" % werr, file=sys.stderr)
        return werr.code


if __name__ == "__main__":
    raise SystemExit(main())
