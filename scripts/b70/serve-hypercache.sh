#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# serve-hypercache.sh - Single-card Arc Pro B70 3-tier KV cache preset (VRAM pool + pinned RAM prefix cache + disk spill).
#
# Usage (from the repository root):
#   CARD=0 MODEL=$HOME/models/qwen4-35b-a3b-w4 DRAFTER=$HOME/models-src/Qwen4-35B-A3B-Dflash2 \
#     XEN_KV_SPILL_DIR=/path/to/fast-ssd/kv-spill scripts/b70/serve-hypercache.sh [extra server flags]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

export XEN_SLOTS=${XEN_SLOTS:-16}
export XEN_CONTEXT=${XEN_CONTEXT:-262144}
export XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-262144}
export XEN_PREFIX_CACHE_GIB=${XEN_PREFIX_CACHE_GIB:-2}
export XEN_KV_SPILL_DIR=${XEN_KV_SPILL_DIR:-${BLINE_HOME:-$HOME/.local/share/bline}/kv-spill}
export XEN_KV_SPILL_GIB=${XEN_KV_SPILL_GIB:-200}
export XEN_RESERVE=${XEN_RESERVE:-2.6}
export XEN_UNCOMPRESSED=${XEN_UNCOMPRESSED:-peer}

# Ensure the spill directory exists (0700) and verify XEN_KV_SPILL_GIB does not exceed 80% of free disk space.
mkdir -p "$XEN_KV_SPILL_DIR"
chmod 700 "$XEN_KV_SPILL_DIR" 2>/dev/null || true
avail_kib=$(df -Pk "$XEN_KV_SPILL_DIR" | awk 'NR==2 {print $4}')
max_gib=$(awk -v k="$avail_kib" 'BEGIN { printf "%.1f", (k / 1048576.0) * 0.80 }')
if awk -v cap="$XEN_KV_SPILL_GIB" -v lim="$max_gib" 'BEGIN { exit !(cap > lim) }'; then
  avail_gib=$(awk -v k="$avail_kib" 'BEGIN { printf "%.1f", k / 1048576.0 }')
  echo "serve-hypercache: XEN_KV_SPILL_GIB=$XEN_KV_SPILL_GIB exceeds 80% of free space on $XEN_KV_SPILL_DIR (${avail_gib} GiB free, max ${max_gib} GiB). Lower XEN_KV_SPILL_GIB or set XEN_KV_SPILL_DIR to another drive." >&2
  exit 1
fi

# Auto-select resident PLE when >=33 GiB MemAvailable is free at start (table ~21 GB + 8 GiB server margin); otherwise pread.
if [[ -z "${XEN_PLE_RESIDENT:-}" ]]; then
  avail_mib=$(awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
  if (( avail_mib >= 33000 )); then
    export XEN_PLE_RESIDENT=1
  else
    export XEN_PLE_RESIDENT=0
  fi
fi

exec "$HERE/serve-1card.sh" "$@"
