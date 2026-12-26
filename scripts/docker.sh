#!/usr/bin/env bash
# `docker compose` for this project (compose.yaml) with the host's ids and folders filled in:
#   scripts/docker.sh pull | up -d server | logs -f server | down | run --rm tools CMD ...
#   scripts/docker.sh --profile ui up -d        # the server + the Web UI (127.0.0.1:8001 by default; XEN_UI_PORT moves it)
# compose.yaml runs the prebuilt image ghcr.io/nxtlvlyt/b-line:latest by default: `pull` fetches it (no local
# compile), XEN_IMAGE overrides the image name (any tag or registry), and `build` stays opt-in: it compiles the
# image here (first build ~6 min on 32 cores). Every argument goes to `docker compose` unchanged.
# Sets XEN_UID / XEN_GID (you), XEN_RENDER_GID / XEN_VIDEO_GID (the groups of /dev/dri/renderD*), makes ./api-key once
# (random, mode 600, never printed; the server in the container requires it), and mounts the folders of XEN_MODELS_DIR,
# XEN_MODEL and XEN_DRAFTER_MODEL (from the settings file and the model's settings file) read-only at the same path.
# compose.yaml (the default) has no docker socket, no host pid/network and no $HOME mount (issue #9 item 4); its
# optional `ui` service (profiles: ["ui"]) publishes the Web UI on 127.0.0.1 only (docs/docker.md).
# XEN_COMPOSE_DEV=1 uses compose.dev.yaml instead: DEVELOPMENT ONLY, it has all four (see its warning). A variable already set in the shell
# wins. Settings file: XEN_SETTINGS (a path inside the container, /work/... = this folder) or ./server.env.
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
set -euo pipefail
cd "$(dirname "$0")/.."
export XEN_UID=${XEN_UID:-$(id -u)} XEN_GID=${XEN_GID:-$(id -g)}
render=$(ls /dev/dri/renderD* 2>/dev/null | head -1 || true)
export XEN_RENDER_GID=${XEN_RENDER_GID:-$( [[ -n "$render" ]] && stat -c %g "$render" || getent group render | cut -d: -f3)}
export XEN_VIDEO_GID=${XEN_VIDEO_GID:-$(getent group video | cut -d: -f3)}
dev=${XEN_COMPOSE_DEV:-0}
if [[ "$dev" == 1 ]]; then
  export XEN_DOCKER_GID=${XEN_DOCKER_GID:-$(stat -c %g /var/run/docker.sock 2>/dev/null || getent group docker | cut -d: -f3)}
  echo "docker.sh: compose.dev.yaml: DEVELOPMENT ONLY (docker socket, host pid + network, your whole home folder)" >&2
fi
# folders the containers write to: created here, so Docker does not create them owned by root
mkdir -p .cache build/launch .bline-home
# the API key the containerised server requires (it listens on the container's own network); never printed
if [[ "$dev" != 1 && -z "${XEN_API_KEY_FILE:-}" && ! -s api-key ]]; then
  (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > api-key)
  echo "docker.sh: made ./api-key (clients send it as 'Authorization: Bearer <the file's contents>')" >&2
fi

settings=server.env
[[ -n "${XEN_SETTINGS:-}" ]] && settings=${XEN_SETTINGS/#\/work\//}
# a key's value from env files (later files win), $HOME / ~ expanded
read_key() {
  local key=$1; shift
  env -i HOME="$HOME" bash -c 'k=$1; shift; for f; do [[ -f "$f" ]] && { set -a; source "$f" >/dev/null 2>&1; set +a; }; done
    v=${!k-}; printf "%s" "${v/#\~/$HOME}"' _ "$key" "$@"
}
model_env=$(read_key XEN_MODEL_ENV "$settings")
files=()
if [[ -n "$model_env" && "$model_env" != auto ]]; then
  [[ "$model_env" == */* || "$model_env" == *.env ]] || model_env=models/$model_env.env
  if [[ -f "$model_env" ]]; then files+=("$model_env"); else files+=("$(dirname "$model_env")/presets/$(basename "$model_env")"); fi
fi
files+=("$settings")
dirs=()
for key in XEN_MODELS_DIR XEN_MODEL XEN_DRAFTER_MODEL; do
  v=${!key:-$(read_key "$key" "${files[@]}")}
  [[ -z "$v" ]] && continue
  [[ $key == XEN_MODELS_DIR ]] || v=$(dirname "$v")
  v=$(readlink -f "$v" 2>/dev/null || echo "$v")
  [[ -d "$v" ]] || continue
  [[ "$dev" == 1 && "$v/" == "$HOME/"* ]] && continue   # the dev file mounts $HOME itself
  dirs+=("$v")
done
compose_file=compose.yaml
[[ "$dev" == 1 ]] && compose_file=compose.dev.yaml
compose=(docker compose -f "$compose_file")
# WSL2 (docs/wsl.md): the card is /dev/dxg there, not /dev/dri; compose.wsl.yaml maps it and Windows' GPU libraries.
# XEN_COMPOSE_WSL=0 / 1 forces it off / on.
wsl=${XEN_COMPOSE_WSL:-}
if [[ -z "$wsl" ]]; then wsl=0; [[ -e /dev/dxg && ! -d /dev/dri ]] && wsl=1; fi
if [[ "$wsl" == 1 ]]; then
  compose+=(-f compose.wsl.yaml)
  echo "docker.sh: WSL2 (/dev/dxg, no /dev/dri): adding compose.wsl.yaml (docs/wsl.md)" >&2
fi
if ((${#dirs[@]})); then
  over=.cache/compose.mounts.yaml
  {
    echo "# written by scripts/docker.sh: the checkpoint folders (read-only)"
    echo "services:"
    for s in server tools $([[ "$dev" == 1 ]] && echo launch); do
      echo "  $s:"
      echo "    volumes:"
      printf '%s\n' "${dirs[@]}" | sort -u | while read -r d; do echo "      - \"$d:$d:ro\""; done
    done
  } > "$over"
  compose+=(-f "$over")
fi
exec "${compose[@]}" "$@"
