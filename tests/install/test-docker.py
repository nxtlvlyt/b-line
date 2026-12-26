#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# Gap 8 of the UX review: the prebuilt Docker image recipe (docker/Dockerfile, compose.yaml, scripts/docker.sh,
# ci/release-artifacts.yml, docs/docker.md). Host only: no GPU, no docker daemon, no network, no sudo;
# nothing outside WORKDIR is written. scripts/docker.sh is run against a fake `docker` binary in a temp PATH (it logs
# the arguments and the environment it was given, then exits 0), so the checks are hermetic and deterministic.
#   PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/test-docker.py [WORKDIR]
# What it checks:
#   - docker/Dockerfile: the five OCI labels with their values, org.xenithium=1, ARG XEN_BUILD_REV=v1.0.0 and the
#     LICENSE/NOTICE copy in the runtime stage, no oneCCL (only the guard may mention it), and no
#     thinking-budget-host|launch exclusion (ctest -L host runs every host test);
#   - compose.yaml: image ${XEN_IMAGE:-ghcr.io/nxtlvlyt/b-line:latest}, the build: block still there for the opt-in
#     local build, the ui service (profiles ["ui"], loopback-only port, bline-ui.py command with the API key), the
#     shared hardening (cap_drop ALL, no-new-privileges, the user, the read-only api-key), no docker socket and no
#     $HOME mount anywhere, and `devices: []` on ui (the Web UI opens no card, so it must not inherit the anchor's
#     /dev/dri, which WSL2 does not have);
#   - scripts/install-deps.sh: python3 in common=(...), so the runtime image (and a host --runtime install) carries the
#     interpreter the ui service runs bline-ui.py with;
#   - ci/release-artifacts.yml: exists, triggers on v* tags and workflow_dispatch, references
#     ghcr.io/nxtlvlyt/b-line, build-release.sh and the runner GITHUB_TOKEN, packs bmg (e223,e222,e211) and b60
#     (e211), checks SHA256SUMS + bline-engine-fetch.py validate, builds --target runtime with XEN_BUILD_REV, checks
#     the labels and LICENSE/NOTICE, checks python3 + bline-ui.py inside the built image, pushes :<tag> (and
#     :latest on non-prerelease tags), and has zero hardcoded secrets;
#   - the rendered compose config (`docker compose -f compose.yaml -f compose.wsl.yaml --profile ui config`, the
#     compose plugin only, no daemon): the ui service has no /dev/dri device on the WSL2 route either;
#   - scripts/docker.sh against the fake docker: pull, up -d server, --profile ui up -d, build/down/logs passthrough,
#     XEN_COMPOSE_DEV=1 still uses compose.dev.yaml, the XEN_IMAGE override reaches docker's environment,
#     XEN_COMPOSE_WSL=1 adds compose.wsl.yaml (0 keeps it out), and ./api-key is made once mode 600 and never
#     printed to stdout, stderr or the docker call log; ./.bline-home is pre-created by the script (your folder,
#     not root's) before `docker compose` is called, and docs/docker.md says so;
#   - environment note (not graded): what `docker info` and podman allow on this host without sudo.
import os, re, shutil, stat, subprocess, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
WORK = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else os.path.join("/tmp", "c622-docker"))
os.makedirs(WORK, exist_ok=True)
PASS = FAIL = 0
_n = [0]


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        text = detail if isinstance(detail, str) else str(detail)
        print("FAIL  %s%s" % (name, ("\n      " + text.strip().replace("\n", "\n      ")) if text else ""))


def read(rel):
    with open(os.path.join(REPO, rel)) as f:
        return f.read()


df = read("docker/Dockerfile")
cy = read("compose.yaml")
ds = read("scripts/docker.sh")
wf_path = os.path.join(REPO, "ci", "release-artifacts.yml")
wf = open(wf_path).read() if os.path.isfile(wf_path) else ""

# ---- docker/Dockerfile ---------------------------------------------------------------------------------------------
runtime = df[df.index("FROM ${BASE} AS runtime"):] if "FROM ${BASE} AS runtime" in df else ""
oci = {
    "org.opencontainers.image.title": "B-Line",
    "org.opencontainers.image.description": "B-Line, built on Niluthon's Xenithium",
    "org.opencontainers.image.source": "https://github.com/nxtlvlyt/b-line",
    "org.opencontainers.image.licenses": "Apache-2.0",
    "org.opencontainers.image.version": "${XEN_BUILD_REV}",
}
for k, v in sorted(oci.items()):
    check("Dockerfile: OCI label %s=\"%s\"" % (k, v), ('%s="%s"' % (k, v)) in df, df)
check("Dockerfile: LABEL org.xenithium=1 kept", "LABEL org.xenithium=1" in df, df)
check("Dockerfile: runtime stage accepts ARG XEN_BUILD_REV=v1.0.0", "ARG XEN_BUILD_REV=v1.0.0" in runtime, runtime)
check("Dockerfile: runtime stage copies LICENSE and NOTICE into /opt/xenithium/",
      "COPY LICENSE NOTICE /opt/xenithium/" in runtime, runtime)
ccl = [l for l in df.splitlines() if "ccl" in l.lower()]
check("Dockerfile: no oneCCL (only comments and the failing guard may mention it)",
      all(l.strip().startswith("#") or "must not be in this image" in l for l in ccl) and ccl, ccl)
check("Dockerfile: no thinking-budget-host exclusion", "thinking-budget" not in df, df)
check("Dockerfile: no launch exclusion", not re.search(r"(?<![A-Za-z])launch(?![A-Za-z])", df), df)
ctest_lines = [l for l in df.splitlines() if "ctest " in l]
check("Dockerfile: no ctest -E/-R exclusion and no 'known branch host test failure' note",
      ctest_lines and all("-E" not in l and "-R" not in l for l in ctest_lines) and "known branch host test failure" not in df, df)
check("Dockerfile: ctest --test-dir build -L host --output-on-failure runs every host test (once)",
      df.count("ctest --test-dir build -L host --output-on-failure") == 1, df)
check("Dockerfile: stages bline-* symlinks (bline-server, bline-bench) into /stage/build/",
      "-type l" in df and "-name 'bline-*'" in df, df)
check("Dockerfile: runtime stage verifies build/bline-server and build/xenithium-server",
      "test -x build/bline-server && test -x build/xenithium-server" in runtime, runtime)
check("Dockerfile: serializes Ninja link pool and excludes raw check/xrv GPU test binaries from /stage/build/",
      "-DCMAKE_JOB_POOLS=link=1 -DCMAKE_JOB_POOL_LINK=link" in df
      and "! -name 'xenithium-check-*'" in df and "! -name 'xenithium-xrv-*'" in df, df)

# ---- compose.yaml --------------------------------------------------------------------------------------------------
check("compose.yaml: image ${XEN_IMAGE:-ghcr.io/nxtlvlyt/b-line:latest}",
      "image: ${XEN_IMAGE:-ghcr.io/nxtlvlyt/b-line:latest}" in cy, cy)
check("compose.yaml: the build: block stays for the opt-in local build (runtime target)",
      "dockerfile: docker/Dockerfile" in cy and "target: runtime" in cy and "context: ." in cy, cy)
ui = cy[cy.index("\n  ui:"):] if "\n  ui:" in cy else ""
check("compose.yaml: ui service under profiles [\"ui\"]", 'profiles: ["ui"]' in ui, ui)
for frag in ("python3", "-I", "scripts/bline-ui.py", "--listen", "0.0.0.0:${XEN_UI_PORT:-8001}",
             "--backend", "http://server:${XEN_PORT:-8000}", "--key-file", "/run/xen/api-key",
             "--api-base", "http://127.0.0.1:${XEN_PORT:-8000}/v1"):
    check("compose.yaml: ui command carries %r" % frag, ('"%s"' % frag) in ui, ui)
check("compose.yaml: ui port published on 127.0.0.1 only",
      '"127.0.0.1:${XEN_UI_PORT:-8001}:${XEN_UI_PORT:-8001}"' in ui, ui)
check("compose.yaml: ui depends_on the server", "depends_on:" in ui and "- server" in ui, ui)
check("compose.yaml: ui has devices: [] (it overrides the anchor's /dev/dri; the Web UI opens no card)",
      re.search(r"(?m)^\s{4}devices: \[\]\s*$", ui) is not None, ui)
check("compose.yaml: cap_drop ALL kept (shared anchor)", "cap_drop:" in cy and "- ALL" in cy, cy)
check("compose.yaml: no-new-privileges:true kept", "no-new-privileges:true" in cy, cy)
check("compose.yaml: the host user kept (user:)", 'user: "${XEN_UID:-1000}:${XEN_GID:-1000}"' in cy, cy)
check("compose.yaml: the API key is mounted read-only (/run/xen/api-key)",
      "${XEN_API_KEY_FILE:-./api-key}:/run/xen/api-key:ro" in cy, cy)
check("compose.yaml: never mounts the host docker socket", "docker.sock" not in cy, cy)
check("compose.yaml: never mounts $HOME",
      not re.search(r"(?m)^\s*-\s+[^\n]*\$\{?HOME", cy), cy)

# ---- scripts/install-deps.sh (what the runtime image installs) ------------------------------------------------------
idp = read("scripts/install-deps.sh")
common = re.search(r"(?m)^common=\(([^)]*)\)", idp)
check("install-deps.sh: common=(...) exists", common is not None, idp)
check("install-deps.sh: python3 is in common=(...) (the ui service runs python3 scripts/bline-ui.py; a minimal "
      "ubuntu:26.04 base has no python3 and --no-install-recommends does not add it)",
      common is not None and "python3" in common.group(1).split(), common.group(1) if common else idp)
check("install-deps.sh: python3 comes from Ubuntu's archive, so it is NOT pinned in docker/deps.lock",
      not re.search(r"(?m)^python3\s", read("docker/deps.lock")), read("docker/deps.lock"))

# ---- ci/release-artifacts.yml -------------------------------------------------------------------------------------
check("release-artifacts.yml exists", os.path.isfile(wf_path), wf_path)
check("workflow: triggers on push tags v* and workflow_dispatch",
      "tags: ['v*']" in wf and "workflow_dispatch:" in wf, wf)
check("workflow: permissions are exactly contents: write and packages: write",
      re.search(r"(?m)^permissions:\n  contents: write\n  packages: write\n", wf) is not None, wf)
for ref in ("ghcr.io/nxtlvlyt/b-line", "build-release.sh", "GITHUB_TOKEN", "${{ github.token }}",
            "--build-arg \"XEN_BUILD_REV=", "--target runtime", "sha256sum -c SHA256SUMS",
            "bline-engine-fetch.py validate", "gh release upload", "--variant bmg", "--pci-ids e223,e222,e211",
            "--variant b60", "--pci-ids e211", "org.opencontainers.image", "LICENSE", "NOTICE", ":latest"):
    check("workflow: references %r" % ref, ref in wf, wf)
check("workflow: :latest only on non-prerelease tags (the *-*) case)",
      re.search(r"(?m)\s+\*-\*\)", wf) is not None and "no :latest" in wf, wf)
check("workflow: the built image is checked for python3 + bline-ui.py (the ui service's interpreter and script)",
      'docker run --rm --entrypoint python3 "$img" -I scripts/bline-ui.py --help' in wf
      and "python3 + bline-ui.py OK" in wf, wf)
secret_like = re.compile(r"(?i)\b(password|passwd|secret|token|api[_-]?key)\b\s*[:=]\s*['\"]?[A-Za-z0-9_+/.\-]{12,}")
hits = [l for l in wf.splitlines() if secret_like.search(l)]
check("workflow: zero hardcoded secrets (no literal value behind a secret-like name)", not hits, hits)
check("workflow: disables BuildKit provenance/SBOM attestations so GHCR receives a single labeled manifest",
      "--provenance=false" in wf and "--sbom=false" in wf, wf)

# ---- .github/workflows/docker-image.yml ----------------------------------------------------------------------------
ghwf_path = os.path.join(REPO, ".github", "workflows", "docker-image.yml")
ghwf = open(ghwf_path).read() if os.path.isfile(ghwf_path) else ""
check(".github/workflows/docker-image.yml exists", os.path.isfile(ghwf_path), ghwf_path)
check("docker-image.yml: triggers on push tags v* and workflow_dispatch (with tag + publish inputs)",
      "tags: ['v*']" in ghwf and "workflow_dispatch:" in ghwf and "tag:" in ghwf and "publish:" in ghwf, ghwf)
check("docker-image.yml: permissions are contents: read and packages: write",
      re.search(r"(?m)^permissions:\n  contents: read\n  packages: write\n", ghwf) is not None, ghwf)
check("docker-image.yml: runs strictly on GitHub-hosted ubuntu-latest (no self-hosted)",
      "runs-on: ubuntu-latest" in ghwf and "self-hosted" not in ghwf, ghwf)
for ref in ("ghcr.io/nxtlvlyt/b-line", "DOCKER_BUILDKIT", "GITHUB_TOKEN", "${{ github.token }}",
            "--build-arg \"XEN_BUILD_REV=", "--build-arg \"XEN_LINK_JOBS=2\"", "--target runtime",
            "org.opencontainers.image", "LICENSE", "NOTICE", "build/bline-server", ":latest",
            "docker run --rm --entrypoint python3 \"$img\" -I scripts/bline-ui.py --help"):
    check("docker-image.yml: references %r" % ref, ref in ghwf, ghwf)
check("docker-image.yml: :latest only on canonical vX.Y.Z release tags (no prerelease or scratch tags)",
      re.search(r"(?m)\s+v\*-\*\)", ghwf) is not None
      and "v[0-9]*.[0-9]*.[0-9]*)" in ghwf
      and "^v[0-9]+\\.[0-9]+\\.[0-9]+$" in ghwf
      and "no :latest" in ghwf, ghwf)
gh_hits = [l for l in ghwf.splitlines() if secret_like.search(l)]
check("docker-image.yml: zero hardcoded secrets", not gh_hits, gh_hits)
check("docker-image.yml: disables BuildKit provenance/SBOM attestations so GHCR receives a single labeled manifest",
      "--provenance=false" in ghwf and "--sbom=false" in ghwf, ghwf)


# ---- c643 F16: the ui service keeps its chats on the host, and the release CI frees the runner's disk ----
ui_block = cy[cy.index("\n  ui:"):] if "\n  ui:" in cy else ""
for frag in ("--key-file-display", "./api-key", "--bline-home", "/bline-home", "--chat-storage", "disk"):
    check("compose.yaml: ui command carries %r" % frag, ('"%s"' % frag) in ui_block, ui_block)
check("compose.yaml: ui lists ./.bline-home:/bline-home under its own volumes: (the state folder on the host)",
      re.search(r"(?m)^\s*-\s+\./\.bline-home:/bline-home(\s|$|#)", ui_block) is not None, ui_block)
check("compose.yaml: ui STILL mounts the read-only api-key beside it (a volumes: block replaces the anchor's list)",
      "${XEN_API_KEY_FILE:-./api-key}:/run/xen/api-key:ro" in ui_block, ui_block)
check("compose.yaml: ui keeps every mount it inherits from the anchor (.:/work, ./models, ./.cache)",
      all(s in ui_block for s in (".:/work", "./models:/opt/xenithium/models", "./.cache:/opt/xenithium/.cache")),
      ui_block)
check("compose.yaml: ui still has devices: [] and its loopback port after the volumes: block",
      re.search(r"(?m)^\s{4}devices: \[\]\s*$", ui_block) is not None
      and '"127.0.0.1:${XEN_UI_PORT:-8001}:${XEN_UI_PORT:-8001}"' in ui_block, ui_block)

try:
    import yaml
except ImportError:
    yaml = None
    print("INFO  PyYAML is not installed here: the parsed compose.yaml / workflow checks below are skipped")
if yaml is not None:
    doc = yaml.safe_load(cy)
    ui_svc = (doc.get("services") or {}).get("ui") or {}
    cmd = ui_svc.get("command") or []
    vols = ui_svc.get("volumes") or []

    def _flag(name):
        return cmd[cmd.index(name) + 1] if name in cmd and cmd.index(name) + 1 < len(cmd) else None

    check("compose.yaml (parsed): ui --key-file-display ./api-key, --bline-home /bline-home, --chat-storage disk",
          _flag("--key-file-display") == "./api-key" and _flag("--bline-home") == "/bline-home"
          and _flag("--chat-storage") == "disk", cmd)
    check("compose.yaml (parsed): ui volumes hold the host state folder AND the read-only key mount",
          "./.bline-home:/bline-home" in vols
          and "${XEN_API_KEY_FILE:-./api-key}:/run/xen/api-key:ro" in vols, vols)
    check("compose.yaml (parsed): ui devices is still an empty list (no /dev/dri inherited)",
          ui_svc.get("devices") == [], ui_svc.get("devices"))
    wfdoc = yaml.safe_load(wf)
    steps = ((wfdoc.get("jobs") or {}).get("docker-image") or {}).get("steps") or []
    names = [s.get("name") for s in steps if isinstance(s, dict)]
    check("workflow (parsed): docker-image frees runner disk space BEFORE it builds the runtime image",
          "Free runner disk space" in names and "Build the runtime image" in names
          and names.index("Free runner disk space") < names.index("Build the runtime image"), names)
    cleanup = next((s for s in steps if isinstance(s, dict) and s.get("name") == "Free runner disk space"), {})
    crun = cleanup.get("run") or ""
    check("workflow (parsed): the cleanup step drops dotnet/ghc/android/CodeQL (|| true) and prints df -h",
          all(s in crun for s in ("sudo rm -rf /usr/share/dotnet", "/opt/ghc", "/usr/local/lib/android",
                                  "/opt/hostedtoolcache/CodeQL", "|| true", "df -h")), crun)
    bad_run = []
    for job_name, job in ((wfdoc.get("jobs") or {})).items():
        for i, s in enumerate((job.get("steps") or [])):
            if isinstance(s, dict) and isinstance(s.get("run"), str):
                p = subprocess.run(["bash", "-n"], input=s["run"], capture_output=True, text=True, timeout=30)
                if p.returncode != 0:
                    bad_run.append("%s step %d: %s" % (job_name, i, (p.stderr or "").strip()))
    check("workflow (parsed): every run: block in the file passes bash -n", not bad_run, bad_run)
    ghdoc = yaml.safe_load(ghwf)
    gh_steps = ((ghdoc.get("jobs") or {}).get("docker-image") or {}).get("steps") or []
    gh_names = [s.get("name") for s in gh_steps if isinstance(s, dict)]
    check("docker-image.yml (parsed): frees runner disk space BEFORE building runtime image",
          "Free runner disk space" in gh_names and "Build the runtime image" in gh_names
          and gh_names.index("Free runner disk space") < gh_names.index("Build the runtime image"), gh_names)
    gh_bad_run = []
    for job_name, job in ((ghdoc.get("jobs") or {})).items():
        check("docker-image.yml (parsed): job %s runs-on ubuntu-latest" % job_name,
              job.get("runs-on") == "ubuntu-latest", job.get("runs-on"))
        for i, s in enumerate((job.get("steps") or [])):
            if isinstance(s, dict) and isinstance(s.get("run"), str):
                p = subprocess.run(["bash", "-n"], input=s["run"], capture_output=True, text=True, timeout=30)
                if p.returncode != 0:
                    gh_bad_run.append("%s step %d: %s" % (job_name, i, (p.stderr or "").strip()))
    check("docker-image.yml (parsed): every run: block passes bash -n", not gh_bad_run, gh_bad_run)

dm_f16 = read("docs/docker.md")
check("docs/docker.md: the ui section names the host key path ./api-key and the ./.bline-home disk chat store",
      "--key-file-display ./api-key" in dm_f16 and "./.bline-home" in dm_f16
      and "--chat-storage disk" in dm_f16 and "mkdir -p ./.bline-home" in dm_f16, dm_f16[-1200:])
_bh = dm_f16.find("mkdir -p ./.bline-home")
check("docs/docker.md: says scripts/docker.sh pre-creates ./.bline-home for your user, and the manual mkdir -p is only for plain `docker compose`",
      _bh >= 0 and "scripts/docker.sh" in dm_f16[max(0, _bh - 600):_bh]
      and "owned by your user" in dm_f16 and "plain `docker compose`" in dm_f16, dm_f16[max(0, _bh - 600):_bh + 300])


# ---- the rendered compose config: no /dev/dri on the ui service, WSL2 route included (compose plugin, no daemon) ----
def compose_render():
    """The `ui:` block of `docker compose -f compose.yaml -f compose.wsl.yaml --profile ui config` (no daemon needed)."""
    try:
        r = subprocess.run(["docker", "compose", "-f", "compose.yaml", "-f", "compose.wsl.yaml",
                            "--profile", "ui", "config"], cwd=REPO, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, str(e)
    if r.returncode != 0:
        return None, (r.stderr or r.stdout).strip()
    lines = r.stdout.splitlines()
    if "  ui:" not in lines:
        return None, "no `  ui:` service in the rendered config"
    block = []
    for line in lines[lines.index("  ui:") + 1:]:
        if line.startswith("  ") and not line.startswith("    "):
            break
        block.append(line)
    return "\n".join(block), r.stdout


rendered, full = compose_render()
if rendered is None:
    print("INFO  compose config render not runnable on this host (no docker compose plugin): %s" % full.splitlines()[:1])
else:
    check("compose config (compose.yaml + compose.wsl.yaml, --profile ui): the ui service has no /dev/dri device",
          "/dev/dri" not in rendered, rendered)
    check("compose config: the ui service keeps its loopback port and its python3 bline-ui.py command",
          "8001" in rendered and "bline-ui.py" in rendered and "python3" in rendered, rendered)
    check("compose config: the server still gets the WSL2 GPU device /dev/dxg (only ui lost its device)",
          "/dev/dxg" in full, full)

# ---- scripts/docker.sh against a fake docker -----------------------------------------------------------------------
MIRROR = os.path.join(WORK, "mirror")
shutil.rmtree(MIRROR, ignore_errors=True)
os.makedirs(os.path.join(MIRROR, "scripts"))
shutil.copyfile(os.path.join(REPO, "scripts", "docker.sh"), os.path.join(MIRROR, "scripts", "docker.sh"))
BIN = os.path.join(WORK, "bin")
os.makedirs(BIN, exist_ok=True)
with open(os.path.join(BIN, "docker"), "w") as f:
    f.write("#!/usr/bin/env bash\n"
            'printf \'ARGS: %s\\n\' "$*" >> "${FAKE_DOCKER_LOG:?FAKE_DOCKER_LOG unset}"\n'
            '[[ -d .bline-home ]] && printf \'BLINE_HOME_AT_CALL: directory\\n\' >> "${FAKE_DOCKER_LOG}"\n'
            "for v in XEN_IMAGE XEN_UID XEN_GID XEN_RENDER_GID XEN_VIDEO_GID; do\n"
            '  printf \'ENV %s=%s\\n\' "$v" "${!v-}" >> "${FAKE_DOCKER_LOG}"\n'
            "done\n"
            "exit 0\n")
os.chmod(os.path.join(BIN, "docker"), 0o755)
HOME = os.path.join(WORK, "home")
os.makedirs(HOME, exist_ok=True)


def run_docker(args, **kw):
    _n[0] += 1
    log = os.path.join(WORK, "docker-call-%02d.log" % _n[0])
    env = {"PATH": BIN + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": HOME, "LANG": "C", "FAKE_DOCKER_LOG": log}
    env.update({k: v for k, v in kw.items() if v is not None})
    r = subprocess.run(["bash", os.path.join(MIRROR, "scripts", "docker.sh")] + args,
                       cwd=MIRROR, env=env, capture_output=True, text=True, timeout=60)
    got = open(log).read() if os.path.exists(log) else ""
    return r, got


keyfile = os.path.join(MIRROR, "api-key")
r, log = run_docker(["pull"], XEN_COMPOSE_WSL="0")
check("docker.sh pull: exit 0 and `docker compose -f compose.yaml pull`", r.returncode == 0 and "ARGS: compose -f compose.yaml pull" in log, r.stdout + r.stderr + log)
check("docker.sh pull: made ./api-key once (said on stderr)", os.path.isfile(keyfile) and "made ./api-key" in r.stderr, r.stderr)
if os.path.isfile(keyfile):
    key = open(keyfile).read()
    check("docker.sh: ./api-key created mode 600", stat.S_IMODE(os.stat(keyfile).st_mode) == 0o600, oct(stat.S_IMODE(os.stat(keyfile).st_mode)))
    check("docker.sh: the api-key value never printed (stdout, stderr or the docker call log)",
          key and key not in r.stdout and key not in r.stderr and key not in log, "key leaked")
else:
    check("docker.sh: ./api-key created mode 600", False, "no api-key")
    check("docker.sh: the api-key value never printed (stdout, stderr or the docker call log)", False, "no api-key")
check("docker.sh pull: no XEN_IMAGE in the environment by default (compose's own default applies)", "ENV XEN_IMAGE=\n" in log, log)

r, log = run_docker(["up", "-d", "server"], XEN_COMPOSE_WSL="0")
check("docker.sh up -d server: exit 0, passthrough, no second api-key message",
      r.returncode == 0 and "ARGS: compose -f compose.yaml up -d server" in log and "made ./api-key" not in r.stderr,
      r.stdout + r.stderr + log)
if os.path.isfile(keyfile):
    check("docker.sh: a second run keeps the same api-key", open(keyfile).read() == key, "key changed")

r, log = run_docker(["--profile", "ui", "up", "-d"], XEN_COMPOSE_WSL="0")
check("docker.sh --profile ui up -d: passthrough `compose -f compose.yaml --profile ui up -d`",
      r.returncode == 0 and "ARGS: compose -f compose.yaml --profile ui up -d" in log, r.stdout + r.stderr + log)

r, log = run_docker(["pull"], XEN_COMPOSE_WSL="0", XEN_IMAGE="registry.example.test/b-line:dev-1")
check("docker.sh: the XEN_IMAGE override reaches the docker call's environment",
      r.returncode == 0 and "ENV XEN_IMAGE=registry.example.test/b-line:dev-1\n" in log, log)

r, log = run_docker(["up", "-d", "server"], XEN_COMPOSE_WSL="1")
check("docker.sh XEN_COMPOSE_WSL=1: adds compose.wsl.yaml and says so (WSL2)",
      r.returncode == 0 and "-f compose.wsl.yaml" in log and "WSL2" in r.stderr, r.stdout + r.stderr + log)
r, log = run_docker(["up", "-d", "server"], XEN_COMPOSE_WSL="0")
check("docker.sh XEN_COMPOSE_WSL=0: compose.wsl.yaml stays out",
      r.returncode == 0 and "compose.wsl.yaml" not in log, log)
check("scripts/docker.sh: WSL2 detection wired to /dev/dxg with no /dev/dri, XEN_COMPOSE_WSL forces it",
      "/dev/dxg" in ds and "! -d /dev/dri" in ds and "XEN_COMPOSE_WSL" in ds, ds)

r, log = run_docker(["build"], XEN_COMPOSE_WSL="0")
check("docker.sh build still passes through (the opt-in local build)", r.returncode == 0 and "ARGS: compose -f compose.yaml build" in log, r.stdout + r.stderr + log)
r, log = run_docker(["down"], XEN_COMPOSE_WSL="0")
check("docker.sh down still passes through", r.returncode == 0 and "ARGS: compose -f compose.yaml down" in log, r.stdout + r.stderr + log)
r, log = run_docker(["logs", "-f", "server"], XEN_COMPOSE_WSL="0")
check("docker.sh logs -f server still passes through", r.returncode == 0 and "ARGS: compose -f compose.yaml logs -f server" in log, r.stdout + r.stderr + log)
r, log = run_docker(["up", "-d", "server"], XEN_COMPOSE_DEV="1")
check("docker.sh XEN_COMPOSE_DEV=1 still uses compose.dev.yaml (the dev path is not broken)",
      r.returncode == 0 and "-f compose.dev.yaml" in log and "DEVELOPMENT ONLY" in r.stderr, r.stdout + r.stderr + log)

# ---- N5: ./.bline-home is pre-created by docker.sh (compose.yaml mounts it for --profile ui) -------------------------
mkdir_line = next((line for line in ds.splitlines() if line.startswith("mkdir -p")), "")
check("scripts/docker.sh: the pre-create `mkdir -p` line names .bline-home beside .cache and build/launch",
      ".bline-home" in mkdir_line and ".cache" in mkdir_line and "build/launch" in mkdir_line, mkdir_line)
FRESH = os.path.join(WORK, "fresh-bline-home")
shutil.rmtree(FRESH, ignore_errors=True)
os.makedirs(os.path.join(FRESH, "scripts"))
shutil.copyfile(os.path.join(REPO, "scripts", "docker.sh"), os.path.join(FRESH, "scripts", "docker.sh"))
_n[0] += 1
fresh_log = os.path.join(WORK, "docker-call-%02d.log" % _n[0])
fresh_env = {"PATH": BIN + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": HOME, "LANG": "C",
             "FAKE_DOCKER_LOG": fresh_log, "XEN_COMPOSE_WSL": "0"}
fr = subprocess.run(["bash", os.path.join(FRESH, "scripts", "docker.sh"), "up", "-d"],
                    cwd=FRESH, env=fresh_env, capture_output=True, text=True, timeout=60)
bhome = os.path.join(FRESH, ".bline-home")
check("docker.sh in a brand-new folder: creates ./.bline-home as a directory (nothing root-owned for the ui service)",
      fr.returncode == 0 and os.path.isdir(bhome), "rc=%s %s %s" % (fr.returncode, bhome, fr.stderr))
fresh_log_text = open(fresh_log).read() if os.path.exists(fresh_log) else ""
check("docker.sh: ./.bline-home is already there when `docker compose` is called (the fake docker saw the directory)",
      "ARGS: compose -f compose.yaml up -d" in fresh_log_text and "BLINE_HOME_AT_CALL: directory" in fresh_log_text,
      fresh_log_text)

# ---- docs ------------------------------------------------------------------------------------------------------------
dm = read("docs/docker.md")
check("docs/docker.md: the prebuilt pull, the ui profile, the opt-in build, the WSL2 note and the credit",
      all(s in dm for s in ("ghcr.io/nxtlvlyt/b-line", "scripts/docker.sh pull", "--profile ui",
                            "scripts/docker.sh build", "wsl.md", "Niluthon's Xenithium")), dm)
wsl = read("docs/wsl.md")
check("docs/wsl.md: the pull route skips local compiling (pull && up -d server)",
      "scripts/docker.sh pull && scripts/docker.sh up -d server" in wsl and "no local compiling" in wsl, wsl)

# ---- this host's docker/podman (environment note, not graded; never sudo) -------------------------------------------
try:
    r = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=30)
    why = (r.stderr or r.stdout).strip().splitlines()
    print("INFO  docker info without sudo on this host: rc=%d%s" % (r.returncode, (": " + why[0]) if why else ""))
except (OSError, subprocess.TimeoutExpired) as e:
    print("INFO  docker info without sudo on this host: not runnable (%s)" % e)
print("INFO  podman on this host: %s" % (shutil.which("podman") or "not found"))

print("test-docker: %d checks, %d failed" % (PASS + FAIL, FAIL))
sys.exit(1 if FAIL else 0)
