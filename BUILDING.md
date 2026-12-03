# Native riscv64 Build of Bibit Filesearch

[English (primary)](BUILDING.md) | [简体中文](BUILDING.zh-CN.md)

This document explains how to build `bibit-filesearch` (the local file search service) and its Debian package on `riscv64` Bianbu Desktop. The first version supports only native riscv64 builds. Cross-compilation is not supported.

> **Version and status**
>
> - `pyproject.toml` version: `0.1.0` (source component version, not the package version)
> - Dependency list: `requirements.txt`
>
> Do not edit `debian/changelog` just to match a release: a package built from the current source can sort below what a device already has installed.

## 1. Supported environment and tools

| Item | Requirement |
| --- | --- |
| Architecture / OS | `riscv64`, Bianbu Desktop |
| Python | source `>=3.11` (`pyproject.toml`); the DEB pins `python3.14` and depends on `python3.14-venv` |
| C++ | `g++` (C++17) |
| ONNX runtime | `spacemit-onnxruntime` (baseline 2.0.7+2) |
| Debian | `debhelper-compat (= 13)`, `dpkg-dev` |
| Runtime deps | `ca-certificates`, `curl`, `file`, `python3.14`, `python3.14-venv`, `spacemit-onnxruntime`, `systemd` |
| Gateway (semantic search) | `http://127.0.0.1:18790`, `POST /v1/embed/embeddings` |

`spacemit-onnxruntime` is both a build dependency and a runtime dependency. This document targets **2.0.7+2**; higher versions such as 2.0.8 may move the headers or libraries, so do not assume compatibility.

## 2. Getting the source

```bash
git clone https://github.com/spacemit-com/bibit-filesearch.git
cd bibit-filesearch
git switch main
git rev-parse HEAD
git status --porcelain   # expected: empty
```

The repository is public, so the clone needs no account. To pin a source version, check out a tag or a commit you choose and record `git rev-parse HEAD`; the version you get is whatever that checkout contains.

## 3. System dependencies

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential g++ git curl ca-certificates \
  python3.14 python3.14-venv python3-pip \
  spacemit-onnxruntime debhelper dpkg-dev
```

`spacemit-onnxruntime` ships `libonnxruntime.so`, `libspacemit_ep.so` and the headers in `/usr/include` and `/usr/lib`. The OCR helper compile line below assumes those two paths; adjust if your layout differs.

Confirm the build dependencies are complete with one command:

```bash
dpkg-checkbuilddeps && echo OK
```

## 4. Building from the source tree

Python side:

```bash
python3.14 -m venv .venv
.venv/bin/pip install 'pymupdf<2' \
  -i https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple \
  -e '.[dev]'
# or run directly:
PYTHONPATH=src .venv/bin/python -m bibit_filesearch.main serve --port 18700
```

Use `python3.14` explicitly, with `python3.14-venv` from section 3: `python3` may resolve to a different interpreter than the one used for packaging and testing. Every later command should use `.venv/bin/python` rather than the system `python`.

Both indexes are required:

- `-i` points at the SpaceMiT private source — riscv64 wheels for `pymupdf`, `numpy`, `jieba` and similar exist only there;
- `--extra-index-url` points at the public index — the private source lacks `python-docx>=1.1` (its highest is `0.8.11`), so `-i` alone fails with `No matching distribution found for python-docx>=1.1`.

The `'pymupdf<2'` constraint must be given explicitly: the public index carries `pymupdf` 2.x, but only as a source tarball (about 89 MB), so pip picks the highest version and stalls building 2.1 locally. The private source provides the riscv64 wheel for `pymupdf 1.28.2`.

This command installs only the dependencies declared in `pyproject.toml`. That list omits **both** `openpyxl` (required by `.xlsx` parsing in `src/bibit_filesearch/parser.py`) **and** the three OCR packages (`rapidocr`, `onnxruntime`, `opencv-python-headless`). All four live only in `requirements.txt`, which the deb's `postinst` installs. From the source tree, also install `requirements.txt` when you need `.xlsx` support or OCR.

C++ OCR EP helper:

```bash
g++ -O2 -std=c++17 packaging/ocr-ep/ep_worker.cpp \
  -I/usr/include -L/usr/lib \
  -lonnxruntime -lspacemit_ep -Wl,-rpath,/usr/lib \
  -o packaging/ocr-ep/ep_worker
```

After compiling, confirm all dependencies resolve — no `not found` entries:

```bash
file packaging/ocr-ep/ep_worker    # expected: ELF 64-bit LSB, UCB RISC-V, double-float ABI
ldd  packaging/ocr-ep/ep_worker | grep -c 'not found'    # expected: 0
```

Notes:

- The OCR dependencies in `requirements.txt` are `rapidocr` + `onnxruntime` + `opencv-python-headless`. `rapidocr` bundles the PP-OCRv6 det / cls / rec ONNX models (about 30 MB total: det 9.5, rec 20.3, cls 0.6) inside the wheel — **no network download needed**.
- `onnxruntime` and `opencv-python-headless` have no official PyPI wheels for riscv64. Only the SpaceMiT private index provides cp314 builds; see section 5.
- Without `libspacemit_ep.so`, OCR still runs on pure CPU (slower). If `ep_worker` is missing or its libraries are incomplete, `postinst` only warns; installation is not blocked.

## 5. Building the Debian package

```bash
dpkg-buildpackage -us -uc -b
```

`debian/rules` does three things: compile `packaging/ocr-ep/ep_worker`; install `src/`, `pyproject.toml`, `requirements.txt`, `packaging/config.yaml` (landing as `/opt/bibit-filesearch/config.yaml`) and `ocr-ep/ep_worker` into `/opt/bibit-filesearch`; install the user unit plus the global `default.target.wants` link. shlibs and dwz scanning are explicitly skipped.

Output (written to the **parent** of the source directory, not into it). The version comes from `debian/changelog`; on `main` that is currently `0.1.34~test1`:

```text
../bibit-filesearch_<package-version>_<arch>.deb
```

`dpkg-buildpackage` puts the artifacts in the parent directory by default, next to `.changes` and `.buildinfo`. Confirm with `ls ../bibit-filesearch_*.deb`; the install commands below derive the file name from `dpkg-parsechangelog`.

**Packaging emits one known warning:**

```text
dpkg-gencontrol: warning: Depends field of package bibit-filesearch:
substitution variable ${shlibs:Depends} used, but is not defined
```

`debian/control` references `${shlibs:Depends}` while `debian/rules` leaves `override_dh_shlibdeps` empty. This has no functional impact today: the libraries `ep_worker` needs (`libonnxruntime.so.1`, `libspacemit_ep.so.2`) are provided by `spacemit-onnxruntime` and are already declared explicitly in `Depends`. Left in place, the warning will mask genuinely missing dependencies later, so it should be fixed separately.

**Version caveat**: `~test1` sorts *below* the release version `0.1.34` in Debian version ordering. Installing this package on a machine that already has `0.1.34` or newer makes `dpkg` report a `downgrading` and overwrite with the lower version. This package is meant for clean test machines only.

### 5.1 Where the Python dependencies are actually installed

Python dependencies are **not installed at build time — they are installed by `postinst` at install time**: `postinst` creates `/opt/bibit-filesearch/.venv` and installs `requirements.txt` from the internal private PyPI index. The build machine does not need access to that index; the target machine must reach it at install time, or have a wheel cache prepared.

The private index URL is the `PIP_INDEX` variable inside `debian/postinst`. Whether that index is reachable, and which packages it carries, depends on the deployment environment and is **not verified from this repository**; do not assume it is reachable or that it holds any particular wheel. The `postinst` installs the whole of `requirements.txt` from that single index: it passes only `-i`, with no extra public index and no editable/pyproject resolution. This is not the same as the source-tree install in section 4, which uses two indexes, `-e '.[dev]'`, and deliberately leaves out `openpyxl` and OCR.

If the target machine cannot reach that index, prepare a wheel set covering the full `requirements.txt` for **cp314 + riscv64** and install from a local index — not only `onnxruntime` and `opencv-python-headless`. Those two have no public riscv64 wheels, but other entries such as `pymupdf`, `numpy` and `jieba` may also only be available as cp314/riscv64 wheels from that private source.

## 6. Package contents

| Path | Contents |
| --- | --- |
| `/opt/bibit-filesearch/src` | Python sources |
| `/opt/bibit-filesearch/{pyproject.toml,requirements.txt,config.yaml}` | Metadata and the factory config template (`config.yaml` comes from `packaging/config.yaml`) |
| `/opt/bibit-filesearch/ocr-ep/ep_worker` | C++ OCR EP helper |
| `/opt/bibit-filesearch/.venv` | venv **created by postinst** |
| `/usr/lib/systemd/user/bibit-filesearch.service` | Per-user service |
| `/usr/lib/systemd/user/default.target.wants/bibit-filesearch.service` | Global enable link |

## 7. Installing, configuring, service and port

```bash
VERSION=$(dpkg-parsechangelog -S Version)
ARCH=$(dpkg --print-architecture)
DEB="../bibit-filesearch_${VERSION}_${ARCH}.deb"
ls -l "$DEB"

# Guard against an accidental downgrade before installing
installed_version=$(dpkg-query -W -f='${Version}' bibit-filesearch 2>/dev/null || true)
if [ -n "$installed_version" ] && dpkg --compare-versions "$VERSION" lt "$installed_version"; then
  printf '%s\n' 'A newer version is installed; skipping installation.'
else
  sudo apt install "$DEB" && systemctl --user status bibit-filesearch.service
fi
```

To actually stop the running service (for example before changing its user config), use an explicit `stop` and confirm the unit is no longer active; `restart` is not a stop:

```bash
systemctl --user stop bibit-filesearch.service
systemctl --user is-active bibit-filesearch.service   # expected: inactive
systemctl --user start bibit-filesearch.service       # start it again
systemctl --user restart bibit-filesearch.service     # or restart after a config change
```

The install command uses `../` because the deb lands in the parent of the source directory (see section 5). If you have changed directory, adjust `DEB`; writing `./bibit-filesearch_...deb` fails with "Unsupported file given on command line" because the file is not there.

- Per-user service: `ConditionUser=!@system` excludes system accounts; `ExecStart=/opt/bibit-filesearch/.venv/bin/python -m bibit_filesearch.main serve`. Do not start it as root or a greeter account.
- Port is derived from the UID: uid < 1000 → `18700`; uid ≥ 1000 → `18700 + (uid - 1000)`. `packaging/config.yaml` has no `server.port` key — the listening port comes only from the UID derivation; the `server` section of `config.yaml` only configures `host` and `cors_origins`.
- User config: `~/.config/bibit-filesearch/config.yaml` (the single authority; only this file is read at runtime). `/opt/bibit-filesearch/config.yaml` is just the factory template.
- Data: `~/.local/share/bibit-filesearch/filesearch.db`.
- Default index directory: `~/Documents`. `index_dirs` in `config.yaml` ships as an empty list and the runtime fills in that path on first start.
- Gateway: `models.embed.url = http://127.0.0.1:18790`, model `qwen3-embedding-0.6b-q4_0`, `POST /v1/embed/embeddings`, model load via `POST /v1/embed/models/load`.

### 7.1 Actual postinst side effects

Know these before installing; `postinst` will:

1. Create `/opt/bibit-filesearch/.venv` and install `requirements.txt` from the private PyPI index — **a network access point during install**.
2. For every logged-in non-root user under `/run/user/*/`: `systemctl --user disable` the stale link, `daemon-reload`, then `restart --no-block`.
3. Run `ldd` on `ocr-ep/ep_worker` and **actually execute one** PP-OCR inference on a small built-in image. Failure only warns; installation is not blocked.
4. Not touch the Gateway; it only calls the embed endpoint at runtime.

`postinst` does not touch user data: `/opt/bibit-filesearch/src` ships inside the package and is replaced wholesale on upgrade, while `~/.config/bibit-filesearch/config.yaml` and the index database `filesearch.db` are not part of the package and `postinst` leaves them alone.

## 8. Gateway dependency and version

- Semantic search: `POST /v1/embed/embeddings`; model load: `POST /v1/embed/models/load`.
- Default base URL `http://127.0.0.1:18790`; model `qwen3-embedding-0.6b-q4_0`, 1024 dimensions.
- The Gateway is an external package shipped by the package source; it is not built by this repository. This repository does not modify, restart, or register models on the Gateway.
- When the Gateway is unreachable, semantic search degrades or fails; the exact behaviour is defined by the code.

## 9. Checking the install

Once the service is up, confirm it works:

```bash
# Replace <port> using the UID formula in section 7 (UID 1000 → 18700)
curl -fsS "http://127.0.0.1:<port>/health"
curl -fsS "http://127.0.0.1:<port>/health/deep"
```

Expected: `/health` returns `{"code":0,"message":"success","data":{"status":"ok"}}`; `/health/deep` contains `db`, `embed`, `embedUrl`, `indexFiles`, `indexErrors`, and an `embed` of `ok` means the embed endpoint is reachable.

`/api/meta` reports the current user and OCR state, including `uid`, `homeDir`, `port` and `ocr` (`engine` / `device` / `ready`). `npu_ok` is reported **only when `ocr.device` is `npu`** (the NPU worker was actually used); on the CPU path the field is absent and `device` is `cpu`:

```bash
curl -fsS "http://127.0.0.1:<port>/api/meta"
```

Search requires a completed index pass. Trigger a scan, then search for a keyword from a document or an image:

```bash
curl -fsS -X POST "http://127.0.0.1:<port>/api/scan" \
  -H 'Content-Type: application/json' -d '{}'

curl -fsS -X POST "http://127.0.0.1:<port>/api/search" \
  -H 'Content-Type: application/json' \
  -d '{"query":"<keyword>","pageSize":5}'
```

The search body takes `page` / `pageSize`; `top_k` is not a parameter of this endpoint.

To confirm OCR actually indexed an image's text, search for a word that appears only inside that image: if the image comes back, the OCR path works. `confidence` is a within-batch rank mapping (the top hit is always 1.0), so do not use it to judge recognition quality.

Source-level tests:

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
```

This uses the `.venv` created in section 4; the system `python3` has no project dependencies and fails during collection.

---

Verified on a SpacemiT K3 (Bianbu 4.0.8 / `riscv64`). Other `riscv64` Bianbu Desktop devices should work the same way; adjust the paths or versions in the body if your platform differs.
