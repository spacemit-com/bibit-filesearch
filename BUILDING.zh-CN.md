# Bibit Filesearch 原生 riscv64 构建

[English（主版本）](BUILDING.md) | [简体中文](BUILDING.zh-CN.md)

本文说明如何在 `riscv64` 的 Bianbu Desktop 上构建 `bibit-filesearch`（本地文件检索服务）及其 Debian 包。首版只支持 riscv64 原生构建，不支持交叉编译。

> **版本与状态**
>
> - `pyproject.toml` 版本：`0.1.0`（源码组件版本，不是包版本）
> - 依赖清单：`requirements.txt`
>
> 不要为了与某个发布版对齐而修改 `debian/changelog`——从当前源码构建出的包，版本可能低于设备上已安装的包（装上后会被判为降级）。

## 1. 支持环境与工具

| 项 | 要求 |
| --- | --- |
| 架构 / 系统 | `riscv64`，Bianbu Desktop |
| Python | 源码 `>=3.11`（`pyproject.toml`）；DEB 固定 `python3.14`，运行依赖 `python3.14-venv` |
| C++ | `g++`（C++17） |
| ONNX 运行时 | `spacemit-onnxruntime`（以 2.0.7+2 为基准） |
| Debian | `debhelper-compat (= 13)`、`dpkg-dev` |
| 运行依赖 | `ca-certificates`、`curl`、`file`、`python3.14`、`python3.14-venv`、`spacemit-onnxruntime`、`systemd` |
| Gateway（语义检索） | `http://127.0.0.1:18790`，`POST /v1/embed/embeddings` |

`spacemit-onnxruntime` 是构建依赖也是运行依赖。本文以 **2.0.7+2** 为基准；2.0.8 等更高版本的头文件或库路径可能不同，不要假定兼容。

## 2. 获取源码

```bash
git clone https://github.com/spacemit-com/bibit-filesearch.git
cd bibit-filesearch
git switch main
git rev-parse HEAD
git status --porcelain   # 应为空
```

该仓公开，克隆无需账号。需要固定源码版本时，可在克隆后检出指定 tag 或提交，并记录 `git rev-parse HEAD`；具体版本以所检出源码为准。

## 3. 系统依赖

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential g++ git curl ca-certificates \
  python3.14 python3.14-venv python3-pip \
  spacemit-onnxruntime debhelper dpkg-dev
```

`spacemit-onnxruntime` 提供 `libonnxruntime.so`、`libspacemit_ep.so` 及相关头文件，位于 `/usr/include` 与 `/usr/lib`。OCR helper 的编译命令按这两个路径书写；若实际路径不同需自行调整。

安装后用一条命令确认构建依赖齐全：

```bash
dpkg-checkbuilddeps && echo OK
```

## 4. 源码树构建

Python 侧：

```bash
python3.14 -m venv .venv
.venv/bin/pip install 'pymupdf<2' \
  -i https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple \
  -e '.[dev]'
# 或直接运行：
PYTHONPATH=src .venv/bin/python -m bibit_filesearch.main serve --port 18700
```

显式使用 `python3.14`，它和第 3 节的 `python3.14-venv` 配套：系统 `python3` 可能指向其他版本，和打包、实测用的解释器不一致。后续命令统一用 `.venv/bin/python`，不要用系统 `python`。

两个源都要给，缺一不可：

- `-i` 指向 SpaceMiT 私有源，riscv64 的 `pymupdf`、`numpy`、`jieba` 等只有该源有预编译 wheel；
- `--extra-index-url` 指向公网源，私有源缺 `python-docx>=1.1`（源里最高 `0.8.11`），只给 `-i` 会报 `No matching distribution found for python-docx>=1.1`。

`'pymupdf<2'` 这条约束必须显式给：公网源上 `pymupdf` 有 2.x，但只有源码包（约 89 MB），pip 挑最高版就会落到 2.1 去本地编译并卡住。私有源提供 `pymupdf 1.28.2` 的 riscv64 wheel。

这条命令只按 `pyproject.toml` 装依赖，而该清单**同时缺两样**：`openpyxl`（`src/bibit_filesearch/parser.py` 解析 `.xlsx` 时必需）和 OCR 三项（`rapidocr`、`onnxruntime`、`opencv-python-headless`）。它们都只在 `requirements.txt` 里，由 deb 的 postinst 安装。在源码树里需要 `.xlsx` 或 OCR 时，按 `requirements.txt` 另行补装。

C++ OCR EP helper：

```bash
g++ -O2 -std=c++17 packaging/ocr-ep/ep_worker.cpp \
  -I/usr/include -L/usr/lib \
  -lonnxruntime -lspacemit_ep -Wl,-rpath,/usr/lib \
  -o packaging/ocr-ep/ep_worker
```

编译后用 `ldd` 确认依赖可解析，不应出现 `not found`：

```bash
file packaging/ocr-ep/ep_worker    # 期望 ELF 64-bit LSB, UCB RISC-V, double-float ABI
ldd  packaging/ocr-ep/ep_worker | grep -c 'not found'    # 期望 0
```

说明：

- `requirements.txt` 的 OCR 依赖为 `rapidocr` + `onnxruntime` + `opencv-python-headless`。`rapidocr` 自带 PP-OCRv6 det / cls / rec 三个 onnx 模型（合计约 30 MB：det 9.5、rec 20.3、cls 0.6），随 wheel 安装，**不需要联网下载**。
- `onnxruntime` 与 `opencv-python-headless` 在 riscv64 上 PyPI 官方无轮子，只有 SpaceMiT 私有源提供 cp314 变体，见第 5 节。
- 没有 `libspacemit_ep.so` 时 OCR 仍可用纯 CPU 运行，只是慢；`ep_worker` 缺失或依赖不全时 postinst 只提示，不阻断安装。

## 5. Debian 包构建

```bash
dpkg-buildpackage -us -uc -b
```

`debian/rules` 做三件事：编译 `packaging/ocr-ep/ep_worker`；把 `src/`、`pyproject.toml`、`requirements.txt`、`packaging/config.yaml`（落盘为 `/opt/bibit-filesearch/config.yaml`）、`ocr-ep/ep_worker` 安装到 `/opt/bibit-filesearch`；安装 user unit 与全局 `default.target.wants` 链接。shlibs / dwz 扫描被显式跳过。

产物（落在源码目录的**上一级**，不在当前目录）。版本取自 `debian/changelog`，`main` 目前是 `0.1.34~test1`：

```text
../bibit-filesearch_<包版本>_<arch>.deb
```

`dpkg-buildpackage` 默认把产物写到源码目录的上一级，与 `.changes`、`.buildinfo` 放在一起。可用 `ls ../bibit-filesearch_*.deb` 确认；后续安装命令从 `dpkg-parsechangelog` 派生文件名。

**打包会有一条固定告警**：

```text
dpkg-gencontrol: 警告: Depends field of package bibit-filesearch:
substitution variable ${shlibs:Depends} used, but is not defined
```

原因是 `debian/control` 的 `Depends` 引用了 `${shlibs:Depends}`，而 `debian/rules` 的 `override_dh_shlibdeps` 为空。当前不影响功能：`ep_worker` 依赖的 `libonnxruntime.so.1` 与 `libspacemit_ep.so.2` 都由 `spacemit-onnxruntime` 提供，且已在 `Depends` 中显式声明。这条告警长期存在会掩盖将来真实的漏依赖，应单独处理。

**版本注意**：`~test1` 在 Debian 版本规则里低于正式版 `0.1.34`。在已装 `0.1.34` 及更高版本的机器上安装本包，`dpkg` 会报 `downgrading` 并按低版本覆盖。本包仅适用于干净测试机。

### 5.1 Python 依赖的实际安装位置

Python 依赖**不在构建期安装，而在安装期的 postinst 内**：postinst 创建 `/opt/bibit-filesearch/.venv`，然后用内部私有 PyPI 源安装 `requirements.txt`。构建机不需要访问该源；目标机安装时必须能访问，或预置 wheel 缓存。

私有源地址是 `debian/postinst` 里的 `PIP_INDEX` 变量。该源是否可达、收录了哪些包，取决于部署环境，**本仓未做验证**；不要据此假设它可达，也不要假设它一定包含某个 wheel。postinst 用这一个源安装 `requirements.txt` 全量依赖：只传 `-i`，没有额外的公网源，也不走 editable / pyproject 解析。这与第 4 节源码树安装不同——后者用两个源、`-e '.[dev]'`，并且有意不含 `openpyxl` 与 OCR。

目标机连不上该源时，需要自备覆盖 `requirements.txt` **全量**依赖的 cp314 + riscv64 wheel，并从本地源安装；**不是只补 `onnxruntime` 与 `opencv-python-headless` 两个包就能离线**。这两个包公网确实没有 riscv64 轮子，但 `pymupdf`、`numpy`、`jieba` 等条目也可能只能从该私有源取得 cp314/riscv64 wheel。

## 6. 产物内容

| 路径 | 内容 |
| --- | --- |
| `/opt/bibit-filesearch/src` | Python 源码 |
| `/opt/bibit-filesearch/{pyproject.toml,requirements.txt,config.yaml}` | 元数据与出厂配置模板（`config.yaml` 来自 `packaging/config.yaml`） |
| `/opt/bibit-filesearch/ocr-ep/ep_worker` | C++ OCR EP helper |
| `/opt/bibit-filesearch/.venv` | **postinst 创建**的 venv |
| `/usr/lib/systemd/user/bibit-filesearch.service` | 每用户服务 |
| `/usr/lib/systemd/user/default.target.wants/bibit-filesearch.service` | 全局 enable 链接 |

## 7. 安装、配置、服务、端口

```bash
VERSION=$(dpkg-parsechangelog -S Version)
ARCH=$(dpkg --print-architecture)
DEB="../bibit-filesearch_${VERSION}_${ARCH}.deb"
ls -l "$DEB"

# 安装前先确认不会意外降级
installed_version=$(dpkg-query -W -f='${Version}' bibit-filesearch 2>/dev/null || true)
if [ -n "$installed_version" ] && dpkg --compare-versions "$VERSION" lt "$installed_version"; then
  printf '%s\n' '已安装更高版本，跳过安装。'
else
  sudo apt install "$DEB" && systemctl --user status bibit-filesearch.service
fi
```

要真正停止正在运行的服务（例如改用户配置之前），用显式的 `stop` 并确认单元已不再活动；`restart` 不是停止：

```bash
systemctl --user stop bibit-filesearch.service
systemctl --user is-active bibit-filesearch.service   # 期望：inactive
systemctl --user start bibit-filesearch.service       # 再次启动
systemctl --user restart bibit-filesearch.service     # 或改完配置后重启
```

安装命令用 `../`，因为 deb 产物在源码目录的上一级（见第 5 节）。若已 `cd` 到别处，请调整 `DEB`；直接写 `./bibit-filesearch_...deb` 会因文件不存在而报「命令行中有不支持的文件」。

- 每用户服务：`ConditionUser=!@system` 排除系统账户；`ExecStart=/opt/bibit-filesearch/.venv/bin/python -m bibit_filesearch.main serve`。不要用 root 或 greeter 账户启动它。
- 端口按 UID 派生：uid < 1000 → `18700`；uid ≥ 1000 → `18700 + (uid - 1000)`。`packaging/config.yaml` 里没有 `server.port` 键，监听端口只由 UID 派生决定；`config.yaml` 的 `server` 段只配 `host` 与 `cors_origins`。
- 用户配置：`~/.config/bibit-filesearch/config.yaml`（唯一权威，运行时只读这一份）；`/opt/bibit-filesearch/config.yaml` 只是出厂模板。
- 数据：`~/.local/share/bibit-filesearch/filesearch.db`。
- 默认索引目录：`~/Documents`。`config.yaml` 里的 `index_dirs` 出厂为空列表，首次启动时由运行时填入该路径。
- Gateway：`models.embed.url = http://127.0.0.1:18790`，模型 `qwen3-embedding-0.6b-q4_0`，`POST /v1/embed/embeddings`，模型加载 `POST /v1/embed/models/load`。

### 7.1 postinst 的实际副作用

安装前请知道 postinst 会做这几件事：

1. 创建 `/opt/bibit-filesearch/.venv` 并从私有 PyPI 源安装 `requirements.txt`——**安装期联网点**。
2. 对 `/run/user/*/` 下每个已登录非 root 用户：`systemctl --user disable` 旧链接、`daemon-reload`、`restart --no-block`。
3. 检查 `ocr-ep/ep_worker` 的 `ldd`，并对一张内置小图**真跑一次** PP-OCR 推理；失败只提示，不阻断安装。
4. 不修改 Gateway，只在运行期调用其 embed 接口。

postinst 不会改动用户数据：`/opt/bibit-filesearch/src` 是包内文件，升级时整体替换；`~/.config/bibit-filesearch/config.yaml` 与索引库 `filesearch.db` 不在包内，postinst 也不触碰它们。

## 8. Gateway 依赖与版本

- 语义检索：`POST /v1/embed/embeddings`；模型加载：`POST /v1/embed/models/load`。
- 默认 base URL `http://127.0.0.1:18790`；模型 `qwen3-embedding-0.6b-q4_0`，1024 维。
- Gateway 是外部包，由包源提供，不由本仓构建。本仓不修改、不重启、不注册 Gateway 模型。
- Gateway 不可达时语义检索降级或失败，具体行为以代码为准。

## 9. 装完确认

服务起来后，确认它能正常工作：

```bash
# 端口按第 7 节的 UID 公式替换（UID 1000 → 18700）
curl -fsS "http://127.0.0.1:<port>/health"
curl -fsS "http://127.0.0.1:<port>/health/deep"
```

预期：`/health` 返回 `{"code":0,"message":"success","data":{"status":"ok"}}`；`/health/deep` 含 `db`、`embed`、`embedUrl`、`indexFiles`、`indexErrors`，其中 `embed` 为 `ok` 说明已连上 embed endpoint。

`/api/meta` 可查看当前用户与 OCR 状态，含 `uid`、`homeDir`、`port`、`ocr`（`engine` / `device` / `ready`）。`npu_ok` **只在 `ocr.device` 为 `npu`（真正用上 NPU worker）时出现**；走 CPU 路径时没有该字段，`device` 为 `cpu`：

```bash
curl -fsS "http://127.0.0.1:<port>/api/meta"
```

检索需要先完成一次索引。触发扫描，然后用图片或文档里的关键词检索：

```bash
curl -fsS -X POST "http://127.0.0.1:<port>/api/scan" \
  -H 'Content-Type: application/json' -d '{}'

curl -fsS -X POST "http://127.0.0.1:<port>/api/search" \
  -H 'Content-Type: application/json' \
  -d '{"query":"<关键词>","pageSize":5}'
```

检索请求体用 `page` / `pageSize`；`top_k` 不是该接口的参数。

想确认 OCR 真的把图片文本建进了索引，用一个只出现在该图片里的词去检索，图片出现在结果里即说明 OCR 链路可用。`confidence` 是批内名次映射（本次查询第一名恒为 1.0），不宜用来判断识别质量。

源码测试：

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
```

用第 4 节创建的 `.venv`；系统的 `python3` 没有项目依赖，会在收集阶段报缺包。

---

本文在 SpacemiT K3（Bianbu 4.0.8 / `riscv64`）上验证过。其他 `riscv64` Bianbu Desktop 设备应同样适用；若平台差异导致路径或版本不符，按正文中的说明调整。
