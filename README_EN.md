# XCcv Multi-functional Platform

[![CI](https://github.com/Arbhh/XCcv_Multi-functional-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Arbhh/XCcv_Multi-functional-Platform/actions/workflows/ci.yml)

[中文](README.md) | English

XCcv is a fully open-source, **offline desktop** multi-functional deep learning vision
platform for industrial vision scenarios. It covers the complete pipeline of
**data annotation → model training → testing & evaluation → deployment inference service**,
plus **model tools** (structured pruning / TensorRT / OpenVINO / ONNX export), a **flowchart
orchestrator** (59 built-in operators) and a **defect sample synthesis** tool.
From raw data to trained weights and a production inference service, everything is done
through the desktop UI, running fully offline so data never leaves the local network.
The UI supports **Chinese / English switching**, applied across the whole platform.

![XCcv main window (AI platform)](docs/images/main.png)

> Main window: Annotate → Train → Test → Deploy in four steps; the left navigation
> opens Traditional Platform and Flowchart, and the cards include Model Tools and the
> Deployment platform with a live inference-service status pill.

## Feature Overview

| Module | Capabilities |
|---|---|
| Annotation | **Standalone web annotation workbench** (collapsible dataset tree / center Canvas / right card console): rectangle / polygon / circle / line / point drawing and vertex editing, undo stack ≥100, class management, autosave (labelme JSON compatible); **AI-assisted annotation** (S SAM positive/negative-point smart polygon, B brush shaping, L single-image smart annotation, folder batch pre-annotation); OK/good-part folder badges, annotation quality tips, AI review of suspected missed labels |
| Training | Project-based management; **5 task types, 14 built-in models** (classification / detection / segmentation / unsupervised and few-shot anomaly detection PatchCore, CIF, SubspaceAD / OCR CRNN, incl. ResNet / MobileNetV3 / YOLO11 / Faster R-CNN / Mask R-CNN); quick-config and expert-mode dual-track parameters; industrial optimizations (CBAM/ECA, DCNv2, Focal-family losses); training accelerations (frozen backbone, AMP, TF32, early stop, grayscale, deterministic runs); P2 small-object head, negative-sample training, tiled training; per-class metrics table, data grid, split donut chart redrawn live with parameters, real-time preview of all augmentation operators, loss diagnosis, run manifest, data health check, multi-run comparison |
| Testing | Single-image / batch inference; live confidence and IOU threshold tuning; class filtering; 4K tiled inference; unified JSON / labelme / COCO export; **Standard / Project Review dual pages** (evaluated images group into Correct / Missed / Over-kill, unevaluated production images group into OK / NG; dimension-threshold dragging with sweep curves in the same semantics); review reflow; model A/B comparison (cached results + overall verdict bar); latency / VRAM statistics; score semantics follow the model declaration (confidence / probability / image score z) |
| Deployment | **HTTP inference service** (FastAPI): load models/flows as resident APIs, single-frame & batch inference, overlay rendering, WebSocket binary-frame streaming, per-stage timing (`X-XCcv-Timing` header); API-key auth, concurrency gating, model path whitelist, self-hosted offline Swagger docs; a **Model Loading** window and a **C# Test** demo (`service/csharp` single-file SDK + WinForms demo, compiled with the system csc); one-click consistency check (local inference vs service inference, box-by-box) |
| Model Tools | **Structured channel pruning** (Torch-Pruning DepGraph; pre-training pruning for transfer learning / post-training pruning, isolated subprocess with RAM watchdog and emergency stop); **TensorRT engine export** (YOLO via the native ultralytics path; classification via in-memory ONNX→TRT; Mask R-CNN feature-segment acceleration with cross-GPU compute-capability precheck and friendly fallback); **OpenVINO model export** (`.ovir`, export & inference on CPU alone; same tiers as the TensorRT track: classification / YOLO / Mask R-CNN feature-segment acceleration); **ONNX model export** (`.onnx`, export on CPU; classification and YOLO detection models embed self-describing metadata so loading needs no extra plugin) |
| Flowchart | A standalone module at the same level as the AI platform: **59 built-in AI & common operators** (model inference / classic vision operators: blob analysis, template matching, find line/circle, measurement / detection filtering / crop & merge / logic verdict / external-operator plugin backend / output); drag-and-drop web canvas, node library split into "AI operators / Classic operators"; run preview, save JSON, pack / unpack `.xvap`, batch runs; 9 templates (AI filter, cascade crop-merge, detection→segmentation cascade, template-match prefilter, etc.) |
| Defect Sample Synthesis | Blends defect patches onto good-part images with Poisson fusion to expand scarce defect samples (separate process with an embedded web UI) |
| UI Language | **One-click Chinese / English switching**: choose in the workbench "Settings" dialog; the whole platform switches automatically; resident UI texts and frequent messages are translated |

> The flowchart module orchestrates AI and classic vision operators visually
> (68 nodes / 9 templates), covering model inference, classic locate/measure steps,
> detection filtering, crop & merge, logic verdicts and result output for production lines.
> Terminology note: **59 = registered operator count; 68 = canvas node count
> (including container/output nodes)** — both figures coexist by design and are
> reconciled every round by `tools/doc_reconcile.py`.

## Requirements

- Windows 10 / 11 (x64) or Ubuntu 22.04 / 24.04 (x86_64)
- Python 3.11 (a dedicated virtual environment is recommended)
- GPU: optional. An NVIDIA GPU speeds up training and inference; CPU also works
  (small models recommended)
- Disk: dependencies (PyTorch etc.) need about 6–8 GB
- Optional: TensorRT runtime (needed for `.engine` export/inference). Export and inference
  share the same virtual environment, so install it there: `venv\Scripts\pip install tensorrt`
  (Windows) or `venv/bin/pip install tensorrt` (Linux), matching your CUDA major version;
  or set `TENSORRT_DIR` to a folder containing `nvinfer_10.dll` (Windows) or `libnvinfer.so` (Linux)
- OpenVINO runtime (`.ovir` accelerated models, export & inference on CPU alone): installed by
  default via `requirements.txt` (export and loading both work)
- Linux system libraries (Ubuntu/Debian): `libgl1 libglib2.0-0 fonts-noto-cjk`; building the
  desktop shells from source additionally needs `libwebkit2gtk-4.1-dev libgtk-3-dev
  libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf pkg-config
  build-essential`

## Installation

**One-click install (recommended)**: double-click `install.bat` in the repo root —
it detects your GPU and driver, picks the torch index, creates **one virtual
environment** (`venv`, shared by the bridge host and engine job subprocesses),
installs PyTorch and the full `requirements.txt`, writes `python_path.txt`, then
checks the desktop shell executables: the release package ships all ten prebuilt
shell executables under `xccv\webapp\src-tauri\target\release\` (the frontend
bundle is embedded, so **no Node/Rust and no build are needed**); a source checkout
does not contain the executables in git, so the installer detects the missing
shells and **builds them in one click** — the web frontend first
(`pnpm install --frozen-lockfile` + `pnpm build` → `xccv/webapp/dist`), then
`cargo build --release --workspace --features custom-protocol` (Node.js and the
Rust toolchain required). It finishes with a bilingual environment diagnosis;
failure branches (no GPU / offline / proxy / permission / missing Node or Rust)
carry guidance.

> **Frontend and shell build prerequisites**: only a source checkout needs
> Node.js (pinned `v24.24.0`, `.nvmrc=24.24.0`), pnpm 10.34.9 and the Rust toolchain
> (`install.bat` falls back to `corepack prepare pnpm@10.34.9 --activate`); the
> release package ships prebuilt shells and works out of the box. **When Node.js is
> missing the installer downloads the pinned version from the version matrix**
> (official source with a mirror fallback, SHA-256 verified, extracted under
> `platform_data/tools/node/`, never committed; `--no-download-node` disables it and
> `--node-mirror` selects a mirror). **When Rust is missing the installer asks
> `[y/N]` whether to install rustup** (minimal stable; `--install-rust` /
> `--no-install-rust` skip the prompt). For the headless inference service only,
> a Node-free machine can run `python tools\setup_env.py --skip-web`.

**Manual install** (equivalent steps):

```bat
:: 1) Virtual environment (Python 3.11; the bridge host and training /
::    inference / SAM job subprocesses share the same environment)
python -m venv venv
venv\Scripts\activate

:: 2) Install PyTorch and the project dependencies (version matrix
::    torch==2.7.1 + torchvision==0.22.1, same as CI; pick the index by GPU,
::    CUDA 12.8 shown; ultralytics 8.4.7 requires torch<2.10 — do not install
::    torch 2.10 or newer. The +cu128 local segment pins the wheel variant so
::    a mirror extra-index cannot make pip silently pick the +cpu build)
pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" -c constraints.txt --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

:: 3) Write the interpreter pointer (launcher and job subprocesses resolve it)
python -c "import pathlib; pathlib.Path('python_path.txt').write_text(str(pathlib.Path('venv/Scripts/python.exe').resolve())+'\n', encoding='utf-8')"

:: 4) Build the web frontend and desktop shells (source checkout only; skip for the release package)
cd xccv\webapp
corepack prepare pnpm@10.34.9 --activate
pnpm install --frozen-lockfile
pnpm build
cd ..\..
cd xccv\webapp\src-tauri
cargo build --release --workspace --features custom-protocol
cd ..\..\..

:: 5) Environment diagnosis (optional)
python tools\env_check.py
```

> **Torch index and version matrix**: versions are pinned to torch==2.7.1 +
> torchvision==0.22.1 (the torch 2.9.1 line showed a Windows DataLoader memory
> leak and a training-speed regression in testing; pinned back to 2.7.1 until
> the upstream fixes land); the single source of truth is `tools/versions.json`.
> Pick the index by hardware — recent NVIDIA drivers / RTX 50 series use `cu128`,
> older drivers may use `cu126`; **CI uses the CPU index**
> (`--index-url https://download.pytorch.org/whl/cpu`), and machines without an NVIDIA
> GPU use the CPU index too. GPU/local installs pin the wheel local-version segment
> (`+cu128` etc.) so a mirror extra-index cannot make the resolver pick the wrong
> variant. All places (versions.json / requirements.txt comment / constraints.txt /
> ci.yml / README in both languages) are kept consistent by the dependency check in
> `tools/doc_reconcile.py`.

**Linux install (Ubuntu 22.04 / 24.04)**:

```bash
# 1) System libraries: Python 3.11 (Ubuntu 22.04/24.04 do not ship a usable
#    3.11 — 22.04 universe has only rc1 and 24.04 ships 3.12; use the
#    deadsnakes PPA) + OpenCV runtime + CJK fonts
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv libgl1 libglib2.0-0 fonts-noto-cjk
#    Building the desktop shells from source also needs the C compiler and
#    Tauri dev libraries (release packages with prebuilt shells skip this):
sudo apt-get install -y build-essential pkg-config libwebkit2gtk-4.1-dev \
  libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf

# 2) One-click install (same as install.bat on Windows): venv, dependencies,
#    python_path.txt and the environment check
bash install.sh

# 3) Launch the workbench (other platform entries: bash scripts/run_*.sh)
bash run_main.sh
```

The release package ships prebuilt Linux desktop shells
(`xccv/webapp/src-tauri/target/release/XCcv*`); extract it and run `bash install.sh`
— no Node/Rust needed. A source checkout builds the frontend and shells in one click:
Node.js is auto-downloaded at the pinned v24.24.0 when missing, Rust installs on a
y/n prompt when missing, and when the C compiler / Tauri dev libraries are missing
`install.sh` lists them and offers an apt-get install prompt (or run the second apt
command above manually). On Linux the inference service can be registered as a
systemd unit: `sudo bash xccv/service/install_service.sh` (Windows keeps
`xccv/service/install_service.bat` for NSSM).

> **Linux known differences**: the C# test demo requires the Windows .NET Framework
> and has no entry on Linux; the tray is hosted by AppIndicator, so a left click opens
> the menu directly (the menu includes "Show inference service window"); on desktops
> without a compositor the status island falls back to an opaque capsule window.

**pip / wheel distribution (engine and service deployment)**: besides the desktop
release package above, the project also ships a Python wheel (single distribution,
built by the CI `wheels` job with a sha256 manifest; fetch from Release assets or
a private index):

- `xccv-<ver>-py3-none-any.whl`: the full platform package — the algorithm engine
  (inference/training/export APIs plus the bundled `xccv-engine` CLI) together
  with the platform backends and the `xccv` CLI; base dependencies install
  automatically, while the deep-learning stack (`xccv[torch]`, which excludes
  torch/torchvision — install those first from the GPU-appropriate official
  index, see the version matrix) and the service stack (`xccv[web]`) are
  opt-in via extras.

```bash
pip install xccv-<ver>-py3-none-any.whl
xccv doctor                                        # environment check
xccv service --host 127.0.0.1 --port 8600          # inference service (/v1/health)
xccv-engine predict --model best.pt --image sample.png   # engine CLI inference
```

Runtime data (logs/projects/weights/service config) always lands in the user data
root — `%APPDATA%\XCcv` on Windows, `~/.local/share/xccv` on Linux, overridable
with the `XCCV_HOME` environment variable — never inside the virtual environment.
See [docs/Engine_API_and_CLI_EN.md](docs/Engine_API_and_CLI_EN.md) for the engine
API and CLI reference, and the FAQ for the offline wheelhouse recipe. Desktop
windows remain served by the prebuilt shells of the release package — the pip form
targets engine use, inference services, headless bridge hosts and browser
development mode, and does not replace the desktop shells.

## Quick Start

> **Launcher environment (important)**: every platform is hosted by the Tauri desktop shell
> (WebView2 on Windows, WebKitGTK on Linux) with the frontend bundle embedded in each executable; the release package ships
> prebuilt shells, and a source checkout builds the frontend and shells in one click. Each platform ships its own executable
> (`XCcv.exe` for the main platform; `XCcvDeploy.exe` inference service /
> `XCcvModelLoad.exe` model loading / `XCcvCSharp.exe` C# test / `XCcvFlow.exe` flow editor /
> `XCcvAnnotation.exe` / `XCcvTraining.exe` / `XCcvTesting.exe` / `XCcvTools.exe` /
> `XCcvDefectGen.exe`; on Linux the binaries carry no `.exe` suffix and `XCcvCSharp` has no entry),
> so Task Manager entries and taskbar icons are distinguishable per platform.
> The root `run_main.bat` / `run_main.sh` and `install.bat` / `install.sh` are pure-ASCII and
> **do not require a venv in this folder**; they probe candidates in this order; the
> other platform entries live in `scripts\` (Windows) or `scripts/run_*.sh` (Linux)
> (they locate the repo root automatically and work from anywhere):
>
> 1. the `XCCV_PY` environment variable;
> 2. `python_path.txt` in this folder (one line: full path to python.exe);
> 3. `python` on PATH;
> 4. the `py` launcher;
> 5. `venv` / `.venv` in this folder.
>
> If none works, the scripts print English guidance and run `tools\env_check.py` for a detailed
> diagnosis. It is recommended to write one line into `python_path.txt` on the target machine,
> e.g. `<project>\venv\Scripts\python.exe` (the file is gitignored).
>
> **Single virtual environment**: `install.bat` creates `venv` in the repo root and writes
> `python_path.txt`; the bridge host and training / pruning / export job subprocesses
> share the same interpreter (resolved via `app_paths.engine_python()`).

Double-click `run_main.bat` in the repo root (Windows) or run `bash run_main.sh` (Linux) —
equivalent to `python run.py main` — to open the workbench, then enter each platform from its card:

1. **Annotate**: create a project → import images → draw rectangles / polygons
   (optionally press S for AI-assisted polygons);
2. **Train**: pick the project and model (classification / detection / segmentation /
   anomaly detection / OCR) → quick config or expert mode → start training with live curves
   and per-class metrics;
3. **Test**: load the project's latest model (best.pt) → single-image / batch inference →
   results on the Standard page, or switch to the "Project Review" page: tune thresholds under
   "Evaluated" (Correct / Missed / Over-kill), then switch to "Unevaluated" to check production
   images as OK / NG; review reflow and A/B comparison supported;
4. **Deployment platform**: start the HTTP inference
   service → load models/flows as resident APIs → single / batch / WebSocket inference;
   the C# Test card compiles and runs the WinForms demo in one click;
5. **Flowchart**: pick the data path and a flow JSON → "Run Flow" for
   single-image results, or "Edit Flow" to orchestrate AI / classic operators on the canvas,
   pack as `.xvap` and run batches;
6. **Model Tools**: pre/post-training pruning for lightweight models; export best.pt to a
   TensorRT engine (.engine) or an OpenVINO model (.ovir) for faster production inference;
7. **Defect Sample Synthesis** (optional): enter from the workbench card to expand the
   training set;
8. **UI Language**: workbench "Settings" → "Language" → English; all platform windows switch
   automatically after saving.

Command-line entries (equivalent to the workbench cards, all under `scripts\`):

```bat
scripts\run_annotation.bat   :: Annotation platform
scripts\run_training.bat     :: Training platform
scripts\run_testing.bat      :: Testing platform
scripts\run_modeltools.bat   :: Model tools (pruning / TensorRT / OpenVINO acceleration)
scripts\run_deploy.bat       :: Deployment platform (inference service / model loading / C# test)
scripts\run_service.bat      :: Inference service (headless service process)
scripts\run_defectgen.bat    :: Defect sample synthesis
```

The inference service can also start directly: `python -m xccv.service.main --host 127.0.0.1
--port 8600` (an API key is generated on first start into
`platform_data/service/config.json`; API docs at `http://127.0.0.1:8600/docs`;
the `/metrics` endpoint exposes Prometheus runtime metrics with a read-only
credential, see the deployment guide). C# demo: one-click build via
`xccv\service\csharp\build_demo.bat` (uses the built-in .NET Framework csc,
no third-party dependencies).

For the detailed getting-started guide see
[docs/quickstart_EN.md](docs/quickstart_EN.md) (中文: [docs/quickstart.md](docs/quickstart.md)).

**Documentation index**: project introduction in
[docs/项目简介_EN.md](docs/项目简介_EN.md)
(中文: [docs/项目简介.md](docs/项目简介.md); the typeset docx edition ships with
the release package and is not tracked in the repository);
the per-platform user manual, cross-machine deployment, TLS reverse proxy and
monitoring in
[docs/使用手册_EN.md](docs/使用手册_EN.md)
(中文: [docs/使用手册.md](docs/使用手册.md));
FAQs on environment, weights, annotation, training and deployment in
[docs/FAQ_EN.md](docs/FAQ_EN.md) (中文: [docs/FAQ.md](docs/FAQ.md)).

### Optional: feature example

The [KolektorSDD](https://www.vicos.si/Downloads/KolektorSDD) dataset walks through the full
annotation → training → testing workflow. It contains 399 commutator surface photos from a real
production line: 52 with visible surface cracks and 347 defect-free, at about 500×1240–1270 px,
and is a common benchmark for industrial surface-defect detection. Neither the dataset nor model
weights are distributed with this repository; obtain them from the publisher's page.

> Compliance note: KolektorSDD is licensed under
> [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial use
> only, with attribution and share-alike requirements; contact the publisher for commercial use.
> When using the dataset, cite Tabernik et al., *Segmentation-Based Deep-Learning Approach for
> Surface-Defect Detection*, Journal of Intelligent Manufacturing, 2019,
> DOI: 10.1007/s10845-019-01476-x.

**Annotation**: import images and trace crack contours with polygon, rectangle and other tools;
annotations are saved automatically as labelme-compatible JSON.

![Annotating crack defects](docs/examples/gif/标注平台.gif)

**Training**: create an instance-segmentation project, choose Mask R-CNN, configure image
augmentation and training parameters, then start training and watch the loss and evaluation
curves live.

![Creating a training project](docs/examples/gif/训练平台-新建项目.gif)

![Image augmentation preview](docs/examples/gif/训练平台-图像增强策略.gif)

![Training parameters](docs/examples/gif/训练平台-训练参数.png)

![Training visualization](docs/examples/gif/训练平台-训练可视化.png)

Reference setup: one defect class, "crack", fine-tuned from a pretrained model for 20 epochs with
batch size 4 and learning rate 0.005, using 80% of the images for training and 20% for validation;
images are resized to 500×1244, with random scaling, brightness, contrast and mild noise each
applied at 50% probability, and a 6× data multiplier; mixed precision and TF32 speed up training,
the detection head uses AdamW, and training stops early after 10 epochs without improvement. A
full 20-epoch run takes about 8 minutes on an RTX 2080 Ti.

Reference results: with a small position tolerance, defect detection accuracy is about 90.1%;
under a strict overlap requirement, the average is about 45.5%; contour segmentation accuracy is
about 90.1%, with contour alignment quality of about 29.8%. Detection levels off by epoch 3, and
later epochs mainly tighten the boxes and contours. For reference only; results vary with data and
hardware.

**Testing**: load the trained result for single-image or batch inference, adjust thresholds on the
standard page to inspect boxes and masks, or switch to the project review page to group results by
correct, missed and false-positive detections and feed corrections back.

![Standard inference interface](docs/examples/gif/测试平台-标准界面.gif)

![Project review interface](docs/examples/gif/测试平台-项目复盘.gif)

## Repository Layout

```
XCcv-Multi-functional-Platform/
├── xccv/                  # Main package
│   ├── annotation/        #   Annotation file layer + SAM / batch pre-annotation workers
│   ├── training/          #   Training project / spec / subprocess worker / data health
│   ├── testing/           #   Testing pure logic (review / compare / render)
│   ├── bridge/            #   Loopback WebSocket host + command handlers (111 commands)
│   ├── jobs/              #   Engine subprocess jobs (infer / train / export / prune / selfcheck)
│   ├── sessions/          #   Persistent inference session clients
│   ├── service/           #   HTTP inference service (FastAPI + C# SDK and demo)
│   ├── modeltools/        #   Flow logic + legacy flow canvas page (flow.canvas)
│   ├── defectgen/         #   Defect sample synthesis (zero-Qt service entry + page)
│   ├── engine/            #   Pure-logic engine (data pipeline / model registry / metrics / contracts)
│   │   ├── models/        #     14 built-in models (with pruning / export support)
│   │   └── flow/          #     Flow engine (typed-port IR / executor / 59 operators)
│   ├── webapp/            #   Frontend source (React + TS + Vite) + src-tauri desktop shell
│   └── assets/            #   Icons
├── tests/                 # 33 domain test modules + tests/modules/ (3 behavior locks)
├── scripts/               # Per-platform launch scripts (Windows .bat / Linux .sh, repo-root auto-backtracking)
├── tools/                 # Installer / weight downloader / env check / doc reconcile / test runner / Qt-free scan
├── docs/                  # Quick start / FAQ / user manual / project report / images
├── licenses/              # License texts (AGPL-3.0 / MIT / Apache-2.0 / BSD-3)
├── requirements.txt
├── run_main.bat           # Main workbench launcher (Windows root entry)
├── install.bat            # Windows one-click environment installer entry
├── run_main.sh            # Linux main workbench launcher
└── install.sh             # Linux one-click environment installer entry
```

Runtime data (projects, logs, preferences) is generated under `platform_data/` and is not
distributed with the repository; engine weights (including runtime-downloaded
family folders sam/ dino/ dinov2/) live in `xccv/engine/weights/`
(installed state: `<install root>/weights/`, gitignored).

## Desktop shell and frontend notes

- **Architecture layers**: each platform ships its own desktop-shell executable (Tauri 2;
  WebView2 on Windows, WebKitGTK on Linux; `XCcv.exe` for the main platform, `XCcvDeploy.exe` /
  `XCcvModelLoad.exe` / `XCcvCSharp.exe` / `XCcvFlow.exe` / `XCcvAnnotation.exe` /
  `XCcvTraining.exe` / `XCcvTesting.exe` / `XCcvTools.exe` / `XCcvDefectGen.exe`; on Linux the
  binaries carry no `.exe` suffix and `XCcvCSharp` has no entry), which
  starts the zero-Qt Python bridge host
  (`xccv/bridge/ws_server.py`, loopback WebSocket with token/origin checks) and loads
  `xccv/webapp/dist` (`ws` / `mock` transports). All ML (training / inference / SAM smart
  annotation / flow AI operators / AI batch pre-annotation / pruning / accelerated export)
  runs as jobs subprocesses (protocol v1) sharing the same virtual environment; the shell
  and the engine talk over JSON-line protocol (`docs/job_protocol_v1.md`).
- **Qt retirement (V0.8.11)**: Qt windows/shells, `labelme/` and the Chromium 83
  compatibility shims are physically removed; `tools/qt_free_scan.py` scans the delivery
  source for Qt residue and is wired into CI and `test_arch_closure`.
- **Frontend gates**: webapp four gates (typecheck/lint/build) + Playwright E2E
  (mock bridge, no Python/shell needed) run together in the CI `web` job; all platform
  windows are hosted by the Tauri shell with same-process WebviewWindow sub-windows.

## License

- This project's code is released under the **GNU Affero General Public License v3.0
  (AGPL-3.0)**, see [LICENSE](LICENSE).
- ultralytics (YOLO11 / SAM) used in the training pipeline is **AGPL-3.0**; for closed-source
  commercial use, please evaluate its enterprise licensing yourself.
- The CIF backend is adapted from [Sunny5250/CIF](https://github.com/Sunny5250/CIF) (MIT);
  the SubspaceAD backend is adapted from [CLendering/SubspaceAD](https://github.com/CLendering/SubspaceAD)
  (Apache-2.0); pruning depends on [Torch-Pruning](https://github.com/VainF/Torch-Pruning) (MIT).
  Modifications are licensed under AGPL-3.0; see `licenses/`.
- The Swagger UI static assets bundled with the deployment service are Apache-2.0 (Apache
  Software Foundation); TensorRT is an optional external runtime (Apache-2.0), not distributed
  with this repository.
- Third-party dependency list and notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
  paper citations: [CITATIONS.md](CITATIONS.md).

## Disclaimer

This project is provided "as is", without warranty of any kind, express or implied. Before
deploying models trained with this tool to production, perform your own thorough validation.
