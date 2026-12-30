# XCcv Multi-functional Platform · FAQ (English)

> If something goes wrong, start here. If it is still unresolved, collect the last
> lines of `platform_data/logs/<platform>.log` and `crash.log` and send them along
> with your report. For a quick start see [quickstart_EN.md](quickstart_EN.md); for
> terms and architecture see [项目简介_EN.md](项目简介_EN.md); for per-platform
> operations see [使用手册_EN.md](使用手册_EN.md).
> Chinese version: [FAQ.md](FAQ.md).

**Contents**

1. [Installation and environment](#1-installation-and-environment)
2. [Weights and sample data](#2-weights-and-sample-data)
3. [Data annotation](#3-data-annotation)
4. [Model training](#4-model-training)
5. [Testing and project review](#5-testing-and-project-review)
6. [Model tools (pruning / accelerated export)](#6-model-tools-pruning--accelerated-export)
7. [Deployment and inference service](#7-deployment-and-inference-service)
8. [Flow chart and classical operators](#8-flow-chart-and-classical-operators)
9. [Open source and licensing](#9-open-source-and-licensing)

---

## 1. Installation and environment

**Q1.1  What are the requirements?**
Windows 10 / 11 (x64) or Ubuntu 22.04 / 24.04 (x86_64) and Python 3.11. GPU is optional: with an NVIDIA GPU, training and inference are much faster; CPU also works (prefer small models and small input sizes). Dependencies occupy roughly 6–8 GB of disk. On Linux also install `libgl1 libglib2.0-0 fonts-noto-cjk` (see Q1.9).

**Q1.2  `pip install -r requirements.txt` reports a torch version conflict?**
torch is not part of requirements and must be installed separately first (torch==2.7.1 with torchvision==0.22.1, same as CI and the README), then the rest:

```bat
python -m venv venv && venv\Scripts\activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Pick the index by GPU: recent drivers or the RTX 50 series use `cu128`, older drivers may use `cu126`; CPU-only machines and CI use the `cpu` index. ultralytics 8.4.7 requires torch below 2.10 — do not install 2.10 or newer. Alternatively double-click `install.bat` in the repo root: it detects the GPU, picks the index, creates the environment, installs dependencies and runs an environment check.

**Q1.3  Double-clicking `run_main.bat` (the root entry) does nothing or flashes and exits?**
The launcher probes interpreters in this order, testing whether `xccv.bridge.ws_server` imports:
`XCCV_PY` → `python_path.txt` in the repo root → `python` on PATH → `py -3` → local `venv` / `.venv`.
Writing one line with the full python.exe path into `python_path.txt` (gitignored) is recommended. When nothing works, the script calls `tools\env_check.py`, which prints why each candidate failed. Note that the `python` on PATH may be shadowed by another project's environment — if the install still fails, first check the interpreter path echoed by `install.bat`. The entries under `scripts\` locate the repo root relative to their own location and work from anywhere.

**Q1.4  It says the desktop shell executable is missing, or the window shows a blank page?**
The platform UI is hosted by the desktop shell (Tauri + WebView2). The release package (Release zip) ships all prebuilt shell executables under `xccv\webapp\src-tauri\target\release\` — unpack and install, no build step needed; when cloning the source repository (shell executables are not tracked in git), `install.bat` detects the missing shells and builds them automatically — it first produces the web bundle, then runs `cargo build --release --workspace --features custom-protocol` (Node and the Rust toolchain required); the command can also be run manually. **When Node.js is missing the installer downloads the pinned v24.24.0** (SHA-256 verified, under `platform_data/tools/node/`; disable with `--no-download-node`); **when Rust is missing it asks y/n whether to install rustup** (`--install-rust` / `--no-install-rust` skip the prompt). Page errors and shell startup logs are written to `platform_data\logs\shell-<platform key>.log`.

**Q1.5  Are non-ASCII (Chinese) paths supported?**
Yes. Datasets, weights and output directories may contain Chinese characters; the platform uses Unicode-safe I/O throughout. A few third-party components (certain OpenCV builds) are sensitive to such paths; the platform ships compatibility wrappers.

**Q1.6  Window takes long to appear or stays blank on startup?**
Usually antivirus scanning the shell executables, browser cache or model files on first run. Whitelist the repository folder in your antivirus; if it is still slow, check in Task Manager whether the desktop shell and python host processes are alive and inspect `platform_data/logs/`.

**Q1.7  GPU present but training is slow or clocks drop?**
First confirm `torch.cuda.is_available()` is true and the device resolves to the GPU. Laptops with hybrid graphics may throttle; see the device and VRAM panels in Settings, and disable system power saving if needed.

**Q1.8  Can I skip the virtual environment?**
You can, but it is not recommended. The launchers (`run_main.bat` / `install.bat` at the repo root, and the entries plus developer shortcuts under `scripts\`) do not require a venv in the folder — `XCCV_PY` can point to any Python 3.11 environment. Mixing multiple torch versions is error-prone; prefer one environment per project.

**Q1.9  How do I install and launch on Linux?**
On Ubuntu 22.04 / 24.04 (x86_64):

```bash
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv libgl1 libglib2.0-0 fonts-noto-cjk
# Building the desktop shells from source also needs (release packages skip this):
sudo apt-get install -y build-essential pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev \
  libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf
bash install.sh     # creates venv, installs dependencies, writes python_path.txt, checks the env
bash run_main.sh    # launches the workbench; other platforms: bash scripts/run_*.sh
```

> Ubuntu 22.04's official `python3.11` is rc1 and 24.04 ships only 3.12, so use the deadsnakes PPA as above (or install 3.11 with a tool such as `uv python install 3.11` and point `XCCV_PY` at it).

The release package ships prebuilt Linux desktop shells (`xccv/webapp/src-tauri/target/release/XCcv*`), so extracting it and running `bash install.sh` is enough — no Node/Rust needed; a source checkout builds the frontend and shells in one click: Node.js is auto-downloaded at the pinned v24.24.0 when missing, Rust installs on a y/n prompt when missing, and when the C compiler / Tauri dev libraries are missing `install.sh` lists them and offers an apt-get install prompt (`linker 'cc' not found` means `build-essential` is missing). Register the inference service as a systemd unit with `sudo bash xccv/service/install_service.sh`. Linux known differences: the C# test demo needs the Windows .NET Framework and has no entry; a tray left click opens the menu directly (including "Show inference service window"); desktops without a compositor fall back to an opaque capsule window for the status island. Each platform shell registers a `<exe>.desktop` entry under `~/.local/share/applications/` and installs its icon under `~/.local/share/icons/hicolor/512x512/apps/` on launch (unchanged files are not rewritten), so the taskbar/dock shows the platform icon and name.

**Q1.10　How do the pip / wheel form and the desktop release package relate? How do I install offline?**
The two are **parallel distribution tracks**: the desktop release package (source + prebuilt shell exes) carries the platform windows; the wheel form is a **single distribution** `xccv-<ver>-py3-none-any.whl` — the algorithm engine and the platform backends in one package (both the `xccv` and `xccv-engine` CLI entries ship with it), targeting engine use, inference services, headless bridge hosts and deployment automation. Installation and CLI usage: the README "pip / wheel distribution" section and [Engine_API_and_CLI_EN.md](Engine_API_and_CLI_EN.md). Runtime data lands in the user data root (Windows `%APPDATA%\XCcv`, Linux `~/.local/share/xccv`, overridable via `XCCV_HOME`), never inside the virtual environment; `xccv doctor` prints the current form and data root. Cross-machine deployment on Linux is natively served by install + systemd (`xccv/service/install_service.sh`); the container (`docker/Dockerfile`) is an optional appendix only.

Offline environment (wheelhouse):

```bash
# Online machine: download the bundled base deps + web deps (torch etc. per the README policy, official index)
pip download numpy==2.4.6 opencv-python==4.11.0.86 Pillow==13.0.0 PyYAML==6.0.3 \
  natsort==8.4.0 psutil==7.2.2 requests==2.34.2 loguru==0.8.0 \
  fastapi==0.168.0 uvicorn==0.56.0 websockets==17.1 pydantic==2.13.5 \
  python-multipart==0.0.34 -d wheelhouse/
pip download torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 -d torchhouse/

# Offline machine: local wheel + wheelhouse (--no-index)
pip install --no-index --find-links wheelhouse/ xccv-<ver>-py3-none-any.whl
XCCV_HOME=/data/xccv xccv doctor    # offline self-check; pre-place weights under <data root>/weights/
```

The CI `offline-wheelhouse` job exercises this path on every release.

---

## 2. Weights and sample data

**Q2.1  Why are there no `.pt` / `.pth` weights in the repository?**
This project does not distribute any model weights. Weight licenses differ (Apache-2.0 / AGPL-3.0 / vendor-specific) and redistribution risks license contamination. The platform provides download and build scripts; users obtain weights under each publisher's terms.

**Q2.2  AI-assisted annotation says weights are missing?**
SAM-family weights are required (e.g. `sam2.1_t.pt`, `mobile_sam.pt`), placed in the engine weights folder `xccv/engine/weights/sam/`. Fetch them with the downloader:

```bat
python tools\download_weights.py --family sam
```

When missing, the smart polygon, brush and batch pre-annotation buttons show guidance; all other annotation features are unaffected.

**Q2.3  CIF / SubspaceAD reports a missing backbone?**
CIF needs the DINO ViT-B/8 weights (`xccv/engine/weights/dino/dino_vitbase8_pretrain.pth`, or env `XCCV_DINO_CKPT`). SubspaceAD prefers a local `xccv/engine/weights/dinov2/` directory (or `XCCV_DINOV2_CKPT`); when absent locally it may download standard DINOv2 weights via transformers from Hugging Face. On restricted networks set `HF_ENDPOINT=https://hf-mirror.com`. Both can be fetched with `python tools\download_weights.py --family dino`.

**Q2.4  How to prepare baseline pretrained weights (YOLO COCO / ImageNet / SAM / DINO) all at once?**

```bat
python tools\download_weights.py --list      # list weights and readiness
python tools\download_weights.py             # download as needed (--family per family)
```

All weights land under the engine weights folder `xccv/engine/weights/` in per-family
subfolders (YOLO / torchvision into `ultralytics/` and `torch/hub/checkpoints/`;
SAM / DINO / DINOv2 into `sam/`, `dino/`, `dinov2/` — all gitignored). For offline
machines, download on a connected machine and copy the folders over, or see the
offline guide: `python tools\setup_env.py --offline`.

**Q2.5  Where does the maskrcnn18 slim init weight come from?**

- Build it (recommended): `python tools\build_maskrcnn18_init.py` (six self-checks, produces `weights/maskrcnn18_slim_init.pt`);
- Convert from mmdet: `python tools\convert_mmdet_r18.py weights.pth --out weights/maskrcnn18_slim_coco.pt`.

Both outputs are plaintext `.pt`. The training panel's "slim head FPN64" + pretrained option injects them automatically; the self-built init takes precedence.

**Q2.6  Where are the defect-synthesis sample images?**
The sample backgrounds and defect cutouts (~33 MB) are distributed separately: download `XCcv-Platform-testdata-0.8.0.zip` and extract into `xccv/defectgen/` (yielding `testdata/`). Without it the synthesis UI still works — point it at your own background and cutout folders.

**Q2.7  Can weights be committed to git?**
Not recommended and not necessary. `.gitignore` excludes the engine weights folder `xccv/engine/weights/` (including the runtime-downloaded sam/ dino/ dinov2/ subfolders) and `*.pt/.pth/.onnx/.engine/.xva/.xcs`. For team sharing use object storage or release-page attachments.

---

## 3. Data annotation

**Q3.1  Which annotation forms are supported?**
Rectangles and polygons. For classification use a rectangle annotation with `label` set to the class (or organize by folder); for OCR use a rectangle with `label` set to the text. Results are saved automatically as labelme-compatible `.json` files named after the image.

**Q3.2  What are "OK / good / normal / qualified / negative / background" folders for?**
Unannotated images under such folders are treated as pure background samples in training and validation (the training panel enables "negative-sample training" by default). The model learns that nothing should be detected there, reducing false positives. Aim for OK : defect ≈ 1:1–1:2.

**Q3.3  How do I use the three AI annotation modes?**

- `S` smart polygon: left-click the target, preview the contour live, right-click to undo an anchor, Enter to confirm;
- `B` brush: left stroke unions into the shape, right stroke subtracts;
- `L` single-image smart annotation: generates annotations for the current image; "Tools → AI batch pre-annotation" handles a whole folder.

**Q3.4  Is the annotation format labelme-compatible?**
Yes. `shapes/label/points/shape_type/imagePath` are standard fields; the platform adds a few extra fields (e.g. provenance markers) that do not affect opening files in labelme.

**Q3.5  How do I maintain the class list?**
The first annotation prompts you to create `labels.txt`; the annotation page's merge / rename tools unify class names; export and training validate against both `labels.txt` and the JSONs to avoid mismatches.

**Q3.6  How do I fix a wrong annotation quickly?**
Select a shape in the list to edit its vertices; `Ctrl+Z` undoes; "AI review this image (suspected misses)" lists detections without annotations for one-click completion.

---

## 4. Model training

**Q4.1  `CUDA out of memory` — what now?**
From cheapest to most involved: ① reduce batch size (4→2→1); ② reduce training input size (augmentation "resize"); ③ enable "freeze pretrained backbone" and AMP; ④ for R-CNN enable the "lightweight mask head"; ⑤ the P2 small-object head costs about 2x the memory — start from batch size 2.

**Q4.2  Loss flat or NaN?**
Check the **loss auto-diagnosis** on the training-completion page: underfit → more epochs; overfit → use best weights or fewer epochs; NaN → lower the learning rate and inspect empty or corrupt annotations; enable "deterministic training" when you need reproducibility.

**Q4.3  Validation metrics look great, but the line leaks or over-flags?**
Check five things: ① are lighting and fixture consistent with the training data; ② overfitting (see diagnosis); ③ are platform and deployment parameters the same (use the deployment "consistency self-check"); ④ data imbalance (OK share); ⑤ **a threshold tuned on the test set is not a production guarantee** — re-validate on a fresh batch of line images.

**Q4.4  Two runs on the same project differ?**
Deep learning is nondeterministic by default (cuDNN autotuning, parallel sampling). With "deterministic training" enabled, the same machine + seed + dependencies yields identical metrics (slightly slower), and `run_manifest.json` marks `deterministic=true`.

**Q4.5  Which model is fastest?**
Classification < detection < segmentation; within a task, n/s variants < R-CNN50. For speed pick `yolo11n` (detection), `yolo11n-seg` (segmentation), `resnet18` (classification); a TensorRT FP16 export is faster still.

**Q4.6  How to choose among the three anomaly-detection backends?**

| Backend | Training | Use case |
|---|---|---|
| PatchCore | Unsupervised, OK images only | Zero-training baseline; first choice with sufficient data |
| CIF | Few-shot (k-shot) + DINO features + fuzzy hypergraph | Very few defect samples, complex textures |
| SubspaceAD | Few-shot + DINOv2 PCA subspace | Few-shot with limited compute |

All three hide epoch-like parameters automatically and show stage-based progress.

**Q4.7  How to configure tile-based training?**
Enable "tile-based training" in the training panel (R-CNN family) and set the tile side (multiples of 32 are best). Background tiles keep 15%, 10% full images are mixed in, and validation always evaluates full images. **Inference must tile as well** (testing platform "4K tiled inference" or service `tiled=true`), otherwise the two sides are treated differently.

**Q4.8  What does training produce?**
`best.pt` (plaintext weights) plus `metrics.json` and `run_manifest.json` (environment fingerprint and configuration snapshot); with "save per-epoch weights" also `epoch_weights/epoch_NNN.pt` — a new run clears old epochs.

**Q4.9  Transfer-learning weights have a class mismatch?**
The platform validates the class table and rejects mismatches with a "regenerate" hint. For cross-class transfer, first generate pruned or init weights on a dataset with the same classes, or use "pre-training pruning" to rebuild for the current dataset.

---

## 5. Testing and project review

**Q5.1  How do I tune thresholds?**
Sliders on the Standard page act in real time; on the Project review page, dragging dimension thresholds (confidence / area / short side / long side / gray difference) only re-groups already-computed results — no repeated inference.

**Q5.2  What do "evaluated / not evaluated" mean on the review page?**
Evaluated = images with GT or an OK mark (grouped into correct / miss / over-flag); not evaluated = unlabeled production images (grouped into OK / NG by whether detections pass the threshold). The two are counted separately; curves switch with the current scope.

**Q5.3  Why aren't anomaly scores 0–1?**
Anomaly models use z scores (`1/conf−1`, unbounded); sliders and curves render with a dynamic bound. Classification uses probabilities, detection uses confidence — the score semantics are declared by the model and the UI adapts.

**Q5.4  Does A/B comparison re-run inference?**
No. Comparisons with identical weights and parameters are cached and reused; closing and reopening the window does not re-run.

**Q5.5  How to handle 4K images?**
Tick "4K tiled inference" on the testing platform: sliding-window tiling with overlap-aware merge; pair it with "tile-based training" so both sides are treated the same way.

**Q5.6  What export formats are available?**
Unified JSON, labelme and COCO; batch runs also emit rendered images and summaries (per-class counts, timings, GT-matching statistics).

---

## 6. Model tools (pruning / accelerated export)

**Q6.1  Accuracy dropped after pruning — how to recover?**
Pruning cuts channels by L1 norm, aligned to multiples of 8, always skipping the classifier head, detection heads, RPN and industrial modules. Prune 20–40% then fine-tune a few epochs on the original dataset; you can A/B the pruned model against the original directly on the testing platform.

**Q6.2  Why can't YOLO be pruned?**
Torch-Pruning's grouping on the ultralytics graph explodes memory exponentially, so the platform disables it deliberately with an explanation. Expert mode `XCCV_YOLO_PRUNE=1` force-enables it (run in a separate process; the memory watchdog will stop a runaway job).

**Q6.3  Can pruning or acceleration be stopped midway?**
Yes. "Emergency stop" terminates the subprocess immediately; atomic writes leave no half files, and source weights are untouched.

**Q6.4  TensorRT export says "TensorRT runtime not found"?**
Install a TensorRT runtime matching your local CUDA major version into the project virtual environment: `venv\Scripts\pip install tensorrt`; or set `TENSORRT_DIR` to a folder containing `nvinfer_10.dll`. Export requires an NVIDIA GPU; the path shown in parentheses at the end of the error is the current environment.

**Q6.5  The engine fails to load on another machine?**
TensorRT engines are bound to the GPU compute capability and TensorRT version at build time. Across GPUs you get an explicit "please regenerate on this machine" message rather than a misleading corruption error. Re-export from the source weights on the target machine.

**Q6.6  Is the exported `.engine` plaintext?**
Yes. The container header (XCVE) records classes, input size, build compute capability and TensorRT version, unencrypted; the loader checks compatibility before deserialization.

**Q6.7  Which export targets are available?**
The acceleration panel offers a TensorRT engine (`.engine`), an OpenVINO model (`.ovir`) and an ONNX model (`.onnx`). TensorRT needs an NVIDIA GPU; OpenVINO and ONNX export on CPU, and loading needs the respective runtime. Input size accepts `640` or `HxW` (e.g. `586x1920`; rectangular works best when it matches training). Exported models load directly in the testing platform.

---

## 7. Deployment and inference service

**Q7.1  The service won't start or the port is taken?**
Check the tail of `platform_data/logs/service.log` in the deployment platform; change the port (editable in the panel) or stop the old service first. The service is single-worker (multiple workers would double-occupy VRAM).

**Q7.2  Where is the API key, and how do I rotate it?**
Generated on first start and stored in `platform_data/service/config.json`; the deployment panel can copy or regenerate it (the service restarts automatically after the port is released). Header: `X-XCcv-Key`.

**Q7.3  Can other machines access it?**
By default it listens on `127.0.0.1` only. Before switching to `0.0.0.0`: configure the model-path whitelist (enforced for non-loopback), safeguard the API key, and review the network isolation policy.

**Q7.4  The C# test card fails to compile?**
The system .NET Framework `csc.exe` is required (present by default on Windows 10/11). You can also run `xccv\service\csharp\build_demo.bat` manually to see the compiler errors. The demo is WinForms and needs a desktop session.

**Q7.5  "Consistency self-check" reports a mismatch?**
The self-check runs one image through both local inference and the HTTP service, comparing boxes by IoU (≥0.98) and score deltas (<0.02). Mismatches usually mean different weights, parameters or preprocessing on the two sides: check loaded model paths, conf/iou, and whether tiling is enabled.

**Q7.6  Does the service ever return weights?**
Never. No endpoint returns weight bytes; models load only inside the service process, and endpoints return unified JSON or overlay images.

**Q7.7  How to register it as a Windows service?**
`xccv\service\install_service.bat` (needs NSSM and admin rights) provides a template: set `NSSM`, `SVC_EXE`, `SVC_ARGS`, `APPDIR`, then verify with `sc query XCcvInferenceService`.

---

## 8. Flow chart and classical operators

**Q8.1  How many operators are there?**
59 built-in operators, 68 nodes on the canvas once container and output nodes are counted, plus 9 official templates. `python tools\doc_reconcile.py` audits these numbers to keep docs and code in sync.

**Q8.2  Workbench ("classical platform") vs flow chart — what's the difference?**
The workbench is for single-operator trials and chain validation (quick visual checks and parameter tuning); the flow chart is for production-grade orchestration (multi-branch, per-image execution, result merging, packaging). Both share the same operators and port definitions.

**Q8.3  Are custom operators safe?**
Custom operators run your script locally via `exec`, guarded by an AST whitelist (only numpy / cv2 / math / statistics imports, no double-underscore attributes, restricted builtins). This is a controlled environment against mistakes, **not a sandbox against malicious code**. Do not run flow JSON files or operator packages from unknown sources.

**Q8.4  Do external operators (HALCON / VisionMaster) still work?**
External operators use a plugin backend: the repository ships an OpenCV demo backend (common operator names run out of the box); real vendor SDKs are implemented by users against the `ExternalEngine` interface and registered — nodes and flows need no changes. No vendor adapters or SDK files are distributed.

**Q8.5  How do I use `.xvap`?**
"Pack flow" seals the flow JSON and selected models into a single `.xvap` (plaintext container); "unpack flow" on another machine restores the flow and a `flow models/` folder, rewriting model references to local paths. The inference service can also load `.xvap` as a resident flow.

**Q8.6  A node fails when the flow runs?**
Node errors are isolated: the node turns red, downstream is marked skipped, and independent branches continue. Check the node-level error in the run log at the bottom-right of the workbench or flow page, and trial-run nodes one by one to locate the parameter problem.

---

## 9. Open source and licensing

**Q9.1  What is the license? Can I use it commercially?**
This project is AGPL-3.0; the training stack depends on ultralytics (AGPL-3.0). AGPL allows commercial use, but **offering it over a network triggers the source-disclosure obligation**. For closed-source integration, evaluate ultralytics' enterprise licensing yourself.

**Q9.2  Where are third-party components and paper citations recorded?**
`THIRD_PARTY_NOTICES.md` (components, licenses, usage) and `CITATIONS.md` (papers); full license texts in `licenses/`.

**Q9.3  Can I submit PRs?**
Yes, welcome. Contributions are accepted under DCO 1.1 (`git commit -s`); the PR template requires declaring third-party code provenance. See `CONTRIBUTING.md` for the third-party admission rules and contamination protocol.

**Q9.4  How do I report a security issue?**
Do not open a public issue. Use the private channel in `SECURITY.md` (GitHub Security Advisories or email) with reproduction steps and environment details.

**Q9.5  Where is the documentation, and how does it stay current?**
Read in this order: `README*` → `docs/quickstart*` → this FAQ → `CHANGELOG*`. Operator and model counts are audited by `python tools\doc_reconcile.py` to keep docs and code in sync.
