# Engine Package and CLI Reference (xccv-engine / xccv CLI)

> Applies to the pip (wheel) form or the source tree. Desktop windows remain
> served by the release package's prebuilt shells; this document targets users
> consuming the engine (inference, training, export) as a library or CLI.
> See the README "pip / wheel distribution" section for artifacts; the offline
> wheelhouse recipe lives in the FAQ.

## 1. The single distribution (xccv)

The platform ships as a **single wheel**: `xccv-<ver>-py3-none-any.whl` =
the algorithm engine (model inference/training/export APIs, dataset IO,
metrics, flow operator engine) plus the platform backends (annotation /
training / testing / deploy service / model tools / flow / defect synthesis),
with the version sourced from `xccv/__init__.py` (read dynamically at build
time).

- **Base dependencies install automatically** (numpy / opencv / Pillow /
  PyYAML / natsort / psutil / requests / loguru, pinned identically to
  requirements.txt), so `import xccv.engine` works right after install;
- **Runtime weights are not shipped** — they still follow the
  explicit-download policy (data-root `weights/`, see installed paths below);
- Optional dependency groups (extras): `xccv[torch]` for the training/deep
  inference stack (**excluding torch/torchvision** — install those first from
  the GPU-appropriate official index, see the README version matrix);
  `xccv[web]` for the inference service and bridge host
  (fastapi/uvicorn/websockets); `xccv[dev]` for build tooling;
- Both CLI entries ship with the package: `xccv` and `xccv-engine` (the
  latter targets engine use).

```bash
pip install xccv-<ver>-py3-none-any.whl
```

## 2. Installed paths (data root)

Under the pip form, all runtime data (logs, projects, weights, service config,
`python_path.txt`) lands in the **data root**, never inside the virtual
environment:

| Platform | Default data root |
|---|---|
| Windows | `%APPDATA%\XCcv` |
| Linux | `$XDG_DATA_HOME/xccv` (defaults to `~/.local/share/xccv`) |

Set the `XCCV_HOME` environment variable to override it (handy for tests and
containers). The weights directory is `<data root>/weights/`: the download
inventory and readiness policy of the source-tree `tools/download_weights.py`
is documented in the FAQ; under the wheel form, place weight files into
`<data root>/weights/` and the engine finds them. `xccv doctor` prints the
install form, package directory, data root and writability.

## 3. Engine public API (`xccv.engine`)

```python
import xccv.engine
from xccv.engine import (
    AUGMENT_OPS, Sample, Shape, TaskType,      # dataset contracts
    Prediction,                                # inference result data contract
    create_model, list_models, load_model,     # model entries (lazy; torch-free import)
    TrainConfig, TrainReporter,                # training config and progress callbacks
)
```

Importing `xccv.engine` does not load PyTorch (model APIs are lazily
forwarded), so torch-less processes (shells/lightweight services) can import
it safely.

### 3.1 Inference

```python
from xccv.engine import load_model
from xccv.engine.io_utils import imread_unicode

model = load_model("best.pt", device="auto")     # model family auto-detected
pred = model.predict(imread_unicode("sample.png"), conf=0.25, iou=0.2)
print(pred.boxes, pred.labels, pred.scores)      # Prediction data contract
```

`load_model` supports `.pt` (platform family formats), `.onnx` (torch-free
backend), `.ovir` (OpenVINO accelerated bundle) and `.engine` (TensorRT).
The persisted result JSON contract is specified in
[result_schema_EN.md](result_schema_EN.md).

### 3.2 Training (requires the `xccv[torch]` stack)

```python
from pathlib import Path
from xccv.engine import create_model, TrainConfig

cfg = TrainConfig(
    task="detection",
    dataset_dir=Path("D:/datasets/defects"),     # labelme style: images + sidecar .json
    output_dir=Path("D:/runs/demo"),
    model_name="maskrcnn18",
    epochs=100, batch_size=8,
)
model = create_model(cfg.model_name, cfg.task, num_classes=3)
metrics = model.train(cfg)                        # final metrics dict; best.pt under output_dir
```

The dataset layout and augmentation keys (`augment_ops`) are covered by the
user manual's training chapter; `AUGMENT_OPS` enumerates the available
augmentation operator names.

### 3.3 Export

```python
from xccv.engine.model_export import export_ov_model, export_engine
from xccv.engine.onnx_runtime import export_onnx_model

export_onnx_model("best.pt", "best.onnx")                    # ONNX
export_ov_model("best.pt", "best.ovir")                      # OpenVINO bundle
export_engine("best.onnx", "best.engine", imgsz=640)         # TensorRT (local TRT required)
```

## 4. Command line

### 4.1 `xccv-engine` (bundled CLI entry)

```bash
xccv-engine version
xccv-engine predict --model best.pt --image sample.png [--conf 0.25] [--iou 0.2]
                    [--device auto] [--out result.json]
xccv-engine eval --model best.pt --dataset <image dir> [--conf 0.25] [--iou 0.2]
                 [--iou-thr 0.5] [--device auto] [--out eval.json]
xccv-engine export --src best.pt --dst best.onnx [--backend onnx|ov|trt]
                   [--imgsz 640 or HxW] [--half 1]
```

- `predict`: single-image inference, prints the result JSON (same structure as
  [result_schema_EN.md](result_schema_EN.md)); `--out` persists it;
- `eval`: walks a directory of images (labelme annotations feed the match
  statistics) and prints a match_stats summary;
- `export`: `imgsz` accepts `640` or `HxW` (e.g. `586x1920`); `--half 0`
  disables FP16; the `trt` backend needs a local TensorRT runtime (optional
  accelerator, not in requirements).

### 4.2 `xccv` (bundled CLI entry)

```bash
xccv version            # print version
xccv doctor             # environment check (deps/GPU/data root/shell readiness)
xccv service --host 127.0.0.1 --port 8600     # inference service (equals xccv.service.main)
xccv bridge --key main [--port N] [--state-file F] [--exit-on-stdin-eof]
                                              # headless bridge host (used by shells)
xccv shell <platform key>                     # launch a desktop shell (release package or built)
```

`xccv service` requires `xccv[web]`; systemd / NSSM registration is described
in the user manual's cross-machine deployment chapter.

## 5. CI artifacts and install matrix

- `wheels` job: `python tools/build_wheels.py` builds the sdist + wheel
  (the wheel is rebuilt from the sdist to prove its completeness), runs the
  contents gate (`tools/check_wheel_contents.py`) and a sha256 manifest, then
  uploads the artifacts;
- `install-smoke`: fresh-venv install smoke on Windows + Linux (including the
  inference service `/v1/health` and the `xccv-engine` CLI probe);
- `installed-contract`: contract tests executed against the installed
  package (`python -I tools/installed_contract.py`);
- `offline-wheelhouse`: offline install smoke for the base+web scope
  (torch and other heavy deps stay on their official index and are not part
  of the wheelhouse).
