# XCcv Multi-functional Vision Platform · User Manual

> Per-platform operations manual: **annotation → training → testing → model
> tools → flow → deployment**, plus cross-machine deployment and monitoring for
> the inference service, the recommended end-to-end loop, directory layout and a
> quick FAQ. Chinese edition: [使用手册.md](使用手册.md). Common commands only;
> screenshots reference the Chinese UI. For troubleshooting see
> [FAQ_EN.md](FAQ_EN.md); the step-by-step tutorial is
> [quickstart_EN.md](quickstart_EN.md).

## 1. Platform Overview

- The platform consists of ten independent desktop programs: main window (XCcv),
  annotation, training, testing, model loading, C# test, flow editor, model
  tools, inference service (deployment) and defect synthesis — taskbar and Task
  Manager distinguish them by icon and process name; they do not interfere.
- Opening: double-click `run_main.bat` (Windows) or run `bash run_main.sh` (Linux)
  for the main window and launch the sub-platforms from its cards; the
  `run_*.bat` (Windows) or `bash scripts/run_*.sh` (Linux) scripts start
  sub-platforms directly. Closing a window is not quitting: programs with a tray
  presence exit from the tray menu. On Linux the C# test entry is not available
  (it needs the Windows .NET Framework) and a tray left click opens the menu.
- Language and theme: switch Chinese / English and light / dark in the main
  window's Settings; every platform window restyles automatically and the
  preference is shared.
- Each platform launches its own background service (bridge services for the
  main window / annotation / training / testing / flow / tools, the inference
  service for deployment, a dedicated web service for defect synthesis); exiting
  the platform reclaims it — no leftover processes.

## 2. Annotation Platform

1. **Open**: the annotation card in the main window; "Open directory" picks the
   dataset folder (images + same-named `.json` files, sub-folders organized by
   class).
2. **Annotate a defect**: `Rectangle` (Ctrl+R) or `Polygon` (trace the contour);
   enter the defect name in the label box (e.g. "black spot") and keep naming
   consistent within a folder.
3. **AI smart polygon** (S): one click on the target auto-traces — left-click
   adds/merges, Shift+left-click excludes, right-click undoes the last anchor,
   double-click finishes. The segmentation model loads in the background with a
   progress banner on first use.
4. **Brush** (B): left-drag to paint (union), right-drag to erase; wheel or
   `[` `]` adjusts width; without a default class the label picker opens before
   committing.
5. **Single smart annotation** (L): runs a detection weight on the current image
   (pick the weight file first if unset).
6. **Batch pre-annotation**: runs the model over a folder for later human
   correction (cancellable; the tree refreshes when done).
7. **AI review (find misses)**: pick a detection weight (remembered); regions
   detected by the model but not overlapping existing annotations are listed as
   candidates to accept; candidates show as amber dashed boxes on the canvas.
8. **Good parts (OK)**: put images into a sub-folder named `OK` (or its
   equivalents) and **do not annotate** — the list shows an `[OK]` badge;
   right-click offers "mark this folder as OK".
9. **Ignore regions**: draw over blurry reflective/ textured areas with label
   `__ignore__` — overlapping annotations (>50%) are excluded at training and
   detections inside do not count (background inside still participates).
10. **Editing and saving**: Ctrl+S saves; Ctrl+C/V/D copy/paste/duplicate; A/D
    switch images (Ctrl+Shift copies annotations to the next); undo/redo,
    vertex dragging, Alt-click to insert points, point/shape deletion; corrupted
    JSON is quarantined as `.corrupt` with a notice.
11. Right-click the dataset tree to "expand all / collapse all"; the statistics
    card shows distribution.

## 3. Training Platform

1. **New project**: name + dataset path + task (detection / segmentation /
   classification / unsupervised anomaly / OCR) + model. Beginners should pick
   light models (yolo11n / yolo11n-seg / maskrcnn18 / resnet18; patchcore for
   anomaly; crnn for OCR).
2. **Data health check**: warnings for class imbalance, scarce samples,
   suspected duplicates, OK negative ratio and ignore regions; the **data grid**
   is a thumbnail wall of the whole dataset (filter by label / OK-only /
   unlabeled); the **split donut** tracks the train/val ratio live.
3. **Parameters**: click "Smart recommendation" when unsure. Quick mode works
   out of the box; expert mode exposes everything (negative training on by
   default, P2 head, slim head, grayscale training, tile training, deterministic
   training). **Training-free anomaly detection** has no epochs — it uses
   support-set / augmented-sample presets (2 / 4 / 8).
4. **Augmentations**: "preview" samples the enabled operators at their
   probabilities and re-previews instantly on any change.
5. **Start training**: live curves (loss / mAP / mAR), per-epoch metrics, the
   training log, and mid-run stopping (except the detection engine).
6. **After training**: per-class metric table (TP/FP/FN/precision/recall/AP),
   automatic loss diagnosis (under-/over-fitting), OK false-positive stats, and
   multi-run comparison in "history".
7. **Artifacts**: each run = `best.pt` (plain-text weights) + `metrics.json` +
   `run_manifest.json` (environment / data fingerprints / full parameters).

## 4. Testing Platform

1. Two pages at the bottom: **Standard** (free loading of weights and images)
   and **Project review** (pick project + run; the weight is located
   automatically; infer the training set once, then drag thresholds).
2. **Single image** (Standard): open an image to infer; tune confidence / IOU
   sliders live.
3. **Batch** (Standard): pick a folder (with sub-folders) → summary (detection
   counts, per-class counts, timing, GPU memory; a warning appears on suspected
   GPU throttling — see the throttling guide).
4. **Verdicts and reflow**: per-image normal / miss / overkill / unsure verdicts;
   problem images reflow into the training set with one click (original
   annotations or predicted boxes → to-annotate folder).
5. **A/B comparison**: load a second weight to re-infer the same batch, verdict
   per image (A better / B better / equal) with an overall ratio bar; results
   are cached per model+parameters and reused.
6. **Project review**: evaluated images group into correct / miss / overkill;
   unevaluated production images group into NG (thresholded detections) / OK;
   double-click a thumbnail to inspect overlays in-app (green = above threshold,
   red = filtered; anomaly/classification show a score banner or class). The
   **dimension threshold** panel re-groups instantly while dragging (or typing)
   thresholds — no re-inference; the three scan curves read the normal /
   overkill / miss counts at that threshold. "Apply to detection flow" and
   "Generate flow template" hand off to the flow platform in one click.
7. **4K images**: enable tiled inference (sliding windows with overlap merging,
   paired with tile training).
8. **Export**: pick the detection format in batch settings (xcv unified JSON /
   labelme / coco).

## 5. Model Tools

- **Acceleration**: export weights to TensorRT engines (`.engine`, NVIDIA GPU
  required), ONNX (`.onnx`) or OpenVINO (`.ovir`). Input size accepts `640` or a
  `height x width` pair (e.g. `586x1920`; matching the training size gives the
  best rectangular results). Accelerated artifacts load directly in the testing
  platform; `.engine` files bind to the build GPU's compute capability — re-export
  on the target machine.
- **Pruning**: classification models support pre-training pruning (pruned init
  weights for transfer learning) and post-training pruning; runs in its own
  process with a memory watchdog and an emergency stop.
- **Custom operators** (shared by the classical workbench and the flow canvas):
  "import / edit / refresh" below the workbench preview. Import accepts
  `.xcvop` (zip, only `op.json`, ≤ 2MB); editing has info / params / ports /
  implementation tabs, with validated hot reload; definitions land in
  `platform_data/operators/`. Scripts may only import numpy / cv2 / math /
  statistics; dynamic execution is banned — load only operators you created or
  trust.

## 6. Flow Platform (classical vision + AI cascades)

1. **Canvas**: the node library on the left carries AI and classical operators;
   drag and wire to compose. Type checks and cycle detection reject bad
   configurations before running; a failing node isolates itself so independent
   branches keep running. The palette and inspector rebuild with the UI language.
2. **Run**: single-image runs show every node's output; whole-folder batches
   write unified JSON and mask images.
3. **Templates**: nine official templates (crop-after-detection,
   detection+segmentation cascades, tile-segment-merge, classical pre-checks,
   cascade second-stage review and more) — replace the parameters and run.
4. **Packaging**: pack a flow with its models into a plain-text `.xvap` file for
   the testing platform and the inference service; unpacks on any machine.
5. **External operators**: an OpenCV demo backend ships in the repository
   (mean filter, threshold, edges, connected components run out of the box);
   real vendor SDKs plug in through the ExternalEngine protocol with zero
   changes to nodes or flows (specification:
   `docs/ONNX模型后端与插件规范.md`).

## 7. Deployment Platform (inference service / model loading / C# test)

1. **Inference service**: "Start service", default `127.0.0.1:8600`, API key
   generated automatically; logs go to `platform_data\logs\service.log`
   (including startup failures). While running, the page shows a GPU status bar
   (performance state / temperature / power / utilization; throttling warnings
   point to the throttling guide). Upload limits are built in (request size /
   pixel count / batch size; exceeding returns 400/413). Closing the window
   keeps the service running (tray); the tray menu stops or quits.
2. **Model loading**: load `.pt / .engine / .onnx` into the running service
   (plain-text artifacts; models stay resident; aliases let hosts call by
   model_id). The window shows the real service state; loading is disabled while
   the service is down. API docs: `http://127.0.0.1:<port>/docs` while running;
   `/metrics` exposes Prometheus counters.
3. **Consistency self-check**: one image through local inference and the HTTP
   service, compared box by box (IoU ≥ 0.98, score delta < 0.02) — a one-click
   answer to "the two sides differ".
4. **C# test**: one-click builds the demo host and connects to the service (the
   SDK is a single file, `xccv\service\csharp\XCcv.Vision.Sdk.cs`,
   .NET Framework 4.5+, compiled by the system csc with no third-party
   dependencies; `xccv\service\csharp\build_demo.bat` does the same). Windows
   only; no entry on Linux.
5. **Desktop island**: a draggable capsule showing live service status with
   quick actions on hover; position follows the shared preferences.

## 8. Cross-Machine Deployment and Monitoring

Loopback deployment on one machine is safe by default: the service binds to
127.0.0.1 and credentials never leave the machine. Exposing the service across
machines requires four production-grade additions: a reverse proxy with TLS
termination, a model-path whitelist, credential governance and monitoring. This
chapter uses nginx for copy-paste configurations.

### 8.1 Deployment Topologies

| Topology | Path | Use case |
|---|---|---|
| Loopback | host and client on one machine, 127.0.0.1 | Default, zero configuration |
| Direct cross-machine | client → service port | Isolated intranets only; credentials and images cross the network in plain text — not recommended |
| Production cross-machine | client → nginx + TLS → service | Recommended; the mainline of this chapter |

Start on boot: on Windows register an NSSM service with `xccv\service\install_service.bat`;
on Linux register the systemd unit `xccv-inference.service` with
`sudo bash xccv/service/install_service.sh` (`Restart=on-failure`, logs under
`platform_data/logs/`; `--print` renders the unit only, `--user NAME` selects the
service account).

### 8.2 Service Configuration

`platform_data/service/config.json` reference for production:

```json
{
  "host": "127.0.0.1",
  "port": 8600,
  "model_dirs": ["D:/models"],
  "allow_any_path": false,
  "health_detail": "minimal",
  "health_require_key": false,
  "ws_max_frame_mb": 64,
  "ws_rate_limit": 60
}
```

- Setting host to 0.0.0.0 or a NIC address exposes the service and tightens it
  automatically: the path whitelist is enforced, `allow_any_path` is forced to
  false, and key-in-query is loopback-only;
- In the recommended topology host stays 127.0.0.1 and nginx terminates TLS;
- `model_dirs` lists the model and flow directories; cross-machine requests may
  only load whitelisted paths;
- `health_detail=auto` grades by source: loopback gets full GPU detail, other
  sources get liveness and version; explicit `minimal` is recommended;
- Restart the service after changing configuration.

Security red line: cross-machine deployments must terminate TLS at a proxy;
credentials and images must not cross public networks in plain text.

### 8.3 Reverse Proxy and TLS Termination

nginx server block example — TLS ends at the proxy and the service only accepts
loopback connections:

```nginx
server {
    listen 443 ssl;
    server_name svc.example.local;

    ssl_certificate     certs/svc.crt;
    ssl_certificate_key certs/svc.key;

    # inference bodies can reach hundreds of MB; relax client size and timeouts
    client_max_body_size 200m;
    proxy_read_timeout  300s;
    proxy_send_timeout  300s;

    location / {
        proxy_pass http://127.0.0.1:8600;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        # WebSocket upgrade trio, required by /v1/ws/infer
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

- X-Forwarded-For records the real client IP for audit; the reverse proxy must
  append the real peer IP with `$proxy_add_x_forwarded_for` and must not pass
  through a client-supplied XFF as-is;
- The service grades loopback vs cross-machine by TCP source; through the proxy
  the source is the local proxy address, and health grading / error masking
  follow `health_detail`;
- Self-signed certificate in one command (trusted intranets; use a CA for
  public services):

```text
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -keyout svc.key -out svc.crt -subj "/CN=svc.example.local"
```

- Query-string check: `?api_key=` is loopback-only; cross-machine calls must use
  the request header.

### 8.4 Credential Governance

- `config.json` generates `api_key` and `metrics_key` on first start; the file's
  Windows ACL is tightened automatically to the current user, SYSTEM and
  administrators;
- The C# test program reads the key from `XCCV_API_KEY` or standard input; the
  deployment platform injects it via the environment so it never appears in
  command lines;
- Rotation: the "regenerate" button, or edit `config.json` and restart;
- `metrics_key` is read-only — hand it to monitoring without inference or
  management rights.

### 8.5 Liveness and Metrics

- Liveness: `GET /v1/health` needs no credentials by default; 200 means alive —
  NSSM-style supervisors work as-is; `health_require_key=true` locks it behind
  the read-only key.
- Metrics: `GET /metrics` emits Prometheus text format, authenticated via
  `X-XCcv-Key: <metrics_key>` or `Authorization: Bearer <metrics_key>`.

```yaml
scrape_configs:
  - job_name: xccv-infer
    scheme: https
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials: "<metrics_key>"
    static_configs:
      - targets: ["svc.example.local:443"]
```

| Metric | Meaning |
|---|---|
| xccv_requests_total | HTTP requests by endpoint / method / status |
| xccv_rejected_total | Admission rejections: queue_full, ws_1009, ws_1013 |
| xccv_infer_seconds | Inference duration histogram by endpoint |
| xccv_model_load_seconds | Model load duration histogram |
| xccv_models_loaded / xccv_models_max_loaded | Model pool residency and cap |
| xccv_gpu_memory_used_mb / total_mb | GPU memory used and total |
| xccv_uptime_seconds | Service uptime |

### 8.6 Two-Machine Drill Checklist

1. Configure the whitelist on the service machine; configure the proxy address
   and key header on the client;
2. Call `/v1/infer/image` over `https://` from the client and verify the unified
   JSON;
3. Plain `http://` direct to the service port is unreachable — only proxy 443 is
   exposed;
4. The Prometheus targets page shows UP and `xccv_infer_seconds` gets samples;
5. The WS channel works through the proxy; trigger a 1009 disconnect with an
   oversized frame to verify the guard;
6. Cross-machine health returns the minimal field set, loopback returns full;
7. Confirm the key never appears in command lines, URLs or proxy logs.

## 9. Recommended End-to-End Loop

```text
annotate 30~50 images → train (light model + negatives) → batch review on the
  testing platform → AI review + reflow problem images → retrain → accelerate
  and export → deploy the service → re-verify thresholds on production images
  (checklist: test-set thresholds ≠ production thresholds)
```

## 10. Directories and Logs

```text
<source root>\
  xccv\             ← platform source (Python packages, web UI, desktop shell)
  run_main.bat      ← main window launcher (the only root-level entry)
  install.bat       ← one-click environment installer
  scripts\          ← per-platform launch scripts (root-relative)
  docs\             ← user manual / FAQ / quickstart / result contract / report
  xccv\engine\weights\ ← engine weights (not distributed; families in README)
  platform_data\    ← user data (logs / projects / artifacts), backup as a whole
```

- Logs live in `platform_data\logs\` (crash.log / main.log / training.log /
  service.log / shell-<platform>.log).
- Weights and sample data are not distributed: baseline weights download via
  `python tools/download_weights.py` (`--list` to inspect); place the rest per
  the README table; defect-synthesis samples come from the separate data pack.

## 11. Quick FAQ

- **"GPU / TensorRT required" when loading an engine**: `.engine` files bind to
  the build GPU's compute capability and TensorRT version — use the same machine
  that exported them, or switch back to `.pt`.
- **Smart polygon not responding**: wait for the top banner to disappear (model
  ready); missing weights show a placement hint in the status bar.
- **Inference service fails to start**: check the tail of
  `platform_data\logs\service.log`; on port conflicts change the port or stop the
  stale python process.
- **400 / 413 on upload**: request body, pixel count or batch size exceeded the
  service limits (default 100 MB / 50 MP / 32 per batch); reduce batch or
  resolution.
- More in [FAQ_EN.md](FAQ_EN.md). Installation: run `install.bat` from the
  release package (all desktop programs included — unpack and install; source
  checkouts are built automatically by the installer).
