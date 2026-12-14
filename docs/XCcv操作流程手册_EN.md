# XCcv Operation Workflow Handbook (V0.8.3)

> For first-time users, organized by platform: **Annotation → Training →
> Testing → Deployment + Model Tools + Flow**. Each chapter follows
> "goal → steps → outputs"; only common commands and parameters are covered.
> The Chinese edition (`XCcv操作流程手册.md`) is the reference for UI wording;
> English UI wording follows the in-app language switch.
> Maintained by: Arbhh

## 1. Annotation Platform (labelme)

1. Opening: the "Annotation Platform" card on the main window; "Open
   Directory" at the top selects the dataset folder (structure: images +
   same-named .json annotations; sub-folders organized by class).
2. Labeling a defect: `Rectangle` (Ctrl+R) or `Polygon` (trace the contour);
   type the defect name (e.g. "black dot") into the popup label box. Keep
   naming consistent within one directory.
3. Small targets / complex contours: press `S` for **AI-assisted polygons**
   (click a target and the outline is traced; left-click adds points /
   Shift carves out / double-click finishes); `B` toggles brush mode.
4. Batch pre-annotation: "Tools → AI batch pre-annotation" — pick a model,
   run the folder, then correct manually.
5. **Missed-label review**: "Help → AI review current image (suspected
   missed labels)" — pick a detection weight once (remembered); regions the
   model detects that do not overlap existing annotations are listed for
   you to accept.
6. **OK images**: put them into sub-folders named `OK` / `良品` / `正常` /
   `合格` and **do not annotate them** — training treats them as background
   when "negative-sample training" is on (a `[OK]` badge shows in the list).
   Right-click an image to "set this folder as the OK directory".
7. **Ignore regions**: draw a rectangle/polygon over ambiguous areas
   (reflections, brushed textures) with the label `__ignore__` — annotations
   overlapping it heavily (>50%) are dropped in training/evaluation and
   detections inside are not counted (approximate semantics; background
   inside still participates in learning — not a "delete annotation" tool).
8. Labeling quality tips: "Help → Labeling quality tips".

## 2. Training Platform

1. "＋ New project": project name + dataset path + task type
   (detection / segmentation / classification / unsupervised anomaly
   detection / OCR) + model. Beginners should pick lightweight models
   (yolo11n / yolo11n-seg / maskrcnn18 / resnet18; patchcore for anomaly
   detection; crnn for OCR).
2. Data health check: click "Data health" for hints/warnings (class
   imbalance, too few samples, suspected duplicates, **OK negative ratio**,
   **instances too small after scaling**, **ignore regions**) and follow the
   suggestions or ignore them. The **data grid** under dataset visualization
   is a thumbnail wall of all images (filter by label / OK-only /
   unlabeled-only / including ignored; double-click opens the system image
   viewer; filters re-render instantly). The **train/val split ring** is
   linked live to the "train ratio" / "val ratio" parameters — changing a
   parameter redraws it with the current ratio in the center.
3. Unsure about parameters: click "Smart recommended config" to apply
   (frozen backbone / industrial optimization / epochs / augmentation
   probabilities) in one click. **The training-free paradigm (anomaly
   detection)** has no epochs: quick config switches to "support-set size /
   augmented samples" tiers (quick library 2 / balanced 4 / high-quality 8);
   expert mode hides epoch parameters and shows staged progress (feature
   extraction & library build → calibration → validation); the Loss area
   shows training-free copy and the AUROC curve.
4. Start training: "Start training" on the right. Watch curves and per-epoch
   metrics; training can be stopped mid-run (YOLO excepted, engine-controlled).
5. After training: **per-class metrics table** (TP/FP/FN/precision/recall/
   AP@50 per class, column widths auto-fit) + automatic Loss interpretation
   (underfit/overfit hints) + OK-negative false-detection stats.
6. The augmentation strategy "effect preview" applies to **all checked
   operators**: each operator is coin-flipped per its probability and applied
   to a sample image; the preview notes which operators actually fired.
   Changing any parameter or clicking "shuffle" re-previews instantly. See
   control tooltips for operator meanings.
7. Optional (expert mode): negative-sample training (default on), P2 small
   target head (YOLO), slim head (maskrcnn18), grayscale training (when color
   carries no signal), tile training (large images / small targets),
   **deterministic training** (same machine + same seed reproduces; default
   off).
8. Artifacts: each training record = best.pt (plaintext weights) +
   metrics.json + **run_manifest.json** (environment / data fingerprints /
   full parameters, for on-site reproduction and traceability).

## 3. Testing Platform

1. Two tabs at the bottom (left of the status bar): "Standard" and "Project
   review":
   - **Standard**: freely load weights and images for single/batch testing;
   - **Project review**: pick a project + training record (weights located
     automatically); by default it batch-runs the training dataset (or
     "Browse…" to any production folder). One load, one inference; results
     go to a temporary cache that is cleaned when the platform closes or the
     project changes.
2. Single image (Standard): open an image → inference runs automatically;
   the confidence/IOU sliders update results live (IOU default 0.20).
3. Batch testing (Standard): "Batch run…" picks a folder (with
   sub-folders). When done:
   - Statistics summary (detections / per-class detections / latency
     min·p50·avg·max / VRAM; the first image pre-warms the model; a
     **suspected GPU clock-drop warning** appears when applicable);
   - **Verdicts & reflow**: mark images "OK / Missed / Overkill / Uncertain"
     (a suggested column is provided); one-click "reflow to training set"
     for problem images (with original annotations or prediction boxes →
     pending-label folder);
   - **Model A/B comparison**: load a second weight to re-run the same
     images; per-image A-better / B-better / equal verdicts with an overall
     share bar under the stats line. Results are cached by model +
     parameters — closing the window accidentally and reopening with the
     same B model reuses the cache without re-inference; artifacts at
     `检出结果/比对.json`.
4. **Project review** (recommended for daily acceptance):
   - The "Evaluated / Not evaluated" switch above the thumbnail wall:
     evaluated shows the Correct / Missed / Overkill groups (OK-image rules
     match the training platform's folder names); not-evaluated shows GT-less
     production images split into **detections above threshold = NG / none =
     OK** for visual confirmation. Double-click a thumbnail to view results
     inside the platform: box tasks show the detection overlay — green =
     above-threshold detections, red = filtered detections (from the saved
     review results, no re-inference); anomaly/classification show an image
     score or predicted-class banner; a "open with system viewer" entry is
     kept in the window.
   - The **dimension threshold** panel (V0.7.2 sweep-curve semantics): curve
     readings = totals at the threshold line — green = OK (GT-matched
     detections at the threshold), red = overkill (unmatched detections,
     including OK false detections), blue = missed (GT total − correct,
     including threshold-filtered matches); correct + missed always equals
     the GT instance total. Axes are fixed: confidence is always 0-1, other
     dimensions run 0 to the batch max (rounded out); y = counts. The line's
     drag range is clamped inside the axis; hovering thickens it for
     grabbing; thresholds can be **dragged** or **typed** directly, and
     regrouping is instant **without re-inference**; "participates in
     filtering" controls whether the dimension enters the flow diagram;
     with multiple dimensions enabled, curves are computed jointly with the
     other dimensions fixed at their thresholds.
   - "Apply to detection flow" writes the confidence into the project's
     detection flow; "Generate flow template" arranges all enabled
     dimensions into a flow saved at `flow/<time>_<model>.json` in the model
     folder; a dialog confirms completion with a "go to flow platform"
     shortcut that launches and loads it (single-instance forwarding).
   - Batch parameters (conf / IOU) are editable in the review control row;
     click "Start review" to re-run inference.
5. 4K images: check "4K tiled inference" (paired with tile training).
6. Export: pick the detection format in batch settings (xcv / labelme / coco).
7. **UI language**: the main-window "Settings" dialog has "UI language"
   (Chinese/English) next to the theme setting; after saving **all windows
   switch automatically** (the main window rebuilds instantly; platform
   windows rebuild without restarting the process); the preference is shared
   across platforms. English covers resident UI text, tooltips, dialogs,
   chart text, operator display names and the flow canvas (toolbar / node
   library / node titles); runtime log bodies remain Chinese for now.

## 4. Deployment Platform (Inference Service)

1. "Inference service" card → start; first load takes about 5-10 seconds.
   While running, a **GPU status bar** shows at the top of the page
   (performance state / temperature / power / utilization; P6/P8 = clock
   drop, see `docs/显卡掉频排查指引.md`).
2. Model loading: model path + alias (C# calls by model_id). API docs at
   `http://127.0.0.1:<port>/docs` while the service runs.
3. **Consistency self-check**: pick the same image, infer locally and via
   HTTP, compare box by box (IoU≥0.98, score diff<0.02) — one click to
   localize "the two sides differ".
4. C# host software: bundled `XCcv.Vision.Sdk.cs` + demo (third card of the
   deploy platform compiles it in one click).
5. Closing the window keeps the service running (tray); the tray menu can
   stop/exit.

## 5. Model Tools

1. **Acceleration**: pick a training record → export TensorRT FP16/FP32
   .engine (GPU required; re-export on this machine after changing GPUs).
2. **Pruning**: classification / R-CNN use real pruning; YOLO fails fast by
   default (expert env `XCCV_YOLO_PRUNE=1` forces it).
3. **Transfer learning**: continue training from a starting weight.
4. **Defect generation**: synthesize defect samples with AI to expand small
   classes (fourth card, standalone window).
5. After picking a model, a **model profile** line shows at the bottom:
   class count / OK negatives / data fingerprint / training environment.

## 6. Flow Platform (Traditional Vision + AI Cascade)

1. Node library on the left; drag onto the canvas and connect; "run preview"
   inspects single-step outputs; the log panel helps troubleshooting. Beyond
   confidence/size/area/region, detection filters include **short/long-side
   filter, foreground-ratio filter and grayscale-diff filter** (the flow
   generated by the threshold panel one-click is composed of these nodes).
2. Nine official templates (including **cascade: detect → crop → secondary
   classification re-check**, cascaded segmentation, merge-all-targets, etc.)
   — fill in template parameters and run.
3. Batch run: unified JSON + overlay images on disk; pack as .xvap for the
   deploy service.
4. External operators: HALCON (24.11) / VisionMaster (4.4, hardware license
   required) nodes.

## 7. Typical Closed Loop (Recommended Path)

```
Annotate 30-50 images → train (lightweight model + negatives) → batch-test
on the testing platform (distribution / per-class table) → missed-label
review + reflow problem images → retrain → when satisfied, accelerate-export
→ deploy the service → re-verify thresholds on production images
(checklist: testing-set thresholds ≠ production-wide thresholds)
```
