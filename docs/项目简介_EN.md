# XCcv Multi-functional Platform · Project Report

> All-in-one offline desktop platform for industrial vision · Document version 0.9.0 · December 29, 2026

> The typeset docx edition ships with the release package (not tracked in git); this file is the same-source Markdown edition.

# Abstract

XCcv Multi-functional Platform is an all-in-one offline desktop suite for industrial vision, covering the full pipeline of data annotation, model training, testing and evaluation, defect sample synthesis, classical-vision operators, flow orchestration, model tools and deployment/inference services. Everything runs locally and the data never leaves the intranet. The platform supports five task families — image classification, object detection, instance segmentation, anomaly detection and OCR — with 14 built-in models; the flow engine ships 59 AI and classical-vision operators (68 canvas nodes) and emits everything through one unified JSON result contract.

On the desktop side the platform consists of ten independent executables hosted by Tauri + WebView2. Each platform launches its own headless Python service and talks to it over a loopback WebSocket bridge; when the shell exits the service is reclaimed with no leftover processes. The UI switches between Chinese and English in one click. The release package ships the full source plus every prebuilt desktop executable — unpack, install and run; source checkouts are covered by a one-click build in the installer. The repository itself stays pure source plus Markdown documentation, backed by 36 automated test modules, 103 end-to-end UI cases and a reproducible release acceptance process; model weights and sample data are fetched by users under their own licenses.

This document targets evaluation, integration and learning scenarios. It outlines the platform's design goals, technical architecture, core features, quality assurance and version evolution, and gives the open-source acquisition path together with the licensing and compliance essentials. Key points of the full text:

- Integrated: annotation, training, testing, synthesis, orchestration, tools and deployment — eight capabilities gathered into one offline desktop platform;
- Orchestrable: 59 built-in operators mix with AI models on one canvas, with a unified JSON contract to integrate against once;
- Fully open source: AGPL-3.0 with plaintext artifacts; the release package carries every prebuilt desktop executable, guarded by 36 test modules and 103 end-to-end cases;
- Low barrier: quick / expert dual-track parameters, nine official templates, bilingual UI and documentation; five steps from data to deployment.
# Chapter 1  Project Overview: Motivation, Background, and Design Goals

## 1.1  Project Introduction

XCcv is positioned as an all-in-one offline desktop suite for industrial vision (defect detection, classification and recognition, instance segmentation). Following the four steps of annotation, training, testing and deployment, a user can take a vision model from data to delivery entirely on an air-gapped industrial PC or office PC. Since V0.8.0 the platform has been fully open sourced under AGPL-3.0, with source code, documentation and the test system published in full.

In terms of capabilities, the platform combines two families: deep-learning-based model training and inference, and flow-chart orchestration of traditional vision operators. Both share the same result-output contract and can be mixed within one flow — the trait that most clearly sets the platform apart from a single-purpose tool chain. The figure below outlines the platform's end-to-end workflow.


![Fig. 1  Platform end-to-end workflow overview](images/fig01_pipeline_en.png)

*Fig. 1  Platform end-to-end workflow overview*

## 1.2  Project Motivation

The project's motivation boils down to four sentences. First, let engineers and QC staff unfamiliar with deep learning independently train and land vision models, by collapsing the professional tool chain into one desktop application. Second, keep data inside the intranet: annotation, training and inference all run locally, with weights fetched by users under their licenses. Third, let traditional vision methods and AI collaborate in the same pipeline instead of replacing each other. Fourth, turn the engineering process itself into an auditable asset — complete tests, bilingual documentation and reproducible release artifacts.

## 1.3  Design Background

Industrial vision inspection has a few salient traits: defect samples are scarce and unevenly distributed, sensors are large while targets are small, production lines tolerate few false detections and misses, and sites are generally isolated from the internet. General open-source tool chains are powerful but hard to install and configure and fragmented across steps, so line staff cannot use them directly; commercial packages are expensive and hard to tailor. The project therefore chose to build a desktop all-in-one platform: lowering the usage barrier with a desktop application, guaranteeing maintainability with a pure-logic engine layer, and balancing usability with stability through a single-installer, multi-process structure.

On evaluation standards, and to match the small targets and tight localization requirements of industrial scenes, the platform adopts a lenient mAP standard (averaged over IoU thresholds 0.10, 0.25 and 0.50) as its primary metric while keeping standard mAP for comparison, so judgments of training quality stay close to production-line reality. This choice came out of an alignment study against mature industry platforms and is one of the important threads in the project's history.

## 1.4  Design Goals

Six design goals were fixed at project inception and have served as the yardstick in every release since:

- One integrated flow: annotation, training, testing, model tools and deployment form a single closed loop — no export/import round-trips across separate programs.
- Fully offline-capable: runtime directories and configuration are fully localized with no dependence on online services; model weights are obtained by users under each publisher's license.
- Zero-background usability: quick and expert dual-track parameters, backed by smart recommendations, templates and global search to lower the expertise barrier.
- Industrial-grade adaptation: targeted optimizations plus engineering means such as tiling and tiled inference for small targets, large images and scarce samples.
- Auditable assets: weights and export artifacts are unified as plaintext, the result contract is a single JSON schema, and the repository carries no weights or sample data.
- Engineering quality: a layered automated test system plus document reconciliation — 36 test modules and 103 end-to-end UI cases must all pass before release.
## 1.5  Core Features at a Glance

After repeated iterations the platform has converged on six core strengths. First, ten dedicated desktop platforms that launch each other, with per-platform taskbar icons and process names. Second, a typed-port flow engine where classical operators and AI models compose on one canvas and run with one click. Third, a unified JSON contract so one integration serves both AI detections and classical outputs. Fourth, acceleration integrated with deployment — prune, export engines, hot-load into the inference service. Fifth, external operators as plugins: the ExternalEngine interface connects vendor SDKs, with an OpenCV demo backend in the repository. Sixth, bilingual documentation and UI with instant switching.

These strengths map onto the chapters that follow: the typed-port flow engine and the external-operator plugin mechanism are detailed in Section 3.6; the unified JSON contract in Section 2.4; pruning, engine export and the resident inference service in Sections 3.5 and 3.7; and the bilingual UI and documentation in Section 4.3. Every capability is covered by the automated tests described in Chapter 5 and can be reproduced from the repository; Chapter 8 explains how to obtain the code, weights, and sample data.

# Chapter 2  Overall Design and Technical Architecture

## 2.1  Overall Architecture

The platform follows a layered desktop-shell + headless-service architecture. The shell is built on Tauri + WebView2 and owns windows, the tray, single instance and process governance; the page layer is a React single-page application calling the Python side over a loopback WebSocket bridge; the Python side hosts the pure-logic engines, the model-asset and unified-JSON contract layer, and per-platform bridge services, while the inference and defect-synthesis services additionally expose local HTTP APIs. Each shell starts its own headless service under supervision and reclaims it through a job object on exit — no leftover processes.


![Fig. 2  Layered view of the platform architecture](images/fig02_architecture_en.png)

*Fig. 2  Layered view of the platform architecture*

## 2.2  Platform Composition and Window System

Ten independent executables form the platform; taskbar and Task Manager distinguish them by icon, product name and process. Every window is frameless with a page-drawn title bar, tray presence, the desktop island capsule, per-platform single instance and second-launch argument forwarding; each shell starts its own headless Python service under supervision and reclaims it through a job object on exit. The table below summarizes the entries.

**Table 1  Platform executables**


| Executable | Platform | Purpose |
|---|---|---|
| XCcv.exe | Main window | Four-workspace navigation (AI / classical / flow / deployment), search, language and theme |
| XCcvAnnotation.exe | Annotation | Rectangle/polygon annotation, AI smart annotation and batch pre-annotation, AI review |
| XCcvTraining.exe | Training | Project-based training, dual parameter tracks, industrial modules, live curves |
| XCcvTesting.exe | Testing | Single/batch inference, standard and project-review pages, A/B comparison, exports |
| XCcvModelLoad.exe | Model loading | Load/unload models into the running inference service |
| XCcvCSharp.exe | C# test | One-click demo build, service connection and consistency checks |
| XCcvFlow.exe | Flow editor | Canvas orchestration, runs, package export, official templates |
| XCcvTools.exe | Model tools | Structured pruning, TensorRT/ONNX export, custom operators |
| XCcvDeploy.exe | Inference service | Service console, API keys, GPU memory, consistency self-check |
| XCcvDefectGen.exe | Defect synthesis | Poisson-blended defect synthesis with an embedded web UI |

The main UI organizes the platforms as cards and navigation: the left sidebar switches among the AI, classical, flow and deployment workspaces, and the top bar hosts global search, language and theme switching, and the inference-service status capsule. The figure below shows the AI workspace page.


![Fig. 3  Main window: AI workspace and global navigation](images/main.png)

*Fig. 3  Main window: AI workspace and global navigation*

## 2.3  Technology Stack Selection

Technology choices revolve around desktop integration and offline availability: the shell is Tauri (Rust) + WebView2, hosting web pages on the OS-provided runtime; the UI is a React + TypeScript + Vite single-page application that also draws the title bars and island pages; services use FastAPI/uvicorn on the loopback interface; training and inference build on the PyTorch ecosystem.

**Table 2  Technology stack**


| Category | Component | Version | Purpose |
|---|---|---|---|
| Language | Python | 3.11 (single venv) | Engine, bridge services and all platform logic |
| Desktop shell | Tauri (Rust) + WebView2 | 2.13 / OS runtime | Ten platform windows, tray, single instance, governance |
| UI | React + TypeScript + Vite | 18 / 5.9 / 7 | Web UI, page-drawn title bar and island pages |
| UI kit | Ant Design / ECharts / uPlot | — | Components, training curves and threshold scans |
| Training | PyTorch + torchvision | 2.7.1 / 0.22.1 | Classification, detection, segmentation, anomaly, OCR |
| Training | ultralytics | 8.4.7 | YOLO train/inference, SAM predictor |
| Acceleration | Torch-Pruning | — | Structured channel pruning (dependency graphs) |
| Acceleration | TensorRT / ONNX (optional) | 10.x / — | Engine and ONNX export, runtime prechecks |
| Deployment | FastAPI + uvicorn + websockets | — | HTTP and WebSocket inference service |
| Deployment | .NET Framework (csc) | system | Single-file C# SDK and WinForms demo |
| Data | OpenCV / NumPy / Pillow | — | Image processing, classical operators, codecs |
| Quality | unittest + Playwright | — | 36 test modules + 103 E2E UI cases |

## 2.4  Key Architectural Decisions

Decision 1: engine/UI separation. The flow engine, model engine, data pipeline and the rest are consolidated into the pure-logic package engine, which is strictly barred from importing UI libraries; core logic can be verified automatically in headless CI environments, and the same engine serves both the desktop UI and the inference service.

Decision 2: a typed-port flow intermediate representation. Node inputs and outputs collapse into three port types — image, result and numeric — so the executor runs type checking and cycle detection before execution, catching configuration errors before they run; session caching and single-node reruns are supported as well.

Decision 3: a unified JSON result contract. AI detections and traditional flows share one result-field definition (schema_version=1, append-only), with boxes, masks, geometry, measurements and verdicts all expressed in the same structure, so a C# host application reads results without distinguishing their origin.

Decision 4: containerized, plaintext model assets. From V0.8.0 on, training weights, epoch weights, TensorRT engines (.engine, XCVE metadata header) and flow packages (.xvap) are unified as plaintext artifacts, and the loading side runs compatibility pre-checks through the container header; the repository and source package distribute no weights or sample data (see Section 3.8).

Decision 5: process model and single instance. One executable and one process per platform, distinguished in the taskbar; heavy workloads such as pruning and engine export run in their own processes; each platform enforces single instance by its own identity, awakening the open window and forwarding arguments on a second launch; on exit the shell reclaims its services through a job object.

Decision 6: one virtual environment, one-click install. All Python dependencies live in a single venv; the installer detects the GPU and picks the wheel source; the release package carries every prebuilt desktop executable so unpack-and-install needs no build toolchain, and source checkouts get a one-click build.

# Chapter 3  Core Features in Detail

## 3.1  Data Annotation Platform

Annotation is a self-built standalone web workbench: a dataset tree on the left, a Canvas 2D stage in the middle and a collapsible card console on the right. Annotations auto-save as labelme-compatible JSON; corrupted files are quarantined as .corrupt with a notice. AI is wired deep into the canvas: S for smart polygons (point prompts with live preview), B for the brush, L for one-click smart annotation, batch pre-annotation across a folder, and AI review that lists suspected misses; missing segmentation weights download automatically with a progress banner.

Beyond drawing and AI tools, the annotation platform provides a statistics panel, class management, undo/redo, copy/paste with multi-select dragging, vertex editing and more, and tunes the contour-simplification tolerance to five decimal places so small-target outlines stay faithful.


![Fig. 4  Smart polygon: prompt-driven contour (green = AI output)](images/标注平台-ai智能标注.png)

*Fig. 4  Smart polygon: prompt-driven contour (green = AI output)*

Annotation runs in its own window (Fig. 5): the three-pane layout adapts to wide and narrow windows; for large targets, a few clicks guide the segmentation model to grow the full outline step by step, with anchors that can be undone and further hand editing.


![Fig. 5  Annotation workbench: dataset tree, canvas and card console](images/标注平台.png)

*Fig. 5  Annotation workbench: dataset tree, canvas and card console*

## 3.2  Model Training Platform

The training platform manages datasets and models per project, covering five task types — image classification, object detection, instance segmentation, anomaly detection and OCR — with 14 built-in models. Parameters come in two tracks: quick configuration and expert mode. In quick mode the system recommends parameter sets automatically from task and data scale; expert mode fully exposes the optimizer, learning-rate schedule, augmentation operators and industrial-optimization switches. Training-free paradigms (PatchCore / CIF / SubspaceAD) hide epoch-related parameters automatically and show progress by phase instead.

**Table 3  Built-in model matrix**


| Task type | Built-in models | Notes |
|---|---|---|
| Image classification | resnet18 / resnet50 / mobilenet_v3_small | Fully supervised training with frozen-backbone and industrial-optimization support |
| Object detection | yolo11n / yolo11s / fasterrcnn | YOLO11 light and standard tiers; Faster R-CNN as the reference baseline |
| Instance segmentation | yolo11n-seg / yolo11s-seg / maskrcnn / maskrcnn18 | maskrcnn18 supports the slim head (FPN64) and self-built initial weights |
| Anomaly detection | patchcore / cif / subspacead | Unsupervised baseline / few-shot hypergraph / few-shot PCA subspace; training-free and phase-driven |
| OCR | crnn | CRNN + CTC, rectangle annotation with the text stored in the label |

For hard industrial cases, the training engine ships a set of optional industrial-optimization modules and training strategies, all enabled via checkboxes in the UI, as shown in the table below.

**Table 4  Industrial optimization modules and training strategies**


| Module / strategy | Category | Effect |
|---|---|---|
| CBAM / ECA attention | Network structure | Channel and spatial attention against complex-background interference |
| DCNv2 deformable convolution | Network structure | Adapts to deformed, position-drifting defect targets |
| Focal-family losses | Loss function | Eases positive/negative and easy/hard sample imbalance |
| P2 small-object head | Network structure | Adds a stride-4 detection layer to lift small-object recall |
| slim head FPN64 | Network structure | Lightweight maskrcnn18 segmentation head, paired with self-built initial weights |
| Negative (OK) sample training | Training strategy | Good-part images act as pure background, directly suppressing false detections |
| Tile-based training + 4K tiled inference | Training/inference strategy | Small targets on large images: tiles in training, sliding-window merge in inference |
| Grayscale training | Training strategy | Removes color interference when color carries no discriminative meaning or lighting drifts |
| Frozen backbone / AMP / TF32 / early stop | Training acceleration | An acceleration combo for small-sample and compute-limited scenarios |
| Deterministic training | Training strategy | Same machine and same seed give identical metrics twice — for reproducibility and acceptance |

Creating a project picks the task and model (Fig. 6); training offers live curves, a training log view, run history and multi-run comparison, with a pre-flight data health check covering annotation completeness, class distribution, duplicates and negative coverage. After training the platform produces a per-class metric table, the plain-text best weights, metrics.json and a reproducible run_manifest.json, with automatic loss diagnosis.


![Fig. 6  New training project: task family and model selection](images/train-creat_project.png)

*Fig. 6  New training project: task family and model selection*

Parameters come in two tracks: the quick track applies a recommended configuration in one click, while expert mode exposes optimizers, schedules, augmentations and industrial modules in full (Fig. 7).


![Fig. 7  Training parameters: quick track and expert mode](images/train-trainsetting.png)

*Fig. 7  Training parameters: quick track and expert mode*

The project info page provides a data grid and a split donut chart: the grid shows the whole dataset as a thumbnail wall with lazy background scanning, filterable by label, OK negatives, unlabeled and ignore regions; the donut tracks the split parameters live (Fig. 8).


![Fig. 8  Data grid thumbnail wall and the train/val split donut](images/train-view.png)

*Fig. 8  Data grid thumbnail wall and the train/val split donut*

Before training starts, a pre-flight check raises actionable warnings such as too-few-samples and suspected duplicates; it also covers the OK negative ratio and ignore regions. Augmentation strategies provide per-operator probabilities with a sampled preview (Fig. 9).


![Fig. 9  Augmentation strategies: per-operator probabilities with sampled preview](images/train-imgsetting.png)

*Fig. 9  Augmentation strategies: per-operator probabilities with sampled preview*

Training runs with live visualization: run history on the left; training progress, loss curve and metric curves on the right, with exact values on hover (Fig. 10); multiple runs can be compared side by side in “compare selected”, showing parameter differences and final metrics.


![Fig. 10  Training visualization: loss curves and run history](images/train-logview.png)

*Fig. 10  Training visualization: loss curves and run history*

## 3.3  Model Testing Platform

The testing platform supports single-image and batch inference: in single-image mode you tune confidence and IOU live, filter detections per class and watch latency; batch runs infer a whole folder and export unified JSON, labelme and COCO formats plus rendered images and a summary. Large frames get 4K tiled inference — sliding windows with overlap merging. Two pages live at the bottom: standard and project review; the review page infers the training set once, then re-groups instantly as dimension thresholds drag — no re-inference; evaluated images split into correct / miss / overkill while unevaluated production images split into OK / NG, with score semantics declared by the model.


![Fig. 11  Testing platform: single-image detection inference with latency display](images/test.png)

*Fig. 11  Testing platform: single-image detection inference with latency display*

On the “Project review” page, pick a project and a training record and the platform batch-infers the training dataset once; from then on, dragging dimension thresholds regroups results instantly, with the threshold-sweep curve and the grouping sharing one metric standard (Fig. 12).


![Fig. 12  Project review page: evaluated / unevaluated zones and dimension-threshold curves](images/test-re.png)

*Fig. 12  Project review page: evaluated / unevaluated zones and dimension-threshold curves*

## 3.4  Defect Sample Synthesis

Scarce, skewed defect samples are the norm in industrial inspection. The defect sample synthesis tool (DefectAugmentStudio) blends defect instances onto good-part images via Poisson fusion to expand scarce defect data: in the extraction step you circle a defect region and the GrabCut engine refines its boundary, then it joins the defect asset library (Fig. 13).


![Fig. 13  Defect synthesis: extraction, placement and Poisson blending](images/defectaugment.png)

*Fig. 13  Defect synthesis: extraction, placement and Poisson blending*

Synthesis supports instance placement, appearance augmentation, three blend modes and batch synthesis with one-click write-back into training data. The tool is its own platform program with an embedded web UI; a Recipe recorder turns an entire synthesis session into a reusable script for batch production. Sample boards ship as a separate data package.

## 3.5  Model Tools Platform

The model tools platform provides pruning and acceleration, and hosts the defect synthesis entry plus a custom-operator workbench. Structured pruning uses dependency-graph grouping to prune channels by norm aligned to multiples of eight, with pre- and post-training pruning in their own process under a memory watchdog and an emergency stop. Acceleration exports TensorRT engines, ONNX and OpenVINO forms; engines land as plain-text .engine files whose container header records classes, input size, build compute capability and TensorRT version, with explicit re-export guidance on another GPU. Custom operators import through .xcvop packages with four editing tabs, validated hot reload and allowlisted script implementations.


![Fig. 14  Model tools: acceleration, pruning and custom operators](images/tools.png)

*Fig. 14  Model tools: acceleration, pruning and custom operators*

## 3.6  Flow Orchestration Engine: Fusing Traditional Vision and AI

The flow orchestration engine is the subsystem that sets the platform apart. The flow editor is its own platform: pick data and flow folders, start from one of the official templates, compose nodes on the web canvas, run single images or whole folders, and pack a flow with its models into a single .xvap file for other machines. The engine ships 59 operators (68 canvas nodes) plus custom script operators and an external-operator plugin protocol.

**Table 5  Built-in operator categories**


| Category | Representative capabilities |
|---|---|
| Image source (1) | Image loading and folder batching |
| Preprocessing (17) | Filtering, thresholding, morphology, edges, frequency, flat-field, affine |
| Location (7) | Blob analysis, template matching, line/circle/corner finding, rectangle fitting |
| Measurement (2) | Distance and angle measurement with tolerance verdicts |
| Cropping (2) | Crop by detections or grid |
| Per-item & list (6) | Per-item operators, list ops, merge back to source |
| Logic (5) | Comparison, arithmetic, conditional routing, merging, boolean ops |
| Detection filters (3) | Filter detections by short/long side, foreground ratio, gray delta |
| AI bridge (11) | Detection, segmentation, classification, per-item inference, second-stage review |
| Output (4) | Unified JSON, in-memory results, image files, CSV tables |
| External (1) | ExternalEngine plugin protocol with an OpenCV demo backend |

The engine ships nine official templates (crop-and-export after detection, detection-plus-segmentation cascade, tile-per-image segmentation with merging, traditional-operator pre-check, and more) covering typical industrial chains; users adapt them as needed. A finished flow can be saved as JSON, or packaged with its models into a plaintext .xvap flow package that the testing platform and inference service load directly.


![Fig. 15  Traditional-vision workbench: operator library, single-operator trials and chained runs](images/传统平台工作台.png)

*Fig. 15  Traditional-vision workbench: operator library, single-operator trials and chained runs*

The figure below shows the cascade template of detection, per-detection cropping followed by segmentation, and merging results back onto the original image: detections on each tile are mapped automatically into the original coordinate system, so full-image detections come out with no extra development.


![Fig. 16  Cascade flow result: detections on tiles (left) merged back onto the full image (right)](images/级联流程效果.png)

*Fig. 16  Cascade flow result: detections on tiles (left) merged back onto the full image (right)*

The flow-chart page lives in the main UI too: flow tree and template list on the left, run entries and visual results on the right; after a single-image trial run, every node's output image and numbers appear in place (Fig. 17).


![Fig. 17  Flow-chart page: flow selection, run and package entries](images/流程图.png)

*Fig. 17  Flow-chart page: flow selection, run and package entries*

“Edit flow” opens the web canvas: the node library on the left has AI-operator and traditional-operator tabs, and dragging connections completes the orchestration; type checking and cycle detection intercept configuration errors before running, and a failing node is isolated — that node fails, downstream skips, independent branches keep running (Fig. 18).


![Fig. 18  Flow canvas: mixed orchestration of AI and traditional operators](images/流程画布.png)

*Fig. 18  Flow canvas: mixed orchestration of AI and traditional operators*

For external algorithms, V0.8.0 turns external operators into plugin backends: the repository ships an OpenCV demonstration backend on which common operator names — mean filter, threshold, edge, connected components — run out of the box; real vendor SDKs (HALCON, VisionMaster, etc.) plug into the canvas once the user implements and registers the ExternalEngine interface, with zero changes to nodes or flows, and the repository no longer distributes any vendor adapters.

## 3.7  Deployment and Inference Services

The deployment family spans three platforms — inference service, model loading and the C# test — with the deployment console as their control center: start/stop the service, switch address and port, copy or reset API keys, toggle the desktop island, watch GPU memory, and run the consistency self-check (one image through local inference and the HTTP service, compared box by box). The service builds on FastAPI, listens on the loopback interface by default and authenticates via a request header; models and flows live in an LRU pool; single, batch, overlay and WebSocket streaming inference are supported; no endpoint ever returns weight bytes.

**Table 6  Main inference-service endpoints**


| Endpoint | Description |
|---|---|
| GET /v1/health | Health check (no auth): version, uptime, VRAM, loaded model count |
| POST /v1/models/load, /unload | Load / unload models (.pt / .engine), idempotent for the same path |
| GET /v1/models/status | Loaded models and their status |
| POST /v1/infer/image, /batch | Single-frame / batch inference returning the unified detection JSON |
| POST /v1/render/overlay | Infer and return the overlay PNG |
| POST /v1/flow/run, /v1/flows/* | One-shot flow inference and the resident flow pool |
| WS /v1/ws/infer | Binary frame-stream inference (first frame carries a parameter header) |
| GET /docs, /openapi.json | Self-hosted offline API documentation |

For easy host integration, the platform provides a C# SDK and a WinForms demo program: the SDK wraps model loading, image inference and result parsing, while the demo walks the full path from loading a model to inspecting JSON results and can be compiled and launched with one click from the deployment page. The figures below show the inference service window and the C# test window.


![Fig. 19  Deployment console and model loading](images/部署平台.png)

*Fig. 19  Deployment console and model loading*


![Fig. 20  C# test: host demo and result parsing](images/csharp_test.png)

*Fig. 20  C# test: host demo and result parsing*

The deployment family also ships a desktop dynamic island: a draggable floating capsule showing service status in real time and expanding quick actions on hover, so on-site staff can track the service without opening the main UI.

## 3.8  Model Asset Management and Weights Boundary

The platform treats model artifacts as the user's core assets. All artifacts are plain text: best weights, epoch weights, pruning outputs, TensorRT engines (.engine with the XCVE metadata header) and flow packages (.xvap) are plain containers that keep only compatibility metadata. The repository keeps its red line of shipping no weights and no sample data: pretrained weights are fetched by users under their own licenses and synthesis samples ship separately; the whitelist .gitignore, the packing script and release verification form a triple guard so such members stay at zero in the release package.

# Chapter 4  Key Technologies and Performance Results

## 4.1  Startup and Runtime Performance Optimization

Startup speed and UI smoothness are the baseline. Engines lazy-load so heavy dependencies arrive only when used; the shell starts its headless service in parallel and reveals the window after first paint, with a selftest mode that verifies the full chain in CI. At runtime, statistics, tree scans and large-image previews run on background threads, and the UI repaints only what changed. The annotation canvas is built on dual offscreen caches and bitmap reuse: a 4K image opens in about 250 ms, panning and zooming hold 60 fps at 4K and high zoom levels, and dense polygons stay interactive.

## 4.2  Inference Performance Baseline

A performance baseline of the inference service was measured on an RTX 2080 Ti with the CPU carrying service overhead; results are in the table below. For typical small industrial images, per-image service overhead is sub-millisecond, while for large images image decoding rather than model inference dominates, pointing the way for later optimization.

**Table 7  CPU-side overhead baseline of the inference service (per image)**


| Input size | Per-image overhead | Notes |
|---|---|---|
| 640 × 640 | ≈ 3.7 ms | Typical small industrial image |
| 2448 × 2048 | ≈ 43.1 ms | Common industrial camera format |
| 4096 × 3072 | ≈ 109.1 ms | 4K format; JPEG decoding dominates |

## 4.3  Data and Training Pipeline

The data pipeline builds datasets entirely in memory, avoiding intermediate files on disk; augmentation operators use a registry so images and annotation points transform in lockstep, keeping annotations accurate after augmentation. For transfer learning the platform both loads public pre-trained weights and provides its own lightweight initial weights for maskrcnn18 (two scripts under tools/ build or convert them; artifacts are plaintext .pt).

## 4.4  Compatibility and Robustness

Field-hardened defensive design throughout: TensorRT engines are bound to the build GPU's compute capability, with explicit re-export guidance instead of corruption errors; engine export degrades gracefully without a GPU; Chinese paths, dark theme, high DPI and multi-monitor are all handled; Windows 11 power throttling is explicitly opted out in the service process so backgrounding cannot slow inference severalfold.

# Chapter 5  Quality Assurance and Engineering Discipline

## 5.1  Layered automated test system

Testing is layered: 36 Python test modules run in isolated subprocesses by a per-module runner, covering engines, the bridge protocol, per-platform behavior locks and security regressions; the web UI adds 103 Playwright end-to-end cases over the annotation canvas, training flow, flow canvas and shell routing; static gates include policy lint, a zero-leftover source scan, weight-hash audits, document and locale reconciliation. All gates run in continuous integration and every one must pass before release.

**Table 8  Layered test system and current results**


| Gate | Content | Current result |
|---|---|---|
| Module tests | 36 test modules in tests/ (engine / bridge / behavior / security) | All green (isolated subprocesses) |
| End-to-end | Playwright web UI regression | 103/103 green |
| Static gates | Policy lint / leftover scan / hash audit / doc & locale reconciliation | All green |
| CI | Dual-OS matrix + frontend pipeline (build + E2E) | All green |
| Shell selftest | Per-platform executables --selftest | All ten platforms pass |

Regression scale grew from about two hundred cases in the early stages and 999 in V0.6 to the module-based layout at V0.8.0; V0.8.11 settled the current shape of 36 Python test modules plus 103 end-to-end UI cases plus ten-platform shell selftests. Every new feature adds regression cases, and fixes add a case before touching code.

## 5.2  Defect Knowledge Base: The Pit List

A continuously numbered defect-and-lessons knowledge base has accumulated hundreds of entries. Each records symptom, root cause and remedy, covering desktop shells and browser engines, build and install chains, non-ASCII paths, inference-engine compute binding and dependency gating, so repeated problems are looked up rather than rediscovered and newcomers quickly learn the constraints. On top of it the project keeps ten engineering red lines — back up before big changes, all gates green before delivery, documents reconciled against code facts — as hard rules for every change.

## 5.3  User Acceptance Loop and Documentation-Driven Development

The project keeps the discipline that every feature round passes user acceptance on real machines before entering packaging. Each round ships with a checkable user test list; after the user returns annotations with screenshots, the development side locates root causes item by item, fixes them and adds regression cases, then delivers for retest — a complete closed loop.

Take V0.8.0: one full acceptance loop covered the migration-hint wording that .xvap packaging shows for legacy encrypted containers, the match between workbench screenshots and operator parameters, number reconciliation between the FAQ and this introduction, and the assertion of the weights red line inside packaging verification; only after the user returned real-machine screenshots item by item and the round's fixes passed regression was the release frozen. The same discipline now governs community feedback: reproduce the issue, add a test case, fix, regress, ship the patch — each step leaving a traceable record.

Acceptance records are deliverables in their own right: each version archives its acceptance checklist, user annotations and fix-mapping table (docs/0.8.0/ acceptance records), which together with package verification (member counts and per-file hashes) forms a traceable release chain — every artifact traces back to concrete test evidence and user confirmation.

# Chapter 6  Development History and Version Evolution

## 6.1  Version Timeline Overview

Since inception the project has gone through eleven feature stages, evolving from a four-platform skeleton into the complete platform and passing three form upgrades: going fully open source, migrating annotation to the web, and replacing the desktop shell wholesale. The table below summarizes each stage.

**Table 9  Version stages and major deliverables**


| Stage | Theme | Major deliverables |
|---|---|---|
| V0.1 | Skeleton | Four-platform skeleton, industrial modules, pruning, output policy |
| V0.2 | Delivery | Compiled packaging, single instance, launch chain |
| V0.3 | Metrics | Lenient + standard mAP, health checks, run comparison |
| V0.4 | Flow engine | Typed-port graph, operator workbench, web canvas, templates |
| V0.5 | Interfaces & UI | Inference service, C# SDK, theming, island |
| V0.6 | Optimization | Operator growth, AI annotation, defect synthesis, smoothness |
| V0.7 | Algorithms & i18n | 5 families / 14 models, three anomaly backends, bilingual UI |
| V0.8.0 | Open source | All capabilities released, plain-text artifacts, operator plugins |
| V0.8.9 | Consolidation | Feature growth with cleanup and codified release discipline |
| V0.8.10 | Annotation on the web | The self-built web annotation workbench becomes the only user entry |
| V0.8.11 | Shell replacement | Tauri shell for all ten platforms, legacy UI removed, single venv, loopback WebSocket bridge, prebuilt executables in the release package |

## 6.2  Milestones by Stage

### 6.2.1  V0.1: Skeleton and Direction

The earliest stage delivered the skeleton and core engine capabilities of the four platforms — annotation, training, testing and model tools: industrial-optimization modules, training-acceleration parameters fully surfaced in the UI, unified non-square input handling and DepGraph-based pruning; it also fixed the direction of encrypted-by-default model output and the installer-plus-multiprocess delivery shape. The stage established the discipline still in force today: every round of changes must pass user testing before packaging.

### 6.2.2  V0.2: Closing the Delivery Loop

This stage solved the whole chain from development code to a shippable installer: Cython compiled 70+ modules to binaries for code protection; a home-grown slot-parameter pruning mechanism fixed signal-slot crashes in the compiled desktop framework; and the first installer was produced with Inno Setup and digital signing, verified through silent installation and real click-through runs. Delivery details — install directory, uninstall policy, crash logs — were all settled in this stage.

### 6.2.3  V0.3: Evaluation Standards and Quality System

This stage focused on the trustworthiness of training results and engineering quality: a unified evaluation-metric standard (lenient mAP alongside standard mAP), training health checks, pre-flight checks and multi-run comparison, plus TensorRT acceleration containers; the pit list reached 57 entries, and the pit-numbering scheme took shape here and continues to this day.

### 6.2.4  V0.4: The Flow Engine Takes Shape

This stage delivered the typed-port node-graph engine with 37 operators on top, the operator workbench, the QtWebEngine canvas and five official templates, together with the unified JSON result contract. Four more rounds of user-reported fixes followed — folder selection, visualization collection, batch-run settings, the traditional-flow mode of the testing platform — and the flow subsystem moved from prototype to daily-use feature.

### 6.2.5  V0.5: External Interfaces and UI Reshape

Two lines ran in parallel in this stage. External interfaces: a new FastAPI inference service plus the C# SDK and host demo program, fixing the deployment family's three-independent-process structure. UI reshape: token-based theming and dark mode, a frameless window base, the desktop dynamic island, card-style navigation, quick/expert dual-track parameters and global search; after multiple rounds of user acceptance the release was frozen as v0.5.6.

### 6.2.6  V0.6: Holistic Optimization

V0.6 executed an optimization blueprint of twelve phases and eighty-plus tasks to completion: defect fixes and global smoothness work; operators expanded from 37 to 64 with a rebuilt port system; a major AI overhaul of the annotation platform (smart polygons, brush shaping, batch pre-annotation); the defect-sample-synthesis tool taking shape; deployment-path performance tuning. By the end of this stage the platform's scale and complexity reached new highs, laying the engineering groundwork for open-sourcing.

### 6.2.7  V0.7: Algorithm Depth and Bilingual UI

V0.7 advanced on two fronts. Algorithmically the model matrix grew to 14 models across five task types: anomaly detection gained three training-free backends (PatchCore / CIF / SubspaceAD — unsupervised baseline, few-shot hypergraph, few-shot PCA subspace) and OCR gained CRNN + CTC; the testing platform completed score-semantics declaration (confidence / class probability / anomaly score z) and the “Standard / Project review” page pair, decoupling evaluation from threshold tuning. On the engineering side the UI became fully bilingual: Chinese source strings plus an English string table, language switching without restart, with resident UI text, dialogs, chart labels and the flow-canvas node library translated in sync; the training platform gained the data grid (thumbnail wall, filtering by label and negative (OK) samples) and the split donut chart.

### 6.2.8  V0.8.0: Full Open-Sourcing

V0.8.0 completed the turn from closed development to full open source: four capability blocks — the deployment inference service and C# SDK, model tools (pruning / TensorRT), ONNX and engine export, and traditional vision operators — were released with the source, ending the commercial/community split; the weight encryption system was removed, all artifacts became plaintext, and loading old containers shows a migration hint; external operators moved to the ExternalEngine plugin protocol with a built-in OpenCV demonstration backend; built-in operators rose to 57 (66 nodes) and official templates to 9. On the engineering side the tests were reorganized into 98 modules, with new documentation-reconciliation and string-coverage gates; the release artifacts are a 461-file source package and an independent sample-data package, with acceptance records and package verification.

### 6.2.9  V0.8.9: Feature Growth and Cleanup

This stage completed feature growth and account cleanup: training and deployment pipelines were rounded out and the release discipline was fully codified, closing out before the two form upgrades.

### 6.2.10  V0.8.10: Annotation Moves to the Web

Annotation moved wholly to the web: the self-built Canvas 2D workbench (dataset tree, brush, smart polygons, batch pre-annotation, AI review, settings with keymap) became the only user entry, replacing the third-party annotator host; the data contract stays labelme-JSON compatible.

### 6.2.11  V0.8.11: Desktop Shell Replacement

The Tauri + WebView2 shell now hosts all ten platforms (frameless page-drawn title bars, tray, island, per-platform single instance); the legacy desktop UI code was physically removed, the bridge unified on a loopback WebSocket (111 commands), dependencies merged into a single venv, and the release package now carries every prebuilt shell executable; the fresh-install chain was verified by unpacking the release package.

## 6.3  Current Status and Work in Progress

At the time of writing the shell-replacement stage is complete: all ten executables build and self-test, every gate — module tests, end-to-end cases, static gates, continuous integration — stays green, and the fresh-install chain was verified by unpacking the actual release package. Maintenance is community-driven under the same acceptance discipline.

Going forward the project is maintained in the open: issues, discussions, and pull requests on GitHub drive the roadmap, and every release keeps the same gate discipline — 38 test modules green, four-platform self-tests passing, documentation reconciliation and UI-string coverage at 100%. Per-version acceptance records and package verification outputs are archived under docs/<version>/, so any release can be traced back to concrete test evidence and user confirmation. Users upgrading from the commercial-era installers should follow the migration notes in Section 3.8 and the FAQ. The transition is deliberately gentle: flows, datasets, and labelme annotations carry over unchanged, and any legacy file that fails to load explains exactly why — combined with the bilingual quick-start guide, a new machine can go from clone to a running inference service within one evening. The README documents the exact command sequence of every gate (tools/run_tests.py, per-platform --selftest, tools/doc_reconcile.py), so the full pipeline can be reproduced on a fresh machine without insider knowledge.

# Chapter 7  Project Outcomes and Outlook

## 7.1  Deliverables

Deliverables to date: the fully open-source source tree; the release package on the Releases page (source + prebuilt desktop programs + this report) and the defect-synthesis sample data pack; a C# SDK with a WinForms demo; a layered test project covering all platforms; bilingual README, quickstart, user manual, FAQ and project report; and licensing documents. The repository stays pure source plus Markdown documentation — executables and typeset documents ship only in the release package.

## 7.2  Quantified Outcomes

**Table 10  Quantified outcomes summary**


| Metric | Value |
|---|---|
| Built-in models | 14 (classification / detection / segmentation / anomaly / OCR) |
| Flow operators | 59 built-in, 68 canvas nodes |
| Official templates | 9 |
| Bridge commands | 111 (loopback WebSocket with token and origin checks) |
| Service endpoints | 8 HTTP groups + binary WebSocket streaming + Prometheus metrics |
| Automated testing | 36 test modules + 103 E2E cases + ten-platform selftest |
| UI locale entries | 1931 (bilingual reconciliation gate) |
| Release package | 753 source members + 10 prebuilt executables + 2 typeset project reports (≈ 96.3 MB) |
| License | AGPL-3.0 |

## 7.3  Future Work Directions

Three short-term priorities: fix issues from community feedback and roll out patch releases; add public-dataset benchmarks and Linux/containerized run instructions; and enrich sample flows and the template library to lower the entry barrier. Mid-term directions: evaluate high-performance interface protocols for higher-throughput scenarios; add MLOps capabilities such as dataset versioning and experiment tracking; and keep expanding the traditional- and external-operator ecosystem, settling the platform into a collaborative engineering foundation for industrial vision.

# Chapter 8  Open-Source Acquisition, Quick Start, and Licensing Compliance

## 8.1  Getting the Code and Preparing the Environment

The project is hosted on GitHub (github.com/Arbhh/XCcv_Multi-functional-Platform); the Releases page offers the release package and the defect-synthesis sample data pack. Unpack the release package and double-click install.bat: the installer detects the GPU and picks the wheel source, creates a single virtual environment, installs dependencies and runs final verification; the desktop executables ship with the package so no build toolchain is needed. Requirements: Windows 10/11 x64 and Python 3.11; an NVIDIA GPU is optional but accelerates training and inference, CPU works everywhere.

For source checkouts (executables are not tracked in git), install.bat detects the missing shells and builds them in one click — the web bundle first, then the desktop shells (Node.js and the Rust toolchain required). Once ready, the interpreter is pointed to the single venv by python_path.txt at the repository root and launch scripts pick it automatically; when nothing works, tools/env_check.py prints the diagnosis. The main window starts via run_main.bat; sub-platforms have their own run_*.bat entries under scripts\.

## 8.2  Five-Step Quick Start

- Step 1, annotate the data. Open an image directory and draw rectangles or polygons; smart polygons cut most of the tracing work, and OK folders act as negatives for training.
- Step 2, train a model. Create a project and choose the task and model, tidy the data per the health-check and pre-flight hints, then train with quick presets or expert parameters while watching the curves and per-class metrics.
- Step 3, test and review. Load the latest model and infer; for threshold tuning switch to the “Project review” page, where dimension thresholds regroup results instantly with zero repeated inference.
- Step 4, chain it into a flow. Create a flow on the flow-chart page, wire AI and traditional operators together, run to confirm, then package as .xvap for reuse.
- Step 5, deploy. Start the inference service and configure the listen address and API key, confirm parity with the “consistency self-check”, then integrate the production line via the C# SDK or an HTTP client.
## 8.3  Obtaining Weights and Sample Data

The repository carries no model weights or sample data: segmentation, detection and baseline pretrained weights are fetched by users under their own licenses, with a bundled one-shot downloader for the baseline set; the lightweight segmentation init can be built or converted with bundled scripts. Defect-synthesis samples unpack from the data pack; the feature still works without them.

## 8.4  Licensing and Compliance

The source is AGPL-3.0; the detection/segmentation training framework is AGPL-3.0 as well; two anomaly backends derive from MIT and Apache-2.0 projects with modifications flagged in file headers and THIRD_PARTY_NOTICES.md; the full component list and license texts live in THIRD_PARTY_NOTICES.md and licenses/, with paper citations in CITATIONS.md.

AGPL-3.0 permits commercial use, but serving it over a network triggers the corresponding open-source obligations; teams needing closed-source integration should evaluate the relevant components' commercial licenses. Contributions are taken under DCO 1.1 with third-party provenance declared in pull requests (provenance matrix in CONTRIBUTING.md); security issues follow the private disclosure channel in SECURITY.md.

One red line to remember: model weights and sample data are never distributed with the repository or source packages — licenses differ and sizes are huge, so distribution risks contamination and violations; the whitelist .gitignore, packing scripts and release verification form a triple guard, keeping such members at zero in the release package.

# Appendix A  Project Directory Structure

The table below lists the responsibility of each directory at the project root, as an aid to understanding how the project is organized.

**Table 11  Project directory structure**


| Directory | Responsibility |
|---|---|
| xccv/annotation/ | Annotation platform (web workbench, AI annotation, batch, store) |
| xccv/training/ | Training platform (projects, dual tracks, curves, checks, comparison) |
| xccv/testing/ | Testing platform (standard, project review, A/B, exports) |
| xccv/workbench.py | Classical operator workbench |
| xccv/modeltools/ | Flow canvas host, pruning and acceleration, flow packaging |
| xccv/service/、xccv/bridge/ | Inference service and bridge layer (commands, headless host, preference watch) |
| xccv/defectgen/ | Defect synthesis (embedded web, separate service; samples ship separately) |
| xccv/engine/ | Pure-logic engines: model registry, data pipeline, metrics, flow IR and operators, export and runtime |
| xccv/webapp/ | Web UI (React) and the desktop shell (Tauri workspace, ten app packages) |
| tests/、tools/ | Layered tests and tools (module runner, installer, env check, doc reconciliation) |
| docs/、licenses/ | Guides, user manual, FAQ, project report and license texts |

# Appendix B  Project Documentation Index

The project practices documentation-driven development; its main documents are listed in the table below, all bilingual under docs/. The typeset docx edition of this report ships only in the release package; the repository carries the equivalent Markdown edition.

**Table 12  Project documentation system**


| Document | Purpose |
|---|---|
| README.md / README_EN.md | Overview, install, quick start, licensing and red lines |
| docs/quickstart.md / quickstart_EN.md | Step-by-step: annotation → training → testing → flow → deployment → tools |
| docs/使用手册.md / 使用手册_EN.md | Per-platform manual + cross-machine deployment and monitoring |
| docs/项目简介.md / 项目简介_EN.md | This report's repository edition (the release package carries the docx) |
| docs/FAQ.md / FAQ_EN.md | FAQ (environment, weights, annotation, training, deployment, migration) |
| docs/result_schema.md、job_protocol_v1.md | Unified JSON contract and the async job protocol |
| docs/ONNX模型后端与插件规范.md | ONNX backend and external-operator plugin specification |
| docs/显卡掉频排查指引.md | GPU throttling symptoms and troubleshooting |
| CHANGELOG.md / CHANGELOG_EN.md | Release notes |
| THIRD_PARTY_NOTICES.md、CITATIONS.md、CONTRIBUTING.md、SECURITY.md | Third-party components, citations, contribution process and disclosure |

