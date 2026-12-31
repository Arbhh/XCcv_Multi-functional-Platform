# Changelog

Notable changes to the XCcv Multi-functional Platform. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

Chinese changelog: [CHANGELOG.md](CHANGELOG.md)

## [0.9.0] - 2026-12-29

> Theme: native Linux support + packaging modernization (single pip/wheel distribution) + a full-repo hardening pass from an external review.

### Added

- **Native Linux support (Ubuntu 22.04 / 24.04 x86_64)**: new `install.sh` / `run_main.sh` / `scripts/run_*.sh` (LF) and an `xccv.desktop` template, with apt dependency hints, pre-flight checks and one-shot package installation; the Tauri ten-platform shell builds on Linux (WebKitGTK/AppIndicator dependency list, PNG icons; a CI `linux-shell` job runs all ten platform self-tests under xvfb); POSIX process lifecycle — service subprocesses get their own process group and a `PR_SET_PDEATHSIG` parent-death guard (published from a lifetime thread so the guard never kills the service prematurely), with a `python3` fallback on non-Windows; Linux taskbar icons land via the hicolor icon cache and `.desktop` entries; tray adapted for AppIndicator (left-click opens the menu, serialized create/remove); the floating island sets its input region from capsule/panel rectangles (transparent areas pass clicks through) and degrades to an opaque capsule without a compositor; frontend paths go through a new `joinPath()` plus a "no backslash path joining" static gate; engine Linux adaptations — TensorRT now locates `libnvinfer.so` (`TENSORRT_DIR` → weights dir → venv → `tensorrt_libs`, with `LD_LIBRARY_PATH` and ctypes preloading), the ONNX Runtime Linux GPU story is documented, and a DataLoader fork safety case guards the suite; the inference service gains systemd deployment (`install_service.sh` generates a hardened unit: `Restart=on-failure`, `NoNewPrivileges`, `ProtectSystem=full`, logs under `platform_data/logs/`; the Windows NSSM script stays); the C# test platform is hidden on Linux with an explanation; a Linux release packaging/verify tool produces the source + prebuilt-shell `tar.gz`.
- **Installer provisions the build toolchain**: missing Node is auto-downloaded at the pinned matrix version (official source → npmmirror fallback, SHA-256 verified, into `platform_data/tools/node/`; `--no-download-node` / `--node-mirror`); missing Rust offers a rustup install (`--install-rust` / `--no-install-rust`); Linux pre-flights `cc` / `pkg-config` / Tauri system libraries with exact apt commands, and cargo failures are classified (missing linker / missing system libraries / missing MSVC) with the log tail printed.
- **pip / wheel distribution (single distribution package)**: `pyproject.toml` is the only build entry point (hatchling, dynamic version); one command produces the sdist + wheel; base dependencies ship with the package (8 pinned core packages), deep-learning and service stacks are extras (`torch` / `web` / `dev`); both `xccv` and `xccv-engine` command-line entries ship in the wheel; installed-state paths resolve across three forms (dev source tree / desktop app root / pip-installed data root), and runtime data (logs, projects, weights, service config) lands in the data root — `XCCV_HOME` → `%APPDATA%\XCcv` on Windows, `~/.local/share/xccv` on Linux — never inside venv/site-packages; the weights directory is injected into the engine via the app bridge and lives at `<data root>/weights/`; `xccv doctor` self-checks the environment; a wheel contents gate asserts full engine sources bundled, zero weight binaries, required package data, dependency-pin parity and both entry points; four new CI jobs: wheels (build + contents gate + sha256 upload), install-smoke (clean installs on Windows/Linux with CLI and service health probes), installed-contract (seven contract checks on the installed artifact), offline-wheelhouse (offline install smoke for base + web scope).
- **Engine and platform CLIs**: `xccv-engine predict / eval / export` and `xccv version / doctor / service / bridge / shell` work from the installed package; a new Engine API and CLI document (English) covers install forms, the public API, both CLIs and the CI matrix; the FAQ gains an offline wheelhouse recipe.
- **Single-source version automation**: new `tools/sync_version.py` (`--check` / `--set`) — `xccv/__init__.py::__version__` is the single source of truth, synced in one step to the frontend mock and the ten Tauri configs / Cargo workspace; the doc reconciliation gate now verifies all version carriers and the wheel project.
- **Container image (optional appendix)**: new `docker/Dockerfile` (single-wheel install + data-root volume + `/v1/health` health check, optional torch). Native install + systemd remains the primary Linux deployment; containers are opt-in.

### Changed

- **Version**: 0.8.11 → **0.9.0**.
- **Unified entry points**: the platform entry map has a single source (`xccv/entrypoints.py`, stdlib-only); the root `run.py` is a thin wrapper sharing it; a new `xccv` platform CLI (version / doctor / service / bridge / shell).
- **Dataset stats moved into the engine**: the single implementation lives at `xccv.engine.dataset.stats`, shared by training assembly, the pruning subprocess and the bridge (zero app-layer reverse dependencies, enforced by an AST audit gate).
- **Weight download script is scriptable**: a non-zero exit when any family failed (CI can detect missing weights); an unexpected error in one family no longer aborts the others.
- **Weight hash audit enumerates families from the registry**: newly added weight families are audited automatically instead of a hard-coded list.
- **Static checks widened**: mypy now covers `xccv/training` and `xccv/jobs`; the UI policy scan covers `.ts` / `.tsx` and drops dead Qt-era rules; the doc reconciliation gate asserts match counts for declared numbers (deleting a declaration is now a red flag); the i18n audit fails closed when its wordlist cannot be read.

### Fixed

- **Linux field feedback**:
  - **Training showed no intra-epoch progress and stopping hung then killed the process**: on Linux, fork-based DataLoader subprocesses close stdin at `multiprocessing` startup, deadlocking against the parent's stdin watcher thread and its buffered-reader lock (not reproducible with Windows spawn); the watcher now reads the raw fd via `select`, and training subprocesses get file logging plus an exception hook; R-CNN/classification/OCR check the stop flag per batch and skip full-epoch validation, per-image stats and the confusion matrix when stopping; the YOLO mid-run stop path is fixed (trainer resolution compatibility, batch-level timed stop, polling until the trainer is ready);
  - **Bridge connection failures were undiagnosable**: handshake failure messages carry the close code and reason and the server logs the origin; the shell adds loopback addresses to `no_proxy` so proxies cannot hijack the local WebSocket, and logs unexpected bridge exits;
  - **Tray and taskbar**: AppIndicator tray export is debounced against duplicate ids; taskbar icons land via desktop-entry matching;
  - **Defect synthesis on WebKitGTK**: the worker renders and returns an ImageBitmap which the main thread blits onto a plain canvas, removing flicker on zoom/drag; mask/color layers sync via dirty rectangles; hover no longer repaints the whole frame; the session token now accompanies decode requests;
  - **Floating island**: hover hit-testing corrected with click-through support; expand/collapse changes height only.
- **Full-repo review hardening (security and correctness)**:
  - **Gates and leaks**: the job runner guards against non-dict JSON lines, releases gate slots independently, and drains trailing output before exit; flow temp directories are managed inside the gate;
  - **Model loading trust boundary**: torch weight loading gained a container-format gate (non-container objects rejected with guidance); `.xvap`-embedded models load under the same policy as external models with an on-canvas notice; the service rejects uploaded flows that carry output-directory parameters (blocking arbitrary path writes);
  - **Custom-operator safety enforced**: attribute-chain whitelist with an explicit modifiable zone and default deny, `np.load` forced pickle-free, a per-operator execution deadline, per-file isolation of a broken operator, and session-cache invalidation on hot reload;
  - **Training and evaluation correctness**: anomaly calibration holds out per image (held-out images never enter the training store); classification/R-CNN stop before first evaluation no longer records an unevaluated weight as best; ONNX plugin conf/IoU use sentinel passing so manifest values take effect; manifests missing a model key are rejected at validation and registry scans isolate per plugin; TensorRT detection IoU lands in the RoI head matching `.pt`; dataset-health size-outlier zip misalignment fixed; tiled inference pastes instance masks back full-frame per NMS-kept tiles, and mask binarization is dtype-aware (bool/float/integer);
  - **Atomic persistence**: 12+ bare-write sites (state, preferences, ledgers, re-review, annotation stores) now write atomically (temp file + atomic replace), with backups for label-list rewrites;
  - **Concurrency and races**: the training mutex is an OS-level guard lock (read-check-delete window serialized) with PID-reuse detection; tiling queue merge direction fixed; SAM embeddings carry a process-generation guard (stale generations rejected after restart); the service no longer races model unload against response building;
  - **Trustworthy gates**: the i18n audit fails closed; the doc reconciliation count assertion caught and fixed an English README wording drift on day one;
  - **Frontend consistency**: new edits inside the save window no longer clear the dirty flag; workbench confirmation freezes preview-time parameters; out-of-order response guards for the annotation directory list, review project details and flow lists; batch pre-annotation aborts if the pre-save fails; the training project window double-decode fix;
  - **Service surface**: 404 path labels normalized plus a metric series cap; the mock transport is dev-guarded; probe logs strip tokens; the bridge capability list gained the missing self-test / island input-region entries; WebSocket decoding and defect-synthesis heavy work move to a thread pool; defect synthesis gains a request-body size middleware; the deploy service subprocess gets its own POSIX process group; the bridge downstream queue applies backpressure (events dropped first, dropped responses compensated with an error reply); reverse-proxy topology tightened (any non-loopback real client behind a trusted proxy closes the any-path allowance); cross-machine error sanitization extended (drive-letter/UNC across spaces, POSIX top-level directories).
- **Full-repo review hardening (robustness and consistency)**:
  - **Job pipeline**: watchdog sampling double-checks process identity (no killing an unrelated recycled PID); the stdout queue is bounded (slow consumers no longer pile up unbounded); the annotation content cache evicts with a cap; SAM encode-time parameters are snapshotted with the generation (encode/decode mismatch protection); pre-annotation sidecars write atomically; training-run history entries are type-filtered; corrupt project files fail with an archived copy and delete failures are no longer silent; invalid export size arguments warn instead of being ignored; a leaked temp weight file in inference is fixed; non-pipe control input degrades gracefully;
  - **Model tools / flow chart**: large directory listings truncate before sorting; new flow files avoid same-second overwrite; overwriting an old package creates a backup; flow template listings cache; duplicated graph-key computation removed; canvas flow saves are atomic;
  - **Engine**: the empty-flow-returns-None contract is honored; `.engine` / `.ovir` suffix checks are case-consistent; corrupt `.ovir` yields a Chinese re-export guide; corrupt acceleration-container metadata strips the header bytes before falling back (no engine bytes with a container header); ONNX output-shape detection no longer misreads when anchor count equals classes+4; OCR training cache clearing is timed correctly and counts truncated targets; training-free paradigms no longer double-fire the finish event and declare the image z-score range honestly; tiled NMS output sorts by confidence; DINO fingerprints hash in chunks (no full-file reads);
  - **Data / flow chart**: tiling export fixes the missing-image fallback (and the `None` crash), decodes each source once, and no longer writes orphan annotations when encoding fails; video frame extraction releases the capture in `finally` and hashes grayscale frames; labelme `imagePath` is boundary-checked against the dataset directory and a single bad annotation no longer aborts scans; the dataset fingerprint walk no longer follows directory junctions or symlinked directories (no more hangs on pnpm link networks); augmentation randomness follows the seed (Gaussian noise included) with a readable error for unknown ops; flow link format is validated up front; metric score/box length mismatches raise; batch statistics tolerate malformed detections; remap/filter operators align the three parallel lists; hysteresis state is isolated per node instance; list operators refuse self-reference; `.xvap` gives readable errors on short files, rejects duplicate members, pre-checks size before reading, and backs up before unpack overwrites; custom operator definitions write atomically; flow result output constrains the directory and writes atomically; result CSV headers are transactional; the node registry uses a read-write lock; label deletion handles cross-drive backup roots;
  - **Frontend / shell**: `withGlobalTauri` is off (smaller IPC surface); debug logging removed from production interaction paths; an async-listener leak under dev double-mount fixed; dead exports removed; file-tree aria labels localized; the testing canvas stops default wheel scrolling; batch result folder names localize; training charts serialize on demand; annotation shape reorder remaps hidden/selected state; a failed open can be retried; training start times store epoch ms (no more `—` under non-en/zh locales); the shell log reuses a file handle and sanitizes page-controlled text; E2E-only entries moved out of the production source tree;
  - **Service / bridge**: the service WebSocket validates Origin, first-frame shape and a connection cap; model loading has a concurrency gate (parallel requests no longer bypass capacity); data tools require an explicit confirm flag (omitting it no longer deletes/moves data); image/annotation open paths gained pixel and size guards; defect synthesis enumerates directories without glob (tighter whitelist boundary), encodes response filenames per RFC 5987, and returns 400 on raw-pixel length mismatch; flow-session path comparison follows platform case semantics;
  - **Error guidance**: CUDA-related errors match specific symptoms first, so not every CUDA message suggests "reduce batch_size".
- **Closeout cleanup**: shipped comments normalized to the "requirement / implementation / usage" style with internal development numbering removed; the retired dataset-stats compatibility shim deleted (single implementation in the engine package); stale retired-directory whitelist entries and tool references cleaned; inherited internal round labels and dev-tree path references in comments and historical entries removed.
- **`xccv-engine` CLI version output**: `xccv-engine version` / `--version` showed `0.0.0` (it still looked up the legacy `xccv-engine` distribution name, while the single distribution is named `xccv` and the engine version is single-sourced from the main package); it now reads the in-package single-source version, matching `xccv`, with a version-parity assertion lock added.
- **Supplementary hardening (service / bridge / engine / shell)**:
  - **Service**: uploaded flows reject arbitrary path-type parameters (detected via each node's `path`-typed params plus a `path`/`*_dir`/`*_path` name fallback for unregistered nodes; model references are confined to the unpack directory of this request); flow / model load-lock waits time out with 429 (Retry-After); the service WebSocket handshake time-boxes the first frame (unauthenticated connections can no longer hold all slots); the systemd unit quotes template variables and logs to journald, and the installer validates user/port arguments and creates runtime dirs as the service user (no more restart loops from root-owned dirs);
  - **Bridge & defect synthesis**: bridge downstream backpressure keeps terminal events and the EOF sentinel first (payload dropped with a warning when only sentinels remain); bridge / defectgen state files are written atomically with O_EXCL + 0600 (no transient readable window); defect synthesis locks SAM cache + inference as a whole (no concurrent double-load) and heavy endpoints run synchronously with concurrency handled by the thread pool;
  - **Engine & flows**: `.xvap` package names are sanitized against unpack path traversal (illegal names like `..xvap` rejected with an error); embedded-model import notices now surface in the service and the flow page; the custom-op guard closes bypasses (`import *`, underscore members, module-typed member imports, guard-internal slots — no bare module recovery); timed-out custom ops drop input references and the runaway flag lives in the session-shared key table (composite-op sub-contexts included); `xccv-engine` CLI argument validation tightened (imgsz parsing, conf/iou 0..1 ranges, `--half` boolean parsing); video frame export always releases the capture handle; atomic writes are multi-thread safe (temp names carry thread/random segments; short retry for Windows sharing conflicts); directory traversal has one unified entry that never follows junctions or symlinked directories; CSV lock dirs are user-isolated (0700 + O_NOFOLLOW + ownership checks + 30s timeouts on both platforms); TensorRT runtime libraries preload in dependency order;
  - **Shell & frontend**: host platform detection uses the bridge bootstrap value (browser UA no longer consulted — fixes wrong hiding under automated browsers); the flow shell re-enables `withGlobalTauri` while stripping URL fragments from page-load logs (session tokens never reach logs); service processes are reaped by process group on exit (engine workers no longer survive); service state files prefer `XDG_RUNTIME_DIR` with a random segment; shell logs reopen automatically after a failed first write; selftest no longer writes desktop entries; the status island syncs its input region after window resize; tray menu rebuilds are queued serially; flow unpack surfaces import notices; model-tool previews drop stale responses; the composite-JSON error message is localized;
  - **CI & packaging**: the workflow gains a least-privilege permission block and concurrency cancellation; the Rust toolchain is pinned (`rust-toolchain.toml` = 1.100.1); linux-shell dependencies are fully pinned with `python-multipart` added; the wheelhouse step deduplicated; sdist / wheel builds zero-tolerance-exclude dotfiles / logs / secret-like files (git-tracked list first) and emit SHA256SUMS.txt; the Linux release archive writes gzip mtime=0 (byte-reproducible); the SECURITY support line derives from the version single source; the `xccv[torch]` extra no longer pins torch/torchvision (install from the GPU-appropriate official index per the README version matrix).

### Removed

- **Review-confirmed dead code**: deprecated loss variants and an uncalled mask-projection function (projection logic unified into one implementation), the legacy flow-region parser, dead frontend exports, dead Qt-era check policies, and the dataset-stats re-export shim.

### Verification

- All version carriers consistent at **0.9.0** (`xccv/__init__.py` / mock / ten Tauri configs and the Cargo workspace; `tools/sync_version.py --check` green);
- Full `run_tests` **36/36 PASS (failed 0)** (slowest `test_trn_industrial` 45.6s); web gates (typecheck / lint / build) green; E2E **103/103 passed** (1.6m); `cargo build --release` rebuilt all ten platform shells embedding the new frontend bundle;
- Static gates green: `policy_lint` / `doc_reconcile` (wheel project + all version carriers) / `qt_free_scan` / `i18n_audit` (blocking gate OK) / `run_lint` / `check_weight_hashes` / `compileall`; 118 relative doc links checked, 0 broken;
- Artifacts: the `build_wheels` chain is green — wheel `xccv-0.9.0-py3-none-any.whl` (287 members; engine bundled, base dependency pins, both entry points) + sdist `xccv-0.9.0.tar.gz` (293 members), wheel rebuilt from the sdist with all content assertions green; **installed-contract simulation PASS** (wheel installed into a site-packages layout; seven contracts pass — version single source, engine public API, installed-state data root, both CLI entry points, and more);
- Open-source tree synced + tree-side static gates green + release package `XCcv-Platform-src-0.9.0.zip` with **767 members** (755 source files + 10 prebuilt shell executables + 2 typeset project reports; `*.bat` members CRLF; zero developer-facing docs / weights / frontend build trees; 246 `.py` members individually cipher-probe clean; full-member SHA-256 reconciliation and version assertions passed).

## [0.8.11] - 2026-12-23

> Theme: desktop shell replacement (Tauri), complete retirement of Qt code, and a single virtual environment.

### Added

- **Tauri desktop shell hosting all ten platforms**: added the Tauri 2 + WebView2 desktop shell `xccv/webapp/src-tauri` (shared core crate `xccv-shell` plus ten platform app packages). Each platform ships its own executable with an independent product name, single-instance identifier and embedded icon: `XCcv.exe` (main), `XCcvAnnotation.exe`, `XCcvTraining.exe`, `XCcvTesting.exe`, `XCcvTools.exe`, `XCcvDefectGen.exe`, `XCcvDeploy.exe`, `XCcvModelLoad.exe`, `XCcvCSharp.exe`, `XCcvFlow.exe`; Task Manager names are distinguishable per platform, and the taskbar / Explorer use each platform's icon. Windows are frameless with page-drawn title bars (drag region + minimize / maximize / close; merged into the top bar on the main window, a top title bar on standalone windows, and injected by the shell into the flow canvas and defect synthesis pages). The shell starts and supervises the Python service (bridge host or defect synthesis service) and reclaims the whole process tree via a job object on exit; training project, run comparison and toolbox sub-windows live in the same process (an open one is activated), while the three deployment modules and the flow editor run as their own platform processes. Closing the inference service window minimizes it to the tray (show / toggle island / stop service / quit); the tray right-click menu stays open and a left click restores the window; tray quit and stop-service terminate the platform process and backend service completely. The island is an always-on-top capsule (hover to expand the quick panel, position remembered in shared preferences). Single instance per platform forwards second-launch arguments to the open window; every platform executable supports `--selftest` for build verification.
- **Loopback WebSocket bridge**: added the zero-Qt bridge host `xccv/bridge/ws_server.py` carrying requests, responses and pushed events over one connection per window, with token and page-origin checks, a health probe and cross-process theme/language sync; frontend transports converge to WebSocket and mock — the Vite dev proxy connects same-origin, and the desktop shell obtains the port token over IPC; bridge commands now **111** (added `flow.canvas`).
- **Zero-Qt entries for defect synthesis and the flow canvas**: the defect synthesis service gained `xccv/defectgen/server.py` (a preferred port keeps the browser-storage origin stable; the session token reaches the page through the URL fragment); the Python side of the legacy flow canvas page is now `xccv/modeltools/canvas_bridge.py` (new / open / save / pack validation / model pick / run / snapshot / preview over the loopback bridge; file pickers and message boxes handled on the page), with the page transport adapting to the shell environment.
- **Release package ships prebuilt desktop shells**: the release package carries the prebuilt executables of all ten platforms at their original paths under `xccv/webapp/src-tauri/target/release/` (the web bundle is embedded in the executables) — unpack and install, no Node/Rust toolchain required. The executables are not tracked in git; when cloning the source repository, `install.bat` / `setup_env.py` detect the missing shells and build them in one click (web bundle first, then `cargo build --release --workspace --features custom-protocol`).
- **Documentation rewrite and bilingual consolidation**: the project report was rewritten to V0.8.11 facts — bilingual Markdown lives in the repository (`docs/项目简介.md` / `docs/项目简介_EN.md`), while the typeset docx follows the same distribution rule as the desktop executables and ships only in the release package (not in git); the user documentation, operation flow manual and cross-machine deployment guide were merged and deduplicated into the bilingual `docs/使用手册.md` / `docs/使用手册_EN.md` (the six old documents removed); 19 platform screenshots were refreshed and the end-to-end pipeline and architecture diagrams were redrawn; README, FAQ and quickstart document indexes were synchronized.
- **Feature example**: the README (zh/en) gains a full KolektorSDD annotation → training → testing walkthrough on a public dataset (dataset access and license, reference training settings and results, capture-GIF demos), and `CITATIONS.md` adds the dataset's academic citation; example media is compressed before landing to keep the repository lean.

### Changed

- **Single virtual environment**: dependency lists merged into `requirements.txt` (removed `requirements-engine.txt`); `install.bat` / `setup_env.py` create only `venv`; `python_path.txt` is the sole interpreter pointer (`python_engine_path.txt` retired); `app_paths.engine_python()`, env check, test runner, doc reconcile, CI and both READMEs use the single-environment model; CI drops Qt system libraries and the headless Qt env var; the zero-Qt scan gate no longer excludes dependency/installer files.
- **Launch chain and installer**: launch scripts and `launcher.py` start the matching platform desktop shell by default (main, annotation, training, testing, tools, inference service, defect synthesis, flow editor, model loading, C# test); the headless `service` entry remains. `setup_env.py` turns the web-bundle and shell build into a conditional step (prebuilt shells present → no-op; missing shells → build; `--skip-web` is for headless scenarios only); `env_check.py` reports the frontend bundle as optional when prebuilt shells are present.
- **Version**: 0.8.10 → **0.8.11**.

### Fixed

- **Flow editor buttons unresponsive**: the production shell content-security policy does not allow inline event attributes, so clicks on the flow canvas page tabs, top-bar buttons and log / inspector / region-drawing buttons were all blocked; switched to script-bound `addEventListener` handlers with static scan and browser interaction regression tests.
- **Model Tools / Toolbox card layout**: the card grid no longer locks three fixed-width columns (now responsive column widths), showing more columns on wide windows without horizontal overflow on narrow windows; minimum sizes added to the Toolbox and all shell sub-windows.
- **English prompts across platforms and a readable flow canvas**: other platform hosts refresh their translation cache when the shared language preference changes, and bridge responses/events carry localized dynamic errors and prompts through one outlet; the flow canvas receives the text table before the node library and rebuilds nodes, palette and inspector on language changes, with missing English terms added; nodes are widened from measured text so long English titles and widgets no longer overlap; the inference-service island is wider with ellipsis/overflow protection for status text, URL and model summaries.
- **Tray right-click menu and service-window focus**: the tray click callback now filters by button (only a left click restores the window), so the context menu stays open instead of flashing and opening the inference service directly.
- **Fresh installs could not establish the WebSocket bridge**: the dependency list now includes `websockets` (uvicorn's WebSocket protocol implementation); previously the list only had plain uvicorn, so on a fresh machine the bridge host started but every handshake failed; closed the loop with an unpack-the-release-package fresh-install test.
- **Flow canvas load error inside the desktop shell**: LiteGraph's built-in node registration builds node classes with `Function()` at load time, which the shell's strict content-security policy blocks, producing page errors and a failing shell selftest; replaced with equivalent eval-free constructors (`buildNodeClassFromObject` / `wrapFunctionAsNode`) and added a static guard.
- **CI web job pnpm store cache alignment**: a root `.npmrc` (same contract as `xccv/webapp/.npmrc`, `store-dir=~/.xccv-pnpm-store`) makes the CI pnpm-store cache probe resolve to the actual install path, so cache saving no longer fails.

### Removed

- **Qt windows and shell physically removed**: deleted all Qt window/shell modules (main window, per-platform windows, the standalone Qt annotator, frozen Qt pages, `bridge/qt_host.py` / `web_shell.py` / `web_platform.py`, `xccv/vc_runtime.py`, Qt tools and snapshot locks, old icon generators and leftover backup files); launchers keep only desktop shell keys and the headless `service`.
- **`labelme/` tree removed**: the whole directory is deleted (with its GPL license text and third-party notice entries); annotation data stays labelme-compatible JSON.
- **Qt tests and guards cleaned up**: test modules 63→**36** (27 Qt-only modules dropped; zero-Qt logic kept in existing neutral modules); new `tools/qt_free_scan.py` zero-Qt source scan gate wired into CI and `test_arch_closure`; `run_tests`/`env_check` no longer carry Qt probes or preload shims.
- **Dual-environment files retired**: deleted `requirements-engine.txt` and `python_engine_path.txt`; `venv-shell` / `venv-engine` merged into a single `venv`.
- **Webapp compatibility shims and legacy transports removed**: deleted `cssCompat.ts`, `bridge/qt.ts`, `bridge/none.ts`; Vite drops the `chrome80` downgrade, classic-script and qrc injection plugins (standard ESM entry + standalone CSS); `BridgeKind` narrowed to `ws | mock`, removing the `unavailable` state and Qt/QWebChannel locale keys; the flow canvas and defect synthesis pages drop `window.qt`/QWebChannel/legacy-engine branches (keeping the backend decode fallback).
- **Old operation documents deleted**: the six usage / operation-flow / cross-machine deployment files are superseded by the merged user manual.

### Verification

- Version `xccv/__init__.py` / `pyproject.toml` / mock / the Tauri workspace (`Cargo.toml` and all ten platform app configs) consistently at **0.8.11**; frontend bundle `index-Cd-_15rs.js`;
- Test scale: **36** Python test modules (33 domain + 3 behavior locks); **103/103** end-to-end UI cases (18 specs); full `run_tests` **36/36 PASS (failed 0)**; `policy_lint` / `qt_free_scan` / `doc_reconcile` (59 operators / 68 nodes / 14 models) / `i18n_audit` / `run_lint` / `check_weight_hashes` / `compileall` all green;
- Desktop shells: all ten platform executables built and selftested; fresh install from the unpacked release package passed (post-install probe 12/12), and both the release fast path and the source-checkout one-click build path were exercised end to end;
- Release delivery: package members reconcile file-by-file (SHA-256) against the source tree, zero ciphertext, all bat members CRLF, zero weights or frontend build artifacts, and zero broken relative documentation links.

## [0.8.10] - 2026-12-19

> Theme: web migration of the annotation platform and one-time retirement of labelme (the standalone Web annotator becomes the only user entry).

### Added

- **Annotation platform web migration (standalone Web annotation workbench)**:
  - **Standalone platform window**: new `xccv/annotation/annotator_web_window.py` hosts the annotation platform in a standalone web window (`route=annotate`, 1520×940); the home annotation card, training info-page jump and launch scripts all use the `annotation` key; the dataset argument is forwarded via query parameter / single-instance event with hot switching; the legacy Qt entry is demoted to the hidden fallback key `annotation_qt` (not exposed in UI, removed in V0.8.11); `labelme/` stays in this release as the labelme JSON format-compat layer and test reference (physically removed in V0.8.11);
  - **Three-pane layout and console**: collapsible left dataset tree (real nested directories, natural sort, search, labeled/unlabeled filter, checkbox = labeled badge, `[OK]` badge, right-click "Expand all folders / Collapse all"); center Canvas 2D stage (floating capsule toolbar on top + bottom status bar: resolution / zoom / cursor position / real RGB sample / active tool / save state); right scrollable card console (Display / File actions / Labels / Statistics / Annotations / Class filter / Annotation settings; fold, close, add component, persisted layout preferences; extensible card registry);
  - **Canvas and interaction**: in-house Canvas 2D rendering (image/overlay offscreen caches, rAF coalescing, off-screen culling, circular vertices tinted with class color, centroid labels on top, pan/zoom reuse bitmap by offset and low-quality transform); two-click rectangle/circle/line (draft preview drawn by shape semantics, minimum size by line length / circle diameter / rectangle min edge); polygon point-by-point, double-click or first-point click closes, right-click undoes a point; vertex drag, Alt+click edge inserts a point, Alt+Shift/Backspace deletes a point, Ctrl multi-select move; wheel anchor zoom (1.1/0.9), left/middle-button pan; fit window / fit width / 1:1 and open-image zoom mode; grayscale / brightness / contrast applied as display-only filters;
  - **Editing and data**: undo/redo stack ≥100 steps; Ctrl+C/V/D copy, paste, duplicate; A/D previous/next image and Ctrl+Shift copy annotations to the next image; hide annotations (T/V); unsaved-change guard (auto-save on by default; when disabled, switching offers save-and-switch / discard / cancel); class add / inline rename / two-step delete (cascades to shapes and is undoable); inline label picker (search + candidates + create-new, supports Enter during IME composition); annotations auto-saved as labelme-compatible JSON (`imageData=null`, atomic write, `classes.txt`/`label.txt` sync); labeled state by content (saving an empty annotation deletes the sidecar JSON); image-level `flags` and unknown top-level fields round-trip; corrupt JSON is quarantined as `.corrupt` with a notice; archive into class subfolders and mark folder as OK; `Ctrl+S` save failures show an error and keep the unsaved state;
  - **Bridge command family**: commands 94→**109**: added `annot.list/open/save/classes/archive/ok_dir` (pure file layer `xccv/annotation/annot_store.py`, zero Qt and zero labelme imports), `sam.models/encode/decode` (SamSession forwarding + embedding token cache), `anno.batch_start/cancel` (background batch pre-annotation thread), `annot.prefs_get/prefs_set` (key bindings and AI preferences persisted to `platform_data/annot_prefs.json`), `sam.params`, `annot.smart_single`; events `annot.saved`/`annot.open_dir`/`sam.ready`/`sam.backend_changed`/`sam.progress`/`anno.progress|done|failed|cancelled`; `commands.json` regenerated with 109 entries;
  - **Localization and styles**: dedicated `annotate` i18n namespace (`locales/{zh,en}/annotate.json`, zh/en aligned); `annotate.css` uses design tokens only (zero hardcoded colors, font size ≥15px), light/dark themes and the three-pane layout baseline at 1520×940 / 1280×780.
- **AI smart annotation**:
  - **S smart polygon (SAM)**: `sam.encode` caches embeddings per image+model; left click adds a positive point, Alt+Left a negative point, right click undoes an anchor, double-click / Ctrl+Left / Enter finishes; hover live preview is throttled and cached, pending outlines render on the overlay; an inline label picker opens on commit when no default label is active; encode/decode failures show the AI banner and unlock retry; decoding always uses whole-image positive/negative point prompts (`sam.params` reduced to `mask_threshold/pick/device/half`);
  - **B brush shaping**: the rasterized stroke merges into an intersecting shape or starts a new polygon; right-drag erases (contour extraction threshold 160 drops anti-aliasing slivers); mask contour tracing and RDP simplification run in an inline Web Worker with main-thread fallback; `[`/`]` adjust brush width; one-step undo; the brush-size ring follows the pointer live; pending regions are shown as dashed cyan + translucent fill while the label picker is open; outlines are always simplified at `max(1.5, 0.004×perimeter)`, with a bounding-rectangle fallback for thin strokes;
  - **L single-image smart annotation**: picks weights first when unset and stores them in AI preferences, calls `annot.smart_single` to append shapes and merge classes, and reports the result;
  - **Directory batch pre-annotation**: entry in the file-actions card; a config dialog picks weights (remembered) and "skip annotated images"; batch inference runs over first-level images of the dataset root (subfolders excluded) and writes annotations; a top progress banner shows progress/current image live and can cancel; on completion the file tree badges refresh and the canvas reloads if the current image was written by the batch;
  - **SAM weight auto-download**: using a not-yet-downloaded SAM model no longer fails with "missing weights" — the unified runtime downloader fetches it automatically (multi-source/timeouts/checks matching the training chain), the AI banner shows the download stage and percentage progress during download, and encoding continues with the model list refreshed once done; failures surface a network/place-manually hint; training-platform pretrained weights auto-download as well;
  - **Settings center**: gear button at the top-left (also kept on the collapsed tree rail); the "Key bindings" tab exposes 32 actions with click-to-capture rebinding, conflict warnings, Esc cancel and reset-to-default (defaults match the original app; shortcuts read the binding table); the "AI annotation" tab configures SAM model / device / half precision / candidate pick / mask threshold / contour simplification / hover preview / smart weights, saving preferences and syncing `sam.params`; the AI review group configures review weights and confidence;
  - **AI review (suspected missed labels)**: runs detection/segmentation weights on the current image; detections not overlapping any existing annotation (IoU threshold) are listed as suspected misses; the result panel lets you tick items per row (class / score / position, all selected by default), accepted items are added as annotations in the model's original form and merged into the class table; amber dashed candidate boxes are overlaid on the canvas while the panel is open;
  - **Contour simplification API**: `sam.decode` supports `max_points`/`tolerance`/`largest_only` and returns all contours as `polygons`; `auto_annotate` adds `mask_to_polygons_ai`/`largest_component`/`simplify_polygon`/`payload_to_shapes`; fixed RGB→BGR PNG channel order for SAM engine-subprocess requests (`sam_session._png_b64`).
- **UI and experience**: global UI text-selection disabled (double-click/drag no longer selects interface text, including shift+drag in the annotation file tree; input/editable fields keep selection); A/D navigation or any current-image change expands ancestor directories and highlights the current row; removed redundant hints and parenthetical annotations (empty-canvas hint line, label/class-filter hints, shortcut parentheses in tooltips, settings/statistics parentheses).
- **Frozen Qt pages and release shape**: `xccv/annotation/annotator_window.py` (hidden Qt fallback page) is registered in `tools/frozen_pages.json`, bringing frozen Qt pages to **seven** (testing / training / deploy / modeltools / data_grid / compare / annotation; fix-only, no additions); `labelme/` remains as the GPLv3 format-compat layer and test reference (removed in V0.8.11).
- **Canvas engine decision gate**: Canvas 2D measurements (dist bundle, 1280×780): open-to-interactive 97ms, pan 60.2fps, zoom 60.1fps, synthetic 4K continuous drawing 60fps → keep in-house Canvas 2D, no OpenSeadragon.
- **Test scale**: 59 Python domain test modules (plus 4 `tests/modules` behavior-lock modules, 63 modules total; added `tests/test_annot_bridge.py`); new `e2e/annotate.spec.ts` with 29 cases, full suite **101/101**; `tests/test_webapp_style.py` covers `annotate.css` (zero hardcoded colors, font size ≥15px).

### Fixed

- **Annotation canvas polygon hit testing**: polygon selection/dragging uses the actual shape area; points inside the bounding box but outside the polygon (concave notches and empty corners) no longer select or drag the shape; vertex/edge radius hit testing and other shape types are unchanged.
- **Annotation SAM and brush**: removed the "small-target zoom crop re-decode" heuristic that produced square-window masks (large objects no longer turn into unexpected rectangles); the brush-size ring follows the pointer, incremental stroke blitting removes lag, and simplified outlines have beveled diagonal edges instead of pixel staircases; the pending brush region is visible while picking a label.
- **Qt missed-label review crash**: fixed the `'QPointF' object is not subscriptable` crash when processing review results by subscripting QPointF vertices.
- **Canvas rendering and interaction**: circle/line drafts draw by shape semantics (no bounding rectangle), horizontal and vertical lines commit correctly; polygons freeze as closed and filled when no default label is set; the inline label picker supports typing a new label and no longer swallows Enter during Chinese IME composition; the overlay cache key includes the viewport/hover/live set and fixes DPR double scaling; non-interaction pointer moves push renderer meta (draft previews and hover track the cursor).
- **Exception-path feedback**: opening a quarantined corrupt JSON shows the `.corrupt` backup and re-annotate hint; `Ctrl+S` save failures show an error and keep the unsaved state;
- **Training weight-download progress no longer hijacks the training progress bar**: when training starts with an undownloaded weight, the download percentage is shown only as a phase hint; the progress bar follows epoch/batch progress as in the Qt implementation, and the phase hint is cleared when the first epoch starts, so reaching 100% download no longer pins the bar at the end;
- **pnpm store no longer lands in the drive root**: `xccv/webapp/.npmrc` explicitly points the pnpm store to `~/.xccv-pnpm-store` under the user profile, preventing `.pnpm-store` from being created at the drive root during install/build; a static guard locks the setting.

### Changed

- **Annotation platform entry**: the home annotation card, training info-page jump and launch scripts all point to the Web annotation platform (`annotation`); the legacy Qt entry remains only as the hidden fallback key `annotation_qt` (removed in V0.8.11); `labelme/` serves only as the format-compat layer and test reference in this release (removed in V0.8.11);
- **SAM settings consolidated**: the "Small target zoom" section was removed and `sam.params` is reduced to `mask_threshold/pick/device/half`;
- **Setting removed**: "prefill dialog with last label" was removed (replaced by the inline label picker);
- **Version**: 0.8.9 → **0.8.10**.

### Verification

- Version consistent at 0.8.10 across `xccv/__init__.py` / `pyproject.toml` / mock / version assertion;
- E2E full suite **101/101** (annotate 29 cases);
- Full `run_tests` **63/63 PASS (failed 0)**; `policy_lint` / `doc_reconcile` / `i18n_audit` (0 hardcoded Chinese hits in webapp) / `run_lint` / `check_weight_hashes` / `compileall` all green.

## [0.8.9] - 2026-12-16

> Theme: platform extension (platform capability layer / ONNX backend / detection
> plugins / unified tiled inference) + baseline cleanup and security hardening.

### Added

- **ONNX Runtime CPU backend (classification first)**: new
  `xccv/engine/onnx_runtime.py` (torch-free) runs `.onnx` classifiers on
  `onnxruntime` CPUExecutionProvider; preprocessing matches
  `ClassifierModel.predict` exactly (PIL bilinear resize + RGB + /255 + ImageNet
  normalization + softmax) with a ≤1e-4 per-class probability parity assertion
  against torch; supports embedded `xccv.*` metadata or `<model>.onnx.json`
  sidecar, color/gray, NCHW/NHWC; ships `export_onnx_classifier` and the CLI
  `python -m xccv.engine.onnx_runtime --export-classifier best.pt --dst best.onnx`;
  `models.load_model` routes `.onnx` to the torch-free backend and
  `registry.load_model` follows; the testing UI shows the ONNX inference form
  (`form='onnx'` contract + zh/en strings + mock).
- **ONNX export in Accelerated Export UI + YOLO detection support**:
  Model Acceleration now offers an "ONNX model (.onnx, CPU universal)" target
  (precision applies to TensorRT only); new unified `export_onnx_model` supports
  classifiers and YOLO detectors, with self-describing detection metadata
  embedded for YOLO (input size read from the ONNX graph; loads without sidecar
  or plugin manifest); export worker and `tools.export` accept `onnx`; spec doc
  updated with UI/CLI/YOLO metadata sections.
- **Tiled inference unified in the engine layer**: `tiled_infer` reuses the
  same tile window starts as tiled training and exposes `supports_tiled` /
  `run_inference` (detection tiled, non-detection fallback to whole image,
  unified two-stage downscale/restore); testing and deploy service share the
  same path, fixing non-detection tiling in the service.
- **Generic ONNX detection plugins**: new
  `xccv/engine/models/onnx_plugins.py` (manifest validation / registry /
  directory scan / path matching / sidecar) and `OnnxDetectionModel`: drop a
  model `.onnx` plus a manifest JSON into `platform_data/onnx_plugins/` to add a
  custom detector without touching source; preprocessing supports RGB/BGR/gray,
  letterbox/stretch, scale/mean/std, NCHW/NHWC; decoding supports `yolov8` /
  `yolov5` / `end2end` (`box_scale` input/normalized/image), class-wise NMS and
  coordinate mapping back to the original image; runtime `conf`/`iou` override
  manifest defaults.
- **Docs/examples**: `docs/ONNX模型后端与插件规范.md` and
  `docs/examples/onnx_plugin/` (`plugin.json` + README).

### Fixed

- **Lifecycle/concurrency and frontend contract fixes**:
  - Lifecycle/concurrency: InferSession ignores stale handle exits/events;
    training/review/A-B compare/model-tools register jobs before spawn with
    rollback and identity-checked cleanup (cancel no longer emits failure);
    model/flow unload uses a `retired` recheck with LRU `last_used` and
    `_loading` cleanup; train lock atomic writes and corrupt-lock recovery, and
    training child stops on stdin EOF; deploy poller steady-state restart
    window, truthful failure for external service stop, regen_key stops with
    old key first; watchdog generation and no false self-heal on startup
    failure, terminate escalates to kill; status bus cleaner identity check;
    job runner queue-based pump (grandchild-held pipes no longer block the
    gate), async stdin writes, async pipe close, watchdog exits on
    `NoSuchProcess`, POSIX process groups.
  - Frontend/contracts: per-command timeouts (model load/unload, deploy
    load/consistency, C# build, apply threshold); `useBridgeReadyEffect`
    re-initializes after reconnect; review project switch clears stale state,
    batch start failure resets running, info-page start error handling,
    training history request sequence guard, data grid syncs dataset prop;
    model-tools cancel/backup dir/estimate rows contract fixes.
  - Data/security: video frame extraction honors duration limit when frame
    count is unknown; tiling export keeps point/line shapes; result JSON
    finite-value cleanup with strict `allow_nan=False`; ASGI streaming request
    body limit (chunked included); C# SDK `ParseBatch` accepts both top-level
    arrays and `{"results":[]}`; web scanner covers full-width punctuation and
    36 sites moved to localized punctuation helper `lib/punct.ts`.
- **Path traversal and trust-chain fixes**: (1) Flow
  alias sanitization + contained package directory + failure cleanup in the
  service, and `.json` flow model refs validated via `flow_package.model_refs`
  across `model_file/model_path` and all suffixes (`PathNotAllowed` → 403);
  (2) project name validation rejects `.`/`..`/trailing dots and wraps
  `load/delete/save(old_name)` plus bridge entry points; (3) official weight
  hosts use exact-or-subdomain matching (blocks `evilgithub.com` style suffix
  spoofing); (4) XFF hops must be valid IP literals and loopback detection only
  accepts numeric IPs, dev bridge Origin check matches exact local hostnames;
  (5) custom operator `op_id` validated before `.op.json` access.
- **Missing GPU status line and frozen GPU memory on the deployment service
  page**: render the GPU status line (P-state / temperature / power / utilization /
  SM clock); the bridge status poller now pushes when GPU/memory fields change
  (nvidia-smi query cached for 10s), so memory updates in real time.
- **Duplicate training stealing GPU memory**: the web bridge `training.start` now
  uses the cross-process `train_lock`, with the lock bound to the training child
  PID (a running training keeps the lock even after the main window exits) and
  released on done/failed/cancelled/crash.
- **InferSession writer thread / handle leak**: unified `_retire_writer` sentinel
  (exit and rebuild paths) plus exit self-check in the writer loop.

### Changed

- **Platform capability layer**: new `xccv/platform_win.py` centralizes all
  Windows-only calls (icacls / taskkill / csc / nvidia-smi / default-app open /
  explorer reveal / hidden-window flags) with safe POSIX fallbacks (chmod 0600 /
  process-group kill / xdg-open).
- **Baseline cleanup**: ruff 416→344 (BLE001/S110/RUF059/E741/F841/TRY004 cleared);
  mypy 125→56 (registry/ocr/pruning/subspacead/ov_runtime/trt_runtime cleared);
  silent exceptions logged at 26 sites.
- **Baseline cleanup completed**: mypy engine baseline 56→0; ruff repo baseline
  344→0 (RUF012/RUF046/UP031/G201/PLW1510/SIM117/B008 etc. cleared; lint/mypy
  baseline files reset to empty); i18n unwrapped strings disclosed at a
  4199-entry baseline (`i18n_baseline.json`, A-class 0);
  runs reviewed under the three-way retention rule with temporary artifacts removed.
- **Regression**: new `tests/test_platform_win.py` (21 cases),
  `tests/test_session_lifecycle_regress.py` (12 cases),
  `tests/test_safety_regress.py` (8 cases),
  `tests/test_onnx_backend.py` (14 cases),
  `tests/test_stability_regress.py` (20 cases).

## [0.8.8] - 2026-12-14

> Theme: the main window becomes the distribution hub as training /
> deployment / model-tools / flow / workbench all go full-web; unsupervised
> anomaly detection and OCR get end-to-end adaptation; decoupling hardening
> and baseline paydown; site-wide English and unified release branding.

### Added

- **Main window as the distribution hub**: the new web main window hosts the
  AI distribution cards and embeds the deployment page — recent projects,
  platform cards, a service-status capsule and search; platforms not yet on
  the web launch their existing standalone windows; the window model is back
  to the Qt semantics (one top-level window per project, parentless child
  windows with their own taskbar entries); run.py and launcher entries merge
  into the main window with `*_qt` fallback keys kept.
- **Training platform on the web**: project card wall and the project window
  (info / training tabs) — parameter forms sharing the single project.json
  source with Qt, three dataset-visualization charts with augment previews,
  quick / expert parameter tracks with smart suggestions, uPlot live
  per-epoch curves, confusion matrix and per-class table, pre-flight checks,
  dataset health reports, developer options and delete safeguards.
- **Deployment platform on the web**: three standalone child windows
  (inference service / model load / C# test); service status polling with
  three-state change broadcast; the service window hosts the dynamic island
  (hover quick panel / persisted position) and the system tray.
- **Model tools on the web**: pruning / accelerated export (TensorRT /
  OpenVINO / OVIR) / five data toolbox tools (each its own window,
  parallelizable) / job state and emergency stop; the defect-generation card
  launches the standalone studio process directly.
- **Flow platform and operator workbench on the web**: three-column layouts
  (image tree / preview / edit+run; operator library / single-op trial /
  combo test); run, canvas editing, pack / unpack, batch inference with live
  progress, full-node detection overlay, custom-operator import / edit /
  hot reload.
- **Actionable error hints**: a zh/en catalog of frequent error codes with
  causes and troubleshooting steps (xccv/error_hints.py); the inference
  service error envelope gains a hint field; UI surfaces append actionable
  hints under the original message; a first-run four-step onboarding card
  (skippable / resettable).
- **Active-learning loop**: one-click group reflow of miss / false-alarm
  groups back to the training set as "to-annotate" (with original labels or
  predicted boxes; sha1 ledger prevents duplicates and records batches).
- **Unsupervised anomaly detection and OCR, adapted end to end**: training
  quick-config "library build" presets and staged progress with per-family
  parameter visibility; new flow nodes for anomaly detection and OCR with
  threshold routing; OK/NG banners and OCR text rendering in testing /
  review; model tools block free-training paradigms up front; a missing OK
  directory now warns explicitly and records ok_source.
- 12 new test modules (model adaptation, main-window shell, TrainConfig
  slimming, bridge extensions, decoupling guards, live retranslation, flow
  web, hardening); webapp E2E grows to 17 specs.

### Changed

- **Frontend project moves into the package**: webapp/ → xccv/webapp/
  (runtime resolves the in-package dist first, legacy root layout still
  compatible); the CI web job paths and caches follow.
- **Bridge catalog 70 → 94**: system.launch_platform / deploy.island /
  flow.custom_* and more; per-domain web shells converge on shared
  infrastructure with gui coverage on every host.
- **Decoupling hardening**: the shell zero-ML guard expands (a 52-command
  in-process battery without torch, logic-layer must not import UI modules,
  shell dependency-closure negative checks); shared inference sessions
  rotate multiple models (mismatched weights reload automatically); the
  model catalog is torch-free (the model dropdown no longer loads torch on
  first open); consistency self-checks use a short-lived engine session.
- **TrainConfig slimming**: family-specific parameters (R-CNN / Mask / YOLO
  / tiling, 16 in total) move into model_params; legacy attribute access
  stays compatible; project.json and metrics snapshot keys are unchanged
  (zero migration for existing projects).
- **Training charts rebuilt**: the uPlot wrapper separates structure from
  data (loss curves no longer stack), initial aspect 2:1 clamped to the
  viewport, hover snaplines lock to the nearest epoch with live readouts,
  and the compare window gains a metric filter panel.
- **i18n and UX**: Qt-side dead-key cleanup and B-class tr() wrapping with
  named placeholders; an AST-level hardcoded-Chinese scanner joins the
  release blocking gate (English mode no longer leaks Chinese); language
  switching applies in place (Qt native windows retranslate in place, web
  shells switch via i18next — even while training runs).
- **Release surfaces rebranded**: Chinese name「XC视觉多功能平台」/ English
  "XCcv Multi-functional Platform" across README, CONTRIBUTING,
  THIRD_PARTY_NOTICES, SECURITY and the intro docx (renamed, with body text
  and running headers rebranded); English editions of the result-JSON
  contract, the operation manual and the security policy.
- **Toolchain**: the ruff baseline shrinks 1239 → 416 findings (216 slots);
  the mypy engine-layer baseline 190 → 121; 89 silent exceptions cleared;
  one-off scripts trimmed 327 → 94; a mypy baseline tool lands;
  black runs report-only on changed files; coverage gate starts at 60%.
- **Frozen Qt pages expanded**: the registry now covers six pages (testing /
  training / deploy / modeltools / data_grid / compare) under the dual-stack
  discipline reconciliation.

### Fixed

- **First-frame modal flash eliminated**: static portals become controlled
  Modals with forceRender and a delayed mask fade; settings / about /
  confirm dialogs hold their enter state on the first frame.
- **Training platform**: model dropdown first-open jank (torch-free catalog
  plus idempotent warm-up with loading feedback); bubble-chart functions now
  pass through (the ECharts wrapper no longer strips symbolSize / tooltip);
  charts adapt on viewport shrink; compare exports create parent dirs;
  run deletion shares the scan-time path rules; the visualization page
  follows record selection instead of being pinned to the live run.
- **Testing / review platform**: review task semantics fall back to the
  selected project; tiled inference is detection-only; review verdict state
  updates live; thumbnails switch to an LRU cache with a smaller cap;
  dataset health handles directory-style datasets.
- **Web shell stability**: language switching no longer rebuilds windows;
  the bridge self-heal loop is completed (false-ready fix, calls during
  handshake suspend until ready); cross-package import paths and in-shell
  route-lock races; project-window blank open (the installer now builds and
  verifies the dist); Chromium 83 flex-gap regression closed.
- **Engine correctness**: filtered detection flows keep image-level scores
  and per-box text; anomaly z-scores no longer leak into classifications;
  grayscale-trained models carry color_mode through accelerated export;
  YOLO classification weights output class probabilities; tiled inference
  falls back to whole-image for non-detection tasks.
- **Flow engine**: executor timeouts and cancellation tokens; iterative DFS
  cycle detection; morphology kernel shape fix; locate with empty-ROI crash;
  table-node ResultList access; flow cache keys move to BLAKE2b with lazy
  whole-graph keys in production.
- **Annotation**: six fixes around the L-key AI annotation (results no
  longer lost on save), brush multi-region labeling and dirty-flagging on
  autosave failures.
- **Defect synthesis**: batch memory containment (lazy decoding plus count /
  pixel / total guards); 16-bit and grayscale depth normalization; numeric
  deterministic snapshots and a unified JSON golden; clone and Poisson path
  corrections.
- **Inference service**: batch admission slots with real 429 Retry-After;
  per-image streaming frames for review (no single-line JSON peaks);
  runtime crash self-heal with restart counting; tray menu refresh at
  runtime and slot-signature compatibility; TRT builds show a
  "building…" indicator instead of 0%.
- **Model tools**: empty export destination derives a sibling artifact from
  the source weights; pruning phases report Chinese events with completion
  notices; stale plans invalidate on failure; execution mutex prevents
  double runs.
- The deploy page no longer overflows 1280×780 (three adaptive cards); the
  split-ring center shows a single-line percentage without clipping; EN-mode
  task badges and model descriptions route through the label mapping layer.

### Dependencies

- Dependabot batches absorbed: anomalib 2.8.0, onnxruntime 1.32.0,
  fastapi 0.165.2 (both files), openvino 2026.5.1; frontend CI actions
  upgrade to pnpm/action-setup v6.1.1 and actions/setup-node v7.2.0
  (SHA-pinned with comments synced); dependency and workflow updates move to
  a biweekly review cadence with the torch matrix unchanged.

### Security

- **Decode-bomb guard up front**: PIL rejects oversized declared dimensions
  before decoding and the OpenCV global pixel cap tightens, covering the
  service / flow / defect-synthesis / shared image readers; the labelme
  bomb threshold is restored.
- CodeQL and pip-audit remain report-only reviews.

### Tests

- The matrix now runs 57 entries (53 domain modules + 4 behavior locks under
  tests/modules) plus 68 Playwright E2E cases on the mock bridge (CI web
  job); new gates include the webapp hardcoded-Chinese scanner, the shell
  zero-ML command battery and dependency-closure guards, and a 24-case
  model-adaptation lock; the ruff incremental baseline is 416 findings /
  216 slots; i18n reconciliation holds A-class at 0.
## [0.8.7] - 2026-12-07

> Theme: the testing platform moves to a web-embedded UI and the architecture
> decouples. The UI shell no longer depends on torch — all ML work runs in
> engine subprocesses (dual-venv install by default); the testing platform
> switches to a React frontend hosted in QtWebEngine; the dependency and
> security closeout batch ships with this release.

### Added

- **webapp frontend (React 18 + TypeScript + Vite + antd 5)**: the testing
  platform's standard and project-review pages land in full — detection/mask
  overlay canvas, draggable threshold curve, four-state review verdicts
  (pass / miss / false alarm / uncertain), reflow-to-training-set, model A/B
  comparison, batch settings and the single-image result window; all copy in
  zh/en, with 26 Playwright E2E cases.
- **Qt↔Web bridge (xccv/bridge)**: a single command catalog (30 commands +
  event bus), QWebChannel host and an error-code system; contract snapshots
  reconciled on both the webapp and bridge sides; the dev pairing server
  listens on loopback only; the mock transport lets a plain browser exercise
  every page feature.
- **Engine job framework (xccv/jobs)**: training / inference / export / SAM
  annotation / AI batch pre-annotation all run as engine subprocesses —
  JSON-line protocol + event pump + RSS watchdog + process-tree cancel;
  the protocol is specified in docs/job_protocol_v1.md.
- **Session clients (xccv/sessions)**: request-response clients for the
  resident inference subprocess (lazy start, latest-request-wins per
  channel); flow-canvas AI operators reach the engine subprocess through a
  remote model factory.
- 8 new test modules: bridge contract, job runner, architecture closure,
  shell zero-ML scan, web hosting guards, web build E2E, webapp shell, and
  cross-language style reconciliation.

### Changed

- **Testing platform entry switches to web hosting**: a QWebEngineView loads
  the webapp build plus the QWebChannel bridge host; the Qt version stays as
  a fallback (launcher key `testing_qt`, not exposed in the UI). Compatibility
  is pinned to the embedded Chromium 83 baseline: runtime shim for antd
  logical CSS properties, modal positioning/animation compatibility, ES2021
  down-leveling, classic-script bundle.
- **Shell dependency split (dual venv)**: requirements.txt is trimmed to the
  UI-shell group (zero ML) and the torch stack moves to
  requirements-engine.txt; install.bat / setup_env.py create venv-shell and
  venv-engine in one pass by default; the inference service subprocess is
  launched by the engine interpreter.
- **Model contract split**: the torch-free Prediction data contract moves to
  its own module; package-level model imports become lazy; weight-loading
  trust-boundary comments added.
- **Toolchain**: run_tests gains a dual-venv retry route; doc_reconcile adds
  dual-venv and job-protocol checks; i18n_audit adds the webapp locales
  section and placeholder checks; policy_lint adds a frozen-Qt-page
  removal-only policy (tools/frozen_pages.json baseline); the ruff baseline
  shrinks to 565 slots / 1347 entries; 97 historical version-marker comments
  removed from source.

### Fixed

- **Training hang at start (GUI mode)**: the training subprocess's stdin
  stop-watcher thread deadlocked against DataLoader multiprocessing spawn
  handshakes — replaced with PeekNamedPipe polling; the stop protocol and
  graceful-stop semantics unchanged.
- **Engine subprocesses popped console windows**: the job runner now spawns
  with CREATE_NO_WINDOW across the process tree, and closing a stray console
  no longer stops training.
- **R-CNN export container missed structure switches**: slim_head /
  anchor_base now travel inside the container, so light-head exported models
  load correctly; OpenVINO R-CNN on CPU keeps feature tensors on the model
  device.
- **Export failures were invisible**: export failures always land in the
  platform log and the UI; missing TensorRT/OpenVINO runtime errors use
  install-oriented wording with the current interpreter path; task start
  logs print the engine interpreter and torch version.
- **ONNX export pinned back to TorchScript**: torch 2.9 defaults to the
  dynamo exporter which needs an extra dependency — dynamo=False keeps the
  production IR on the existing opset-17 pipeline.
- **Installer picked the wrong torch wheel variant**: the local version
  segment (e.g. +cu128) is pinned per selected index, so GPU machines no
  longer silently install CPU torch.
- **Job memory watchdog default raised 8GB→16GB**: legitimate transient
  peaks in large-image training/validation no longer kill the process tree;
  XCCV_PRUNE_MEM_LIMIT_MB override unchanged.
- **Launcher exited silently on failure**: all entry scripts pause on the
  failure branch and write guidance to
  platform_data/logs/launcher_last_error.log.
- **CJK-path visualization output**: batch visualization writes via
  imencode+tofile, fixing silent mojibake on GBK machines.
- **Flow loading robustness**: load_flow returns None on broken JSON instead
  of raising UnboundLocalError; tiled-inference bbox extraction works again.
- **Bridge self-healing and touch reachability**: bridge calls time out at
  45s and auto-rehandshake when not ready; thumbnails open the single-image
  result on single click (reachable on touch / no-hover input); the bridge
  status dot is always visible.
- **Off-screen modals and jank fixed (Chromium 83)**: antd 5.27's inset
  shorthand is dropped by the old engine, throwing modals outside the
  viewport — the style shim now pre-rewrites style text and observes Text
  nodes; review-page thumbnails are memoized and mask animations shortened,
  removing open/close jank; a transient first-frame natural-state flash
  (style-sheet parsing lagging behind the first paint during open) is fixed
  by pre-mounting modal portals and styles at page startup (forceRender),
  so the first visible frame already holds the enter state.
- **i18n placeholders**: single-brace placeholders in webapp copy become
  double braces; the audit tool now guards the same class of defect.

### Dependencies

- **Version matrix reverted torch 2.9.1 → 2.7.1 / torchvision 0.24.1 →
  0.22.1**: 2.9.1 leaked host memory throughout Windows training and
  regressed R-CNN step time ~4×; after the revert a single epoch plus
  validation runs in 96s with flat memory. Re-upgrade will be re-evaluated
  on the same metrics once upstream lands a fix.
- Dependabot batch merged: loguru 0.8.0, PyQt5 5.15.11, uvicorn 0.55.0,
  pyqtgraph 0.14.0, fastapi 0.165.0; actions/checkout v7.0.1 and
  actions/setup-python v7.1.0 (SHA pins + comment sync); codeql-action
  v4.39.5.
- The engine dependency group now includes openvino==2026.4.1 by default
  (CPU suffices for export); TensorRT stays optional with install docs
  pointing at the engine environment; requirements-engine pins are synced
  with the main dependency group.
- CI adds a web-frontend job (typecheck / lint / build + Playwright E2E);
  pip-audit stays report-only.

### Security

- defectgen error notes stabilized: fallback and batch-failure notes keep
  only the exception type name, details go to logs only, and batch payloads
  no longer carry tracebacks; trust-boundary comments added in service and
  defectgen. All 19 CodeQL alerts are closed (4 fixed, 15 dismissed with
  rationale).

### Tests

- The test matrix grows to 46 modules (41 domain + 5 behavior locks under
  tests/modules) plus web-frontend E2E; new guards cover the frozen-page
  baseline, shell zero-ML scan, cross-language style reconciliation and the
  bridge contract; i18n stands at 935 sites / 1916 keys / 0 missing.

## [0.8.6] - 2026-12-03

> Theme: security-hardening release. Full de-pickling of weight loading,
> subprocess-based training with a mutex gate, inference-service security
> hardening (proxy trust chain / path redaction / download hashes / supply
> chain CI), YOLO pruning re-evaluation with hard evidence, and a
> loss-function defect fix that affects class-imbalance training.

### Fixed

- **FocalLoss class-weight ordering defect**: class weights were
  previously applied inside `nll_loss`, polluting the true probability
  (p_t = p^w) and degrading the modulating factor to (1-p^w)^gamma — with
  class weights enabled, high-confidence samples of heavily-weighted
  classes were barely down-weighted and Focal degenerated into weighted
  CE. Now: the modulating factor is computed from unweighted CE first;
  class weights are applied only as a final outer multiplication. Locked
  by regression tests (hand-expanded reference + down-weight numeric
  check on confident samples).
- **Language-switch watcher fallback**: the language-preference watcher is now
  dual-channel — QFileSystemWatcher notifications stay the fast path, backed
  by a 1.5 s content-digest polling timer; both feed the same debounce entry.
  When Windows file notifications are lost or watch paths are silently
  dropped, a language switch takes effect within about 2 seconds (the lost
  path is re-attached automatically), so "change the language, restart to
  apply" no longer occurs; behavioral locks cover the polling entry and the
  real timer chain.

### Security

- **De-pickled weight loading**: new `engine/ckpt_safe.py`
  (`weights_only=True` + numpy 2.x allowlist + Chinese migration hints);
  all 11 native-format (xccv-*) load sites migrated; legacy pruned
  artifacts (embedded whole-network objects) are rejected with re-prune
  guidance;
- **Pruned artifacts v2**: pruned outputs no longer embed whole pickled
  networks — new `pruned_v2` format (structure descriptor + state_dict),
  reloaded via shape-transplant rebuild (topology preserved, weights
  restored key-by-key, forward identical to the original pruned net);
- **Inference service**: new `trusted_proxies` proxy trust chain (only
  trusted proxies' X-Forwarded-For is honored; spoofing has no effect);
  `/v1/models/status` and flow status return file names only; flow result
  `source.path` redacted unless `debug_paths` or actual loopback client;
  error responses strip internal paths for non-loopback clients;
- **Weight download hashes**: all 13 url entries carry official SHA-256
  fingerprints, verified after download (mismatch deletes and re-downloads);
  fingerprint-less entries are restricted to official domains; new CI gate
  `tools/check_weight_hashes.py`;
- **Defect-synthesis directory registration**: `/api/allow_dir` now
  requires explicit confirmation (`confirm=true`, produced by the UI
  dialog) — a leaked token no longer grants arbitrary directory
  registration.

### Training

- **Training mutex gate**: process-level "one training at a time" (lock
  file + stale-pid recovery); a second training shows a dialog to wait or
  stop first;
- **Subprocess training**: training runs in an isolated process (JSON-line
  protocol for progress, QProcess managed) — crashes no longer take down
  the UI; failure reasons still surface; the mutex releases on exit;
- **YOLO stop button enabled**: graceful stop via ultralytics 8.4.7
  (`trainer.stop`) — stop semantics now hold for all model families
  (best weights saved before exit);
- **Split semantics**: train/val overlap or reuse (self-evaluation) is
  flagged in red on the training page; new "group by original image"
  split (prevents tile leakage); result tables gain "evaluation scope"
  and "split grouping" rows.

### Service

- Two-phase LRU eviction: registry pop under the pool lock, heavy cleanup
  outside — long inferences no longer block concurrent model-management
  requests with second-scale gc; flow session cache clears per revision
  generation (long-lived sessions no longer grow linearly);
- **Crash self-healing**: the deploy platform auto-restarts the service
  process on unexpected exit (up to 3 consecutive), with counters and
  alerts, then falls back to manual guidance; NSSM service form gets
  OS-level restart too;
- **OpenVINO loading robustness**: dynamic spatial dims are rejected at
  load time (Chinese guidance to re-export); temp dirs are cleaned up
  immediately on failed loads (long-lived services no longer accumulate);
- TRT pipeline alignment: R-CNN preprocessing now letterboxes like the
  source model (fixes score deviation); classifier engine gains
  score_semantics; engine metadata carries color_mode; OpenVINO-tier ONNX
  export supports dynamic batch.

### Toolchain

- mypy incremental baseline in-repo (`tools/mypy_baseline.json` + CI
  report step, report-only);
- pre-commit ruff switched to baseline-incremental semantics (staged
  reconciliation) — files with legacy violations are no longer blocked
  wholesale, removing the `--no-verify` escape hatch;
- CI gains CodeQL (weekly python scan) + Dependabot (pip/actions weekly)
  + pinned action SHAs;
- icon generation scripts moved to `tools/icons/`; requirements.txt gains
  a runtime-vs-dev dependency scope note.

### YOLO pruning re-evaluation

- Dedicated evidence: the torch-pruning DepGraph whole-graph route was
  measured on a real machine at **over 30 GB of RSS** (combinatorial
  group explosion, not just slowness) — the production gate stays
  disabled; the manual BN channel-merge route is proven feasible in
  mechanism (linear segment: 0s pruning / forward ok / ultralytics
  export compatible); full-graph rollout needs a connection table and is
  deferred to a later release.

## [0.8.5] - 2026-12-01

> Theme: engineering-infrastructure batch. Three new gates (lint / typing /
> coverage) and a unified launcher solidify the delivery baseline; a new
> OpenVINO inference backend tier; test locks move from "source text
> comparison" to behavioral assertions.

### Model Tools

- **OpenVINO export & inference**: the acceleration window offers two tiers,
  TensorRT or OpenVINO; `.ovir` container format, export & inference on CPU
  alone; classification / YOLO / Mask R-CNN tiers mirror the TensorRT track,
  reusing the same predict contract, file filters and the `.xvap` pack
  whitelist; `pip install openvino` is an optional dependency;
- **OpenVINO field fixes** (three issues, itemized):
  - YOLO export no longer assumes fixed IR file names — the IR pair is taken
    from what the export directory actually contains
    (`<weight-stem>.xml/.bin` + `metadata.yaml`); when the pair is not
    exactly one, a clear message is shown and the intermediate export
    directory is cleaned up (previously FileNotFoundError);
  - the load-side temp directory suffix is now `_openvino_model` —
    ultralytics detects the OpenVINO format by that substring in the
    directory name (previously TypeError);
  - the `.ovir` container now ships `metadata.yaml` (YOLO tier); older
    containers fall back to synthesizing task/batch/imgsz/stride/names from
    the container header — ultralytics' xml branch hard-depends on a
    same-directory metadata.yaml and raised UnboundLocalError without it;
  - inference reads `CompiledModel.outputs` — openvino 2026 removed the
    legacy `.model` attribute (previously AttributeError on
    classification / R-CNN inference);
  - the contract suite gains two real smoke tests (real ultralytics export
    modeling / minimal-IR real openvino compile+infer, auto-skipped when
    the dependency is absent).

### Annotation

- The label input dialog now carries a proper window title (previously
  empty in the packaged state, so the OS title bar showed the pythonw
  process name).

### Training / Testing

- **Loose-metric consolidation**: the IoU 0.10/0.25/0.50 three-tier bbox
  mAP/mAR now live in a single implementation `engine/metrics/loose.py`,
  shared by YOLO and R-CNN evaluation, with a new per-class AP@50 output.

### Engineering

- **Three new gates**: ruff static checks behind an exemption-baseline
  incremental gate (tools/run_lint.py; existing issues frozen, new ones
  block) with pre-commit hooks and a black report step; coverage wired into
  run_tests (`--cov`, CI threshold 60% to start); mypy engine-layer baseline
  report (197 legacy findings archived, shrinking per release);
- **Version-matrix single source of truth** `tools/versions.json`: setup_env /
  doc_reconcile / constraints.txt / README (both languages) reconciled five
  ways; constraints.txt pins the tested combo, install commands carry `-c`;
  CI gains a PR-stage pip-audit report step;
- **Unified launcher** run.py: the 9 platform bat files become 3-line
  forwards; interpreter probing lives in one place;
- **Behavioral test locks**: the 106 source-text locks flagged in review are
  rewritten per domain into behavioral locks (build the window, drive the
  signal, assert real values); new ultralytics upgrade contract suite
  `python -m tests.contracts_ultralytics`;
- Test hygiene and speed: --failfast and per-module durations; the training
  page snapshot generator is now in-repo (byte-reproducible); tests no longer
  touch real platform_data; i18n coverage baseline (entry / copy rates in
  tools/i18n_baseline.json); repo-wide policy guards (legacy wording / fixed
  button width / bare sip / demo key) moved to CI policy lint;
- labelme vendored copy gains an upstream commit baseline and sync process;
  CONTRIBUTING gains three how-tos (run tests / add operators / edit i18n).

### Review stop-gap fixes

- **Project rename fix**: renaming into an existing directory now merges
  per-child (name conflicts keep the target side) instead of nesting
  <new>/<old>; project.json fields pointing into the old directory
  (model_dir/dataset_dir/transfer_file) are rewritten to the new root;
- **Service config corruption guard**: a corrupted config.json is backed up as
  config.json.corrupt-<timestamp> and startup is refused with clear guidance
  (never silently overwritten by defaults); per-field type/range validation
  with fallback-and-log for bad values; missing API keys are appended only,
  preserving all other existing fields;
- **Unified flow upload guards**: /v1/flows/run now routes image uploads
  through the same streaming size limit and pixel cap as other upload paths
  (chunked uploads without Content-Length included); .xvap unpack limit is
  parameterized — the service upload surface follows max_upload_mb while
  local whitelisted paths keep the 8 GiB desktop cap;
- **Flow session cache semantics fix**: cache keys no longer use object ids —
  inputs are content-signed (SHA-1 image digests, per-item for lists) and
  source nodes key on path parameters' mtime_ns+size; overwritten source
  files / new directory entries / changed image content always recompute while
  identical source data still hits; shared-key writes are idempotent (unchanged
  values no longer bump the cache generation), restoring AI flow cache hits;
  cache-hit logs carry a key digest;
- **/metrics render snapshotting**: data snapshot inside the lock, gauge
  execution and text assembly outside — scraping /metrics no longer
  cascades into model-pool / inference locks;
- **Metric label normalization**: Registry.inc/observe normalize inputs
  (bare strings become endpoint labels; malformed labels rejected); the WS
  inference timing report now emits the standard label form;
- **Service log handle hygiene**: the deploy page closes its service.log
  handle right after spawning the process (no handle accumulation across
  start/stop cycles, no blocked in-process log rotation); failed rotations
  fall back to a fresh timestamped file with a logged warning;
- **GPU status line null guard**: nvidia-smi [N/A] fields render as an
  em-dash instead of raising TypeError on every refresh tick; the refresh
  timer callback is wrapped in a top-level guard;
- **Annotation archive path sanitization**: class names for "archive to
  class" are basename-sanitized with path separators rejected — archive
  directories cannot escape the dataset root;
- **PyQt5 bundled-runtime conflict root fix** (product-level fix for the
  WinError 1114 crash when a GUI process imports PyQt5 first and defers
  `import torch`, whose c10.dll then hits the legacy runtime; three layers):
  - new `xccv/vc_runtime.py` — process entries (package `__init__`, the
    unified platform entry and the main window) preload the highest-version
    VC++ runtime via ctypes across candidate directories (System32 /
    SysWOW64 / `scikit_learn.libs` / `torch/lib` / Python base prefix,
    excluding `PyQt5\Qt5\bin`; all 9 DLLs including vcomp140 OpenMP)
    **before any PyQt5 import**; the Windows loader keeps the first same-name
    DLL, so the 2020-era 14.26 series bundled inside the PyQt5-Qt5 wheel no
    longer wins the slot, and a newer wheel copy still beats an outdated
    System32 copy; idempotent and fully guarded — silently skipped on
    non-Windows, missing DLLs or load failures;
  - the one-click installer (`tools/setup_env.py`) passes `-c constraints.txt`
    for default pinned installs, compares each runtime DLL in `PyQt5/Qt5/bin`
    against System32 by the file-version quad and idempotently replaces stale
    copies with `.stale-<version>.dll` (rename, not delete — drop the suffix
    to roll back; safe across reinstalls); when the system copy is absent the
    wheel copy is kept as fallback; then runs `verify_runtime_chain` in a
    clean subprocess (`import xccv, PyQt5.QtWidgets,
    PyQt5.QtWebEngineWidgets, torch`) and fails with the official Microsoft
    VC++ 2015-2022 Redistributable (x64) link if DLL conflicts persist;
  - the environment checker (`tools/env_check.py`) now probes the full
    `xccv + PyQt5.QtWebEngineWidgets + torch` import chain and adds a VC++
    runtime check section with actionable repair guidance on WinError 1114 /
    c10.dll or `PyQt5\Qt5\bin` loads.

## [0.8.4] - 2026-11-29

> Inference service production hardening: security and observability. New
> read-only metrics endpoint, health-check tiering, WebSocket channel guards
> and cross-machine response sanitization; key storage and delivery channels
> fully tightened. This release also carries the full stop-gap fixes for all
> P0 findings of the external code review (see the last section).

### Inference Service

- **/metrics endpoint**: Prometheus text format — request counts by
  endpoint/method/status, admission rejections, inference and model-load
  latency histograms, model-pool and VRAM gauges, uptime. Protected by a
  read-only metrics_key; the main key also works; `Authorization: Bearer`
  supported;
- **/v1/health tiering**: health_detail config of auto/full/minimal — loopback
  gets full GPU and model-pool detail, remote gets a liveness signal and
  version only; health_require_key locks the endpoint; NSSM-style probes are
  unaffected by default;
- **WebSocket guards**: oversize frames close with 1009, frame-rate excess
  closes with 1013, both configurable; gate-release path cleaned up; error
  frames are sanitized for remote clients;
- **Error response tiering**: responses to remote callers are sanitized —
  server paths replaced with <path> and overlong messages truncated; loopback
  keeps the original text for debugging;
- **Key governance**: config.json is written with tightened Windows ACLs
  (current user/SYSTEM/Administrators only); the C# demo reads the key from
  the XCCV_API_KEY environment variable or standard input, and the deploy
  platform no longer passes it on the command line;
- **Cross-machine deployment guide**: docs/推理服务跨机部署指引 (Chinese and
  English) — nginx reverse proxy with TLS termination, X-Forwarded-For notes,
  metrics scrape config, two-machine drill checklist.

### Defect Augment Studio

- **Session token**: a one-shot token is generated per window and injected via
  the URL fragment; all /api data endpoints require the X-XCcv-Session header.
  The token never touches disk and expires when the window closes; it can be
  disabled in config.json.

### Engineering

- Internal task/defect tag cleanup: about 140 comment sites across xccv and
  tests rewritten as requirement/function wording;
- New contract suite tests/test_svc_harden.py with 21 cases.
- Test-suite governance: domain test modules consolidated to 38 (case count
  preserved); run_tests compares the process list before and after the run and
  reaps orphaned inference-service leftovers; one test case that started a real
  inference service now uses a stub.

### Review stop-gap (all P0 findings fixed)

- **Tiled-training coordinate shift**: annotations are shifted into tile-local
  coordinates before augmentation while ownership keeps original-image
  semantics — boxes inside offset windows regain correct positions and no
  targets are lost;
- **TensorRT export self-deletion fix**: the ultralytics build output is no
  longer unlinked when it lands on the destination path; a post-export
  existence check fails loudly on missing artifacts;
- **Evaluation IoU decoupled**: GT matching stats use a fixed EVAL_IOU=0.5;
  the inference NMS slider only affects inference — dragging it no longer
  changes precision/recall;
- **.xvap unpack hardening**: member names reject path traversal and
  non-whitelisted suffixes; member-count/total-size caps and truncation
  guards; node model paths inside uploaded flow JSON go through the path
  whitelist;
- **Annotation rectangles use 2 points**: the detection fallback writes a
  2-point rectangle; shape validity is enforced before writing
  (rectangle=2 points, polygon≥3 vertices);
- **Unified sip import**: new xccv/qt_sip.py removes the import-order
  landmine of `import sip`; requirements pins PyQt5-sip;
- **det_filters image wiring**: the three filter operators read pixels from
  ImageData.mat and work when wired to an image input;
- **Single-item collection unwrap**: the flow executor unwraps len==1
  collections for non-list nodes, matching the "single = ImageData" contract;
- **Label-delete misfire fix**: previews dedupe by json_path; apply re-matches
  by label and skips files whose shape count changed; backup is on by default
  with collision-safe naming;
- **Gate completion**: run_tests discovers tests/modules recursively; CI gains
  a doc_reconcile step and reacts to **.md changes; doc_reconcile uses static
  AST parsing and no longer imports the model layer;
- **Residual service security**: auth on the docs family, WS pixel cap,
  streamed-upload metering with 413, atomic config.json writes,
  consistency-check model_id resolved by path, C# SDK owns its HttpClient
  with safe Dispose, background-thread exceptions log-only, flow-session
  cache cap, defect-gen upload-name sanitization, requirements comment fix;
- New regression suite tests/test_v084_regress.py with 31 cases; the five
  tests/modules behavior-lock suites joined the runner.

## [0.8.3] - 2026-11-24

> Data-tool expansion: Toolbox workbench (five data utilities) + two UX fixes
> + test-suite consolidation. Every data operation runs the
> "scan preview → confirm → execute" two-step flow; pure logic is layered
> separately from UI (xccv/engine/dataops has no Qt; UI lives in
> xccv/modeltools/toolbox).

### Added: Toolbox workbench

- The "Model tools" home card wall gains a **Toolbox** card opening a
  **standalone workbench window**: features laid out as project cards with a
  top **search box** (registry-driven); **extension port** — new tools
  register themselves in the toolbox subpackage and appear without host changes;
- Five utilities (all run in background with busy state and close-confirm,
  bilingual UI):
  - **Replace labels**: batch-rename labels in a dataset (optional full-word
    regex), syncing shape labels and image/shape flags keys;
  - **Delete labels**: delete matching shapes or filter whole images
    (image + annotation); emptied annotations remove the JSON per platform
    semantics; same-name image flags keys are cleared; **optional** backup
    folder, off by default;
  - **Move annotations**: filter by label/keyword and move image+JSON pairs,
    including **unlabeled plain images**; same-name conflicts are skipped with
    a move report;
  - **Sliding-window tiling**: crop large images into tiles with synced
    window-coordinate annotations (per-window polygon clipping); defaults
    match tiled training (tile 640 / overlap 20% / background keep 15% /
    min visibility 30%); objects in overlap zones are attributed to the first
    window only, matching training semantics;
  - **Video to frames**: extract by frame interval / target FPS / duration cap
    plus an export cap, with optional perceptual-hash dedup; outputs
    `<video>_f<index>.png`.

### Annotation platform

- **Immediate cursor switch**: entering/leaving draw mode via shortcuts or
  right click (Q/W/E/I/S/B/Esc) now switches the cursor instantly
  (crosshair/arrow) instead of waiting for the next mouse move —
  `Canvas.setEditing` refreshed the mode but not the cursor; no global cursor
  is set while the mouse is outside the canvas.

### Training platform

- **Visible pretrained-weight download**: a missing YOLO pretrained weight now
  downloads **visibly** at training start — the training window progress bar
  shows "downloading pretrained weight …" with percentage (new
  `TrainReporter.on_message` hook and `status_message` signal); the file lands
  in `weights/ultralytics/` (same location as bundled weights, so later runs
  hit the cache); on failure it falls back to the previous path (ultralytics
  handles it, default behavior unchanged).

### Engineering

- **Test-suite consolidation**: the 101 legacy test modules in `tests/` are
  merged into **39 domain modules** (annotation/training/testing/service/
  flow/tools), migrating all 1375 cases verbatim (structural equivalence
  asserted: class names and per-class counts match); the per-module subprocess
  runner `tools/run_tests.py` is unchanged;
- New pure-logic layer `xccv/engine/dataops/` (labelops / tiling_export /
  video_frames, no Qt) reusable by tool windows and services.

### Tests

- New contract/behavior locks merged into existing modules (no loose files):
  cursor immediacy 3, pretrained-weight download 7, dataops logic 12,
  toolbox registry/window/card-wall 7;
- Full regression `python tools/run_tests.py`: all 39 modules green;
  i18n audit A-class missing 0 (tr sites 904 / TABLE 1872).

### Added: one-click installer

- Root `install.bat` (pure ASCII) + `tools/setup_env.py`: GPU detection
  (nvidia-smi compute capability / driver tiers) → automatic torch source
  selection (cu128 / cu126 / cpu) → venv creation → two-phase install
  (pinned torch → requirements.txt) → writes `python_path.txt` → bilingual
  environment self-check. Python 3.11 hard requirement; stale-version venvs
  are renamed aside and rebuilt; failure branches give Chinese guidance.

### Added: two-layer weight download

- `tools/download_weights.py` (CLI: `--list` / per-family download /
  resume hints);
- Runtime takeover `xccv/engine/weights/ensure_family_weights.py`: SAM /
  DINO ViT-B/8 / DINOv2 / R-CNN backbones are downloaded automatically on
  first use (progress reporting, multi-source fallback, SHA-256 verification
  and more); supports two-level
  `org/<model>` cache layout and prunes HF cache shells that contain only
  configs;
- All weights live under the family-split `weights/` layout; DINOv2
  defaults to the hf-mirror endpoint.

### Changed: root directory cleanup

- The repository root keeps only `run_main.bat` and `install.bat`; the
  per-platform launchers moved to `scripts/` (they resolve the repository
  root automatically).

### Changed: anomaly detection in the testing platform

- Score-semantics threshold slider now uses the **image-score scale**
  (0~50, step 0.1, default 3.0, reciprocal conversion `conf=1/(1+z)`)
  with a direct numeric input box kept in two-way sync; the IOU slider is
  hidden for anomaly detection; panel layout keeps the input fully visible
  on narrow docks;
- Detection JSON gains an `image_score` field (additive); threshold
  conversion converged into the shared module `xccv/testing/review_logic.py`.

### Fixed: end-to-end progress for AI takeover

- Global progress hook for the unified downloader: every takeover entry
  (model init / canvas inference / batch pre-annotation) reports progress —
  stage messages persist on the status banner while percentages refresh the
  status bar; switching SAM variants while a download is running now queues
  and auto-loads the user's selection afterwards;
- R-CNN no longer triggers silent downloads at construction time (randomly
  initialized backbone; the unified downloader takes over on first fit with
  visible progress); mouse wheel no longer errors with no image loaded.

### Engineering and tests

- Dependency matrix aligned: torch==2.9.1 / torchvision==0.24.1 (README /
  requirements / CI in sync); `tools/doc_reconcile.py` gains a matrix
  reconciliation check;
- Tests: `test_tool_engine` fully offline (52→54 cases); anomaly contracts
  merged into `test_tst_platform` / `test_tst_review`.

## [0.8.2] - 2026-11-22

> User-feedback batch: annotation interaction fixes plus training/tool
> platform UX improvements and a rendering performance optimization.
> Includes one annotation-canvas gesture-decision fix (click a node and drag
> = move the node).

### Annotation platform

- **Drag timing**: clicking a polygon node (including its outside edge) and
  dragging immediately now **moves the node** instead of panning the canvas —
  the pan decision shares one hit-test semantics with selection (vertex hit
  by epsilon radius takes priority over shape body); also fixes the same-root
  issue where Alt+Shift point deletion and Alt edge point insertion were
  swallowed by panning;
- **Delete while drawing**: polygons selected in the label list can now be
  deleted while a polygon is being drawn (Delete key and right-click menu
  both work; deletion only affects finished shapes, never the in-progress one);
- **Configurable delete confirmation**: the delete confirmation dialog is now
  a setting (default off; "Language" menu → Confirm Before Deleting); when
  enabled it lists the targets **by name starting at 1** (no more generic
  "polygon N" numbering);
- **Large-image / many-vertex mask rendering optimization**: the canvas keeps
  an image-layer and a static-shape-layer offscreen cache; each frame is two
  1:1 blits plus live elements (hover highlight and dragged shapes stay live).
  Measured on a 3000×2000 image with 12×1000-vertex self-crossing polygons:
  plain frame 1085→110 ms (~10×), hover 2164→221 ms (~10×), drag 2160→782 ms
  (~2.8×); paintEvent is now exception-safe (guaranteed painter end);
- **Esc exit fix**: Esc-to-exit is now handled by an application-level event
  filter (`_EscExitFilter`) — it works with focus in any dock, the floating
  label list or a drawing state; Esc inside dialogs is not intercepted; in a
  drawing state Esc first discards the in-progress shape;
- **Empty annotations are not written**: with no shapes and no image-level
  flags set, saving or switching images no longer writes an empty label file;
  legacy empty files (`shapes=[]` with all flags false) do not count as
  annotated, and clearing a previously non-empty annotation removes the file
  on switch.
- **Failure-notification ordering**: the SAM background-load failure path now
  **emits the failure signal before unlocking clicks** — once an observer sees
  "unlocked", the failure notification is already queued, removing the
  occasional "UI usable but no failure message" window.

### Training platform

- A "Preparing new project…" floating banner shows before the new-project
  dialog opens (reuses the open-project U1 pattern with a repaint fallback and
  a ≥0.7 s minimum visibility; bilingual);
- The developer-options dialog no longer shows the title-bar "?" context-help
  button (no WhatsThis content — the culprit behind the stuck question-mark
  cursor);
- **Confusion-matrix rendering fix in the compare window**: a matplotlib
  canvas sizing regression — on high-DPI scaling (125%/150%) the old code
  overwrote matplotlib's physical-pixel sync with logical pixels, creating a
  shrinking sizeHint feedback loop that clipped the title and x-axis labels;
  sizing is now fully delegated to matplotlib (plus tight_layout and redraw).

### Model tools

- A "Loading tool components…" floating banner shows before the pruning /
  acceleration windows open (same U1 pattern);
- About 30 UI strings in the pruning/acceleration windows are now wired into
  the English translation layer (FP16/FP32 explanations, Browse, Export, etc.
  previously fell back to Chinese in English mode).

### Engineering & data

- **Dataset fingerprint v2**: the hash now covers relative paths + sizes
  (mtime removed) — copying a dataset no longer falsely reports "the dataset
  has changed"; legacy-fingerprint records show a "protocol changed" notice
  in the compare window instead of "changed";
- New `tools/i18n_audit.py`: AST audit of Chinese string literals vs the
  i18n_en.TABLE (A: tr sites missing keys / B: unwrapped literals / C: unused
  keys), wired into CI as a non-blocking report step (UTF-8 output for
  non-Chinese consoles); currently 801 tr sites / 1773 TABLE keys / 0 missing.

### Tests

- New annotation QTest behavior locks `tests/test_v082_annotation.py`
  (17 cases: pan-gesture locks / node dragging / delete-while-drawing /
  delete-confirmation contract / render-cache behavior) and
  `tests/test_v082_ux.py` (6 cases: busy banners / help-button removal /
  canvas sizing sync / tool-open banner);
- New on-device follow-up behavior locks `tests/test_v082_followup.py`
  (10 cases: Esc exit across six focus scenarios, dialog Esc not intercepted,
  Esc discards the in-progress shape, empty annotation not written, file
  removed after clearing, legacy empty files not counted, flags-only counted
  as annotated).

## [0.8.1] - 2026-11-21

> Hotfix for stop-the-bleeding correctness and security issues found in reviews.
> This release contains one **evaluation-protocol fix** (R-CNN NMS); historical
> evaluation metrics may not be fully comparable with 0.8.0.

### Security

- `/v1/admin/shutdown` now requires the API Key (previously any local process
  could stop the service unauthenticated);
- `/v1/config` response is field-whitelisted: `api_key`, `model_dirs` and
  `allow_any_path` are no longer exposed;
- **Inference-service upload guards**: per-request batch count cap (`max_batch`,
  default 32, exceeding → 400), request body size cap (`max_upload_mb`,
  default 100 MB, exceeding → 413) and single-image pixel cap (`max_pixels`,
  default 50M, exceeding → 413); new fields live in `ServiceConfig`
  (missing fields in old config files fall back to defaults);
- **Model-pool concurrency fixes**: per-path single-flight loading (one real
  load only, preventing doubled VRAM); unload/LRU eviction is now mutually
  exclusive with in-flight inference (released after it finishes); `last_used`
  updated under the entry lock; the flow pool follows the same semantics;
- **Defect-synthesis directory whitelist**: batch background/output directories
  are restricted to `platform_data` (default root) and explicitly authorized
  directories (`platform_data/defectgen/allowed_dirs.json`, registered via the
  UI after user confirmation); out-of-scope requests get 400 without leaking
  directory existence; job table TTL cleanup + table size cap + concurrent job
  cap (429);
- `SECURITY.md` adds a trust boundary: model files are trusted input
  (`weights_only` migration planned for 0.8.6).

### Fixed

- **R-CNN evaluation NMS never took effect**: evaluation wrote the invalid
  attribute `box_nms_thresh` (the real attribute is `roi_heads.nms_thresh`),
  so the effective NMS threshold drifted with whatever the last inference left
  behind. Evaluation now pins NMS to 0.2 and restores the previous value on
  exit; **historical evaluation metrics are not fully comparable with 0.8.0**;
- Downscaled inference (`max_side`/adaptive) dropped OCR texts when rebuilding
  the prediction — `texts` are now passed through;
- The result JSON `conf`/`iou` fields echo the effective values (previously
  null when the caller omitted them);
- `params_mb` was always 0 for wrapped models — the wrapper chain
  (`model`/`net`) is unwrapped to reach real parameters (with a `state_dict`
  fallback), so the status page shows real sizes again;
- Full regression no longer reads the user's language preference:
  `tools/run_tests.py` injects `XCCV_UI_LANG=zh` into every subprocess and
  `i18n` honors the explicit environment override.

### Tests

- New `tests/test_v081_hotfix.py` contract suite (28 cases): shutdown auth /
  config whitelist / body-pixel-batch limits / conf-iou echo / params_mb /
  OCR texts / model-pool concurrency (single-flight + unload mutex) /
  evaluation NMS protocol / defectgen directory whitelist and job-table
  governance.

## [0.8.0] - 2026-11-20

> **Major update**: the project is renamed to **XCcv Multi-functional Platform**
> and becomes **fully open source** from this release — the four previously
> closed capabilities (deployment inference service, model tools, TensorRT/ONNX
> export, classic vision operators) are now published with the source; the
> weight encryption/decryption system is **removed** (training artifacts are now
> plaintext `.pt` / `.engine`), and the external operator is redesigned as a
> pluggable-backend architecture.

### Added (full open source)

- **Deployment platform & HTTP inference service** (`xccv/deploy_platform.py` +
  `xccv/service/`): a FastAPI service loads models/flows as resident APIs
  (LRU pool + per-model lock), with single / batch / overlay / WebSocket
  binary-frame inference and `X-XCcv-Timing` per-stage timing; constant-time
  API-key comparison, concurrency gating, model path whitelist, self-hosted
  offline Swagger docs. The deployment platform provides the service console
  (host/port, API-key reset, desktop island, GPU insight), a model-loading
  window, a C# test card and a one-click local-vs-service consistency check.
- **C# SDK and demo** (`xccv/service/csharp/`): single-file `XCcv.Vision.Sdk.cs`
  thin client (.NET Framework 4.5+, compiled by the system csc, zero third-party
  dependencies) plus a bilingual WinForms test program (drag-and-drop inference,
  overlay preview).
- **Model-tools platform** (`xccv/modeltools/modeltools_window.py`): structured
  channel **pruning** (Torch-Pruning DepGraph; pre-training and post-training
  modes, isolated subprocess with a RAM watchdog and emergency stop); **TensorRT
  engine export** (YOLO via the native ultralytics path; classification via
  in-memory ONNX→TRT; Mask R-CNN feature-segment acceleration, with a metadata
  header recording classes/input size/build compute capability and a cross-GPU
  precheck on load); the matching `.engine` production runtime
  (`xccv/engine/trt_runtime.py`).
- **Classic vision operators** (`xccv/engine/flow/ops/`): 17 preprocessing
  (filtering/threshold/morphology/frequency/flat-field etc.), 7 locating
  (blob analysis, template matching, find line/circle/corner, line pair,
  rectangle fit), 2 measuring, 5 logic verdicts, 3 classic detection filters,
  4 output, 6 crop — built-in operators grow from 39 to **57** (66 nodes), with
  5 classic-vision flow templates (template-match prefilter, circle locate,
  line-pair level, blob prefilter, crop export).
- **External-operator plugin backend**: the `external_op` node is redesigned as
  a pluggable-backend architecture (`ExternalEngine` protocol + registry); the
  bundled OpenCV demo backend (mock) lets the node run end-to-end out of the
  box; real vendor SDK backends plug in via the same interface with zero node
  changes.
- **Platform experience**: workbench card wall and page stack, deployment /
  model-tools navigation, service-health capsule and desktop island, GPU
  monitor, classic-operator workbench, operator editor, training page split
  (`training/panels/`), double-click detection-result rendering, review-page
  "Open Flowchart" jump.
- **Test matrix**: five module behavior locks under `tests/modules/` and a
  training-page snapshot lock; `tools/run_tests.py` per-module subprocess test
  runner (a stable way to run the large suite on Windows).

### Changed

- **Renamed**: repository/docs renamed to XCcv Multi-functional Platform; the
  `-community` version suffix is dropped; the first fully-open-source release
  is 0.8.0.
- **Removed the weight encryption system**: training / pruning / per-epoch
  weights / flow packages / TensorRT exports are all plaintext (`best.pt`,
  `best_pruned.pt`, `epoch_NNN.pt`, plaintext `.xvap` container, plaintext
  `.engine`); loading a legacy `.xva/.xcs` container raises a clear migration
  message.
- The model-loading entry (registry) is refactored: routing by ckpt format /
  `.engine` metadata; TensorRT engines now use the `.engine` suffix.
- `requirements.txt` adds `torch-pruning`, `onnx`, `psutil`; `onnxruntime` is
  kept for EfficientSAM-assisted annotation.
- Testing-platform texts/filters referencing `.xva` now use the plaintext
  `.pt` / `.engine` wording.

### Removed

- The weight encrypt/decrypt tool window (the "Weight Encrypt / Decrypt" card in
  Model Tools) and the `engine/model_crypto.py` container implementation.
- The HALCON / VisionMaster vendor bridge adapters (in-process invocations and
  the HALCON operator migration mapper); the capability now lives behind the
  external-operator plugin-backend interface and vendor adapters are no longer
  distributed with the repository.

### Tests

- Full regression: unit tests (historical locks + module locks + page snapshot
  locks) and per-platform offscreen self-tests; results are in the release
  acceptance notes. Use `python tools/run_tests.py` to run per module.

- CI green on both platforms (Ubuntu / Windows): the test runner now sets up
  the subprocess environment itself (UTF-8 output, headless Qt/matplotlib
  defaults, VC++ OpenMP runtime preload on Windows), and cross-platform
  assumptions in tests were fixed (WebEngine platform choice, watchdog probe
  process, threaded model-load wait, log glob ordering).

### Third-party license changes

- New dependencies: Torch-Pruning (MIT), onnx (MIT), psutil (BSD-3-Clause),
  swagger-ui static assets (Apache-2.0, self-hosted at the service /docs).
- TensorRT is an optional external runtime (Apache-2.0), not distributed here.
- Attribution and full texts: `THIRD_PARTY_NOTICES.md` / `licenses/`.

## [0.7.3-community] - 2026-11-18

> Feature release: two few-shot anomaly-detection backends and a training-free
> paradigm UI, unified score semantics and review grouping, broader language
> rebuild coverage, and English UI for the defect synthesis tool.

### Added

- **Training: CIF few-shot anomaly backend** (DINO ViT-B/8 + fuzzy hypergraph,
  RGB branch; coreset memory, Bi-TF-MP propagation, hyperedge retrieval, z
  calibration; backbone weights are user-supplied).
- **Training: SubspaceAD few-shot anomaly backend** (DINOv2 features + PCA
  subspace; k-shot support 1–12, augmentation count configurable; reconstruction
  residual scoring and z calibration).
- **Training-free paradigm UI**: epoch/batch/learning-rate parameters hidden;
  progress shown by stage (features & memory / calibration / validation); loss
  area states that no loss curve exists; AUROC curve supported.
- **Score-semantics metadata**: models declare `conf` / `prob` / `z`; testing
  sliders, review threshold panel and unified JSON follow the declared semantics
  (z uses an unbounded dynamic axis).
- **Weak-GT review**: ANOMALY uses source folders as image-level GT (OK with
  detection = over-kill, NG with none = missed, NG with detection = correct);
  classification groups correct/wrong by folder label.
- **UI language**: training project windows follow host rebuilds; a loaded model
  prompts a window reopen; the defect synthesis tool is localized (DOM dictionary
  + canvas labels).
- **Compliance**: source attribution and license texts for CIF (MIT) and
  SubspaceAD (Apache-2.0), notice entries, `CITATIONS.md`, DCO and PR template.

### Changed

- Built-in models: 12 → **14** (CIF, SubspaceAD).
- `requirements.txt` adds pinned `timm`, `scikit-learn`, `anomalib`, `transformers`.
- README main-UI screenshot and docx Figure 1 updated to the 0.7.3 render.
- Training outputs remain plaintext `best.pt`; backbone weights are not
  distributed with the repository or source package.

### Fixed

- Platform windows did not rebuild after another process changed the language
  preference file (stale in-process cache).
- ANOMALY review counted OK-image false detections as TP, inflating precision
  and recall.
- Switching language with a loaded model lost the loaded weights; the UI now asks
  the user to reopen the window.

### Tests

- `python -m unittest discover -s tests -p "test_*.py"`: **239 tests passed**
  (194 from 0.7.2 + 45 CIF/review/semantics/language regressions; 5 CIF
  integration tests skipped by design when DINO weights are absent).
- `compileall` and the four-platform offscreen self-tests are recorded in the
  release packaging step.

### Third-party license changes

- Added CIF (MIT), SubspaceAD (Apache-2.0), timm (Apache-2.0), scikit-learn
  (BSD-3-Clause), anomalib (Apache-2.0) and transformers (Apache-2.0); all are
  AGPL-3.0-compatible. See `THIRD_PARTY_NOTICES.md` and `licenses/`.
- Standard DINO / DINOv2 weights are Apache-2.0; the repository does not
  distribute weights — users provide them.

## [0.7.2-community] - 2026-11-16

> Feature release synchronizing V0.7.2: four project-review fixes in the
> testing platform plus platform-wide **one-click Chinese / English switching**.

### Added

- **UI language: one-click Chinese / English switching**: choose the language in the workbench
  "Settings" dialog and every platform window follows after saving (no restart required —
  a preference-file watcher rebuilds the workbench immediately and each platform window
  automatically). Resident UI texts, message boxes / file dialogs / status bar / toasts,
  matplotlib and pyqtgraph chart texts, and the flowchart web canvas (node library / property
  panel / in-page texts) are translated; uncovered texts fall back to Chinese. The preference
  lives in `platform_data/ui_lang.json`.
- **Testing platform: Evaluated / Unevaluated decoupling**: the project review page gains a
  scope toggle — "Evaluated" shows the Correct / Missed / Over-kill groups, "Unevaluated" shows
  unlabeled production images as OK / NG (NG = at least one detection above threshold); the
  statistics row switches semantics with the scope.
- **Testing platform: A/B comparison cache and overall bar**: comparison results are cached by
  (model A, parameters, B weights, batch fingerprint), so accidentally closing the dialog and
  reopening reuses the result instead of re-running inference; the verdict statistics gain a
  four-segment stacked overall bar (A better / B better / Equal / Unevaluated).

### Changed

- **Testing platform: threshold sweep curves redesigned**: the curves now read "the **image
  count** of each group at threshold = x" — exactly the same semantics as the groups and the
  statistics row (always Correct + Over-kill + Missed = evaluated images; the score dimension
  also gets a missed curve). Switching Evaluated / Unevaluated re-bases the curves and the
  number row, while the axis still follows the dataset only (no axis re-layout on switching,
  so the threshold line is never pushed out of view).
- Per-detection records of unevaluated production images now enter the batch statistics
  (the data source for the OK / NG sweep and grouping, with zero re-inference).
- UI text trims: verbose hints on the flowchart page and the review page were removed
  (details live in the user documentation).

### Fixed

- Bottom-axis tick labels of the dimension threshold panel were squeezed together (root cause:
  a width-clamping API was misapplied to the bottom axis, compressing ticks into a few tens of
  pixels on the left); now protected by a rendering-level regression test.
- The missed curve on the project review page displayed incorrectly or not at all (the old
  curve used a detection-instance semantics and could only be drawn for geometry dimensions;
  resolved by the sweep-curve redesign).
- The review-and-reflow and model-A/B dialogs crashed on open (a translation helper was used
  without importing it, affecting both Chinese and English modes); a repository-wide static
  scan now guards against recurrence.

### Tests

- `python -m unittest discover -s tests -p "test_*.py"`: **194 tests passed** (the 170 from
  0.7.1 + 20 new 0.7.2 regression tests + 4 existing tests updated to the new semantics;
  covering threshold-panel rendering, sweep-curve numerics, scope-switch wiring, A/B cache
  reuse, the bilingual replacement layer / tree localization / language persistence /
  real-window integration, and the missing-import static scan).
- Offscreen self-tests of four platforms (workbench / training / testing / flowchart): passed.
- English-mode rendering verified by real screenshots of the workbench and the testing platform
  (acceptance evidence archived with the local release materials).

## [0.7.1-community] - 2026-11-14

### Added

- **Testing platform: dimension threshold panel rewritten**: fixed axes (confidence always
  0–1; area / short side / long side / gray difference expand in rounded steps from the current
  batch); smoothed scatter curves (normal / over-kill / missed); thresholds accept both line
  dragging and numeric typing; the foreground-ratio dimension was removed from the panel
  (the flow node keeps it).
- **Testing platform: missed-detection dimension data**: the geometry (area / short side /
  long side) of missed GT boxes now feeds the threshold statistics, so the missed curve can be
  drawn.
- **Training platform: real-time preview of all augmentation operators**: ticking, probability
  or parameter changes re-render the preview, and the preview notes which operators took effect.
- **Training platform: split donut chart follows parameters**: redrawn live from the train / val
  ratios, with counts computed by the same rule as the split implementation.
- **Engineering: data contract tests** `tests/test_data_contracts.py` (labelme → internal
  annotation → YOLO row round-trip, flowchart port schema rejection semantics);
  `pyproject.toml` project metadata; CI unit-test coverage extended with the tests.

### Changed

- IOU default is 0.2 platform-wide (testing sliders, project review page, auto annotation,
  threshold flow template and flow node defaults).
- UI text trims: parenthetical explanations moved into tooltips and the user manual.
- Project review page's left column is 520px; the per-class metrics table no longer stretches
  its last column and scrolls horizontally per pixel.

### Fixed

- The waiting banner did not appear when reopening the training platform and clicking a project
  card (forced synchronous repaint + minimum visible duration).
- Thumbnails went blank after filtering or switching labels in the data grid (cached icons are
  re-applied).
- The AP@50 column of the per-class metrics table stretched abnormally after restoring a
  maximized window, and the horizontal scrollbar was hard to drag.
- The same blank-thumbnail rendering issue in the project review page's data grid.

### Tests

- `python -m unittest discover -s tests -p "test_*.py"`: **170 tests passed** (test_v07_* 126 +
  engine purity 2 + test_v071_fixes 30 + data contracts 12; two legacy-expectation cases were
  updated with 0.7.1).
- `python -m compileall -q xccv labelme tests tools`: passed.

## [0.7.0-community] - 2026-11-13

> Feature release synchronizing V0.7.0. The community edition covers annotation / training /
> testing / flowchart (AI + common operators) / defect sample synthesis.

### Added

- **Training platform: unsupervised anomaly detection (PatchCore-lite)**: new TaskType.ANOMALY
  and the PatchCore model; builds a feature memory bank from OK/good images and outputs an
  anomaly heatmap, connected-component boxes and an image-level score; supports image-level
  AUROC/AP and the OK false-alarm rate; `best.pt` loads directly in the testing platform.
- **Training platform: OCR (CRNN + CTC)**: new TaskType.OCR and the CRNN model; labelme
  rectangle labels carry the text content; training produces the charset and weights, the
  testing result list shows the recognized text, and unified JSON detections gain a `text` key.
- **Training platform: per-class metrics table**: class, GT, detections, TP/FP/FN, precision,
  recall and AP@50 on the training page for completed and historical runs.
- **Training platform: data grid**: a thumbnail wall with background scanning, lazy loading and
  an LRU cache; filter by label / OK / unlabeled / ignore regions.
- **Training platform: split donut chart, loss diagnosis, post-resize small-instance check**.
- **Training platform: grayscale training, deterministic runs, P2 small-object head,
  negative-sample training**.
- **Training platform: run_manifest.json**: environment fingerprint, data fingerprint, full
  parameter snapshot and product paths.
- **Testing platform: Standard / Project Review dual pages**: the review page batch-infers the
  training set for a project + run and shows Correct / Missed / Over-kill / Unevaluated
  thumbnails; after one inference, threshold changes only re-group with zero re-inference.
- **Testing platform: six-dimension threshold panel**: confidence / area / short side / long
  side / foreground ratio / gray difference, stacked histogram with draggable lines and live
  P/R/OK false alarms; one-click generation of a threshold flow template.
- **Testing platform: review and one-click reflow**: four persistent states
  (normal / missed / over-kill / doubtful); selected results reflow into the dataset's
  "to-annotate" folder for continued labeling.
- **Testing platform: model A/B comparison**: the second model re-runs in the background and
  each image is marked A better / B better / Equal / Unevaluated.
- **Testing platform: inference statistics**: first-image warm-up, min / p50 / avg / max
  latency, VRAM watermark and a suspected GPU-throttling hint.
- **Testing platform: OK image presentation and statistics**: OK negative-sample ratio,
  false detections per image during training, and the annotation platform's [OK] badge and
  "mark this folder as OK/good-part".
- **Annotation platform: quality tips and AI review of suspected missed labels**: the help menu
  gains quality tips and a detection-model review that lets you accept each AI-detected but
  unlabeled region as a rectangle.
- **Annotation platform: AI waiting banner**: a visible top banner while a model loads or
  infers; failures unlock the UI for retry.
- **Flowchart: 3 detection-filter operators**: short/long side, foreground ratio and gray
  difference filters, bringing the community operator count from 36 to 39; plus a new
  "detection → crop → classification" cascade template (3 → 4 templates).
- **Flowchart: image-pick fallback before running**: if no image is selected, a picker opens
  instead of loading the model first and only then discovering the missing selection.
- **Engineering: 0.7 regression tests shipped with the package**: 128 tests under `tests/`,
  reproducible with a single command.

### Changed

- Version bumped to `0.7.0-community`.
- Data preparation supports independent negative-sample splits and approximate filtering of
  `__ignore__` regions; YOLO training/validation uses letterbox geometry consistently.
- Project configuration gains `use_negatives` / `p2_head` / `color_mode` / `deterministic`
  fields; old projects pick up the defaults automatically.
- **Docs**: README feature table, operator count and quick start updated for 0.7.0.

### Fixed

- Segmentation validation on OK negative images lost a whole batch to an empty-tensor index
  error (now isolated per image and coordinates restored by the validator).
- The annotation platform's `_ai_loading` flag stuck after an AI model load failure, making
  later clicks ineffective.
- Threshold-line out-of-range dragging, leftover review cache and crowded Standard-page entries
  found during 0.7 interface testing.

### Tests

- `python -m unittest discover -s tests -p "test_*.py"`: 128 tests passed (30.3s).
- `python -m compileall -q xccv labelme`: passed.
- Offscreen UI smoke tests: training platform (5 task types), testing platform (dual pages /
  review page), flowchart page, threshold panel and data grid all instantiate.
- Real-machine UI acceptance: workbench → training task dropdown (anomaly / OCR) → testing
  Standard / Project Review switch → annotation [OK] / help menu → flowchart editing, all
  passed.

## [0.6.2-community] - 2026-11-12

### Fixed

- `run_*.bat` launcher scripts are now **pure ASCII**, eliminating mojibake in start-up errors
  caused by Windows code-page differences; the Chinese diagnosis moved to `tools/env_check.py`.

### Added

- Interpreter hint file `python_path.txt` (one full path per line; gitignored, may differ per
  machine); the launcher candidate order was extended and each candidate is probed
  (`XCCV_PY` → `python_path.txt` → PATH `python` → `py -3` → a venv under a custom directory → local venv/.venv).
- Environment diagnosis script `tools/env_check.py`: prints the usability and failure reason of
  each candidate interpreter.
- Appendix `docs/XCcv社区版_项目简介.docx` and workbench screenshot `docs/images/main.png`.

## [0.6.1-community] - 2026-11-11

First open-source release (published after a pre-release review).

### Added

- Annotation platform: integrated labelme 5.8.1 (vendored, with local modifications, see
  `labelme/MODIFICATIONS.md`), rectangle/polygon annotation, autosave, class management;
  AI-assisted annotation (S smart polygon / B brush / L single-image smart annotation /
  folder batch pre-annotation, based on SAM / EfficientSAM; weights not distributed).
- Training platform: project-based management; 10 built-in models for classification /
  detection / instance segmentation; quick config and expert mode; industrial optimization
  modules (attention / DCNv2 / Focal-family losses); accelerations (AMP / TF32 / early stop);
  tiling training; live curves and data health check.
- Testing platform: single-image / batch inference, live threshold tuning, tiled inference for
  large images, result export (unified JSON / labelme / COCO).
- Flowchart module: 36 AI and common operators, web canvas orchestration (LiteGraph.js),
  `.xvap` packing, 3 templates.
- Defect sample synthesis: Poisson-fusion augmentation of defect samples (local FastAPI +
  embedded web, loopback only).
