# Security Policy

## Supported Versions

| Version | Support Status |
|---|---|
| 0.9.x | ✅ Supported |
| 0.8.x | ⚠️ Security fixes only |
| 0.7.x and earlier | ❌ End of support |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities in public issues. Contact the maintainers privately via:

- GitHub Security Advisories (recommended: repository Security tab → Report a vulnerability)
- Email: [arbhh0@163.com](mailto:arbhh0@163.com)

We will respond as soon as possible after receiving a report. Thank you for responsible disclosure.

## Design Boundary Notes

- This project is an **offline desktop application**: the embedded web service of the defect-synthesis tool listens on `127.0.0.1` loopback only; the inference service also listens on loopback by default — cross-machine deployment requires explicitly switching the listen address in the deploy platform and confirming the path allow-list;
- **Inference service security boundary**: all business endpoints require an API key (`X-XCcv-Key` header; `/v1/health` is the only exception for monitoring probes), including `/v1/admin/shutdown` (the service cannot be shut down without the key); no endpoint ever returns weight bytes; the model-path allow-list is mandatory when listening on non-loopback; the concurrency admission gate (semaphore) rejects beyond the limit with 429 — no unbounded queuing;
- **Upload guardrails**: the inference service limits per-request batch size (`max_batch`, default 32, exceeded → 400), request body size (`max_upload_mb`, default 100 MB, exceeded → 413) and per-image pixels (`max_pixels`, default 50M, exceeded → 413); all adjustable via `platform_data/service/config.json`;
- **Defect-synthesis directory boundary**: batch-job background and output directories are restricted to `platform_data` (default root) and explicitly registered authorized directories (`platform_data/defectgen/allowed_dirs.json`, registered from the UI after user confirmation); out-of-boundary requests get 400;
- **Weight trust boundary (closed in 0.8.6)**: models / flows / operator packages are treated as **untrusted input**. Loading is tiered:
  1. **Native format (`format=="xccv-*"`)**: loaded via `xccv/engine/ckpt_safe.py` (`torch.load(weights_only=True)` + numpy allow-list) — pure data deserialization, no arbitrary code execution; legacy pruning artifacts (embedded whole-network objects) are rejected with re-prune guidance;
  2. **Pruning artifact v2**: structure description + `state_dict` (no pickle object surface); the network is rebuilt from state_dict shapes at load time;
  3. **Ultralytics weights (upstream format, whole-network objects)**: cannot be loaded with `weights_only` — restricted to two entry points only: **locally trained artifacts** and **explicitly chosen local files** (training slim-save, YOLO load points); cross-machine deployment goes through the model-path allow-list (`model_dirs`) — weights from external sources cannot enter without the allow-list;
  4. **Official weights auto-downloaded at runtime** (SAM/DINO/torchvision): entries carry official SHA-256 fingerprints, strongly verified after download (deleted and re-downloaded on mismatch); entries without fingerprints never use accelerated mirrors, official domains only (see the `tools/check_weight_hashes.py` CI gate).
  **Poisoning risk statement**: a pickle weight = "loading executes code". The platform has converged all native formats to the weights_only surface, but the ultralytics upstream format is still pickle — do not load `.pt/.pth` files of unknown origin; for deployments serving external callers, keep **locally trained or officially obtained** weights in the allow-listed directories;
- **Reverse-proxy trust chain (closed in 0.8.6)**: the service decides visibility (sanitization, `?api_key=` bypass, health tiers) by the "actual client". For same-host nginx deployments, only proxies declared in `trusted_proxies` (default `["127.0.0.1/32", "::1/128"]` in `config.json`) are trusted for `X-Forwarded-For` — forged XFF from untrusted sources does not change the decision, and remote traffic will not be mistaken for local; complete the list if the proxy is unconfigured or outside `trusted_proxies`. **Deployment precondition**: the reverse proxy must append the real peer IP (e.g. nginx `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;`); if it merely passes through a client-supplied XFF without appending, a remote client can forge `X-Forwarded-For: 127.0.0.1` and be treated as loopback (the API key is still required, but health detail leaks and the `?api_key=` channel opens). Flow result `source.path` is echoed only to actual loopback clients or when `debug_paths: true`; it is always emptied for remote callers;
- **Path sanitization (closed in 0.8.6)**: `/v1/models/status` and `/v1/flows/status` return file names only; error responses are stripped of server-internal paths via `sanitize_error` for non-loopback clients (loopback keeps the original text for troubleshooting);
- The flow "custom operator" feature executes user-written scripts locally (including `exec`). It targets local users and is guarded by an AST allow-list (see `xccv/engine/flow/custom_ops.py`); do not run untrusted flow JSONs.
  **Injection surface (0.8.6 review)**: the script environment injects `np / cv2 / math` and the four type constructors `ImageData / Geometry / MeasureResult / NumberVal` — the minimal sufficient set for image processing; the import allow-list covers the same four modules plus `statistics`.
  **This is a controlled environment against accidental misuse, not a security sandbox against malicious code** — load operator files (`.op.json` / `.xcvop`) only from locally created or trusted definitions;
- Model weights are not distributed with the repository — obtain them from official channels and beware of weight files from unknown sources.
