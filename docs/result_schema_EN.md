# XCcv Unified Detection Result JSON Contract (schema_version = 1)

> Scope: testing-platform batch, flow-platform batch, deploy-platform inference
> service (HTTP API) — JSON from all three chains is produced by the single
> implementation in `xccv/engine/result_json.py`, **fully uniform in format**.
> Consumers: C# host software (Newtonsoft.Json / System.Web.Extensions direct read).
> Evolution rule: **append-only** — new fields may only be added; existing field
> semantics never change; v1 fields remain compatible forever.

## 1. File Form

- UTF-8, `ensure_ascii=False` (non-ASCII class names stay readable), indent 1;
- Keys are ASCII snake_case; values are plain JSON primitives
  (str/int/float/bool/null/array/object);
- One same-named `.json` per image (batch output mirrors the input relative
  directory); the HTTP response body follows this document's structure.

## 2. Top-level Structure

```json
{
 "schema_version": 1,
 "task": "detection",
 "source":  {"file": "spot.png", "path": "E:\\...\\spot.png",
             "width": 531, "height": 230},
 "model":   {"file": "best.pt", "name": "spot-seg"},
 "inference": {"conf": 0.25, "iou": 0.45,
               "flow_applied": true, "flow_removed": 1,
               "count_check": "OK", "flow_name": "", "timestamp": "2026-09-19 15:12:03"},
 "detections": [ {...}, ... ],
 "classifications": [ {...}, ... ],
 "geometries":   [ {...}, ... ],
 "measurements": [ {...}, ... ],
 "verdict": {"passed": true, "source": "count_check", "detail": "count check OK"},
 "error": null
}
```

| Field | Type | Description |
|---|---|---|
| schema_version | int | Always 1 (consumer-side validation) |
| task | str | `"detection"` / `"segmentation"` / `"classification"` / `"flow"` (legacy flow) / `"anomaly"` (unsupervised anomaly detection, V0.7+) / `"ocr"` (character recognition, V0.7+) |
| source.file | str | Image file name (HTTP upload names RFC2047-decoded) |
| source.path | str | Local path (empty string in service upload mode; server temp path in flow mode) |
| source.width/height | int/null | Image pixel size |
| model.file | str | Weight file name; always empty in flow mode |
| model.name | str | Business alias (set in deploy-platform model loading); always empty in flow mode |
| inference.conf / iou | float/null | Inference parameters echoed back |
| inference.flow_applied | bool | Whether detection filtering was applied |
| inference.flow_removed | int | Number of detections removed by filtering |
| inference.count_check | str/null | `"OK"` / `"NG"` (legacy count-check result) |
| inference.flow_name | str | Flow file name (only task=flow) |
| inference.timestamp | str | Local time `YYYY-MM-DD HH:MM:SS` |
| error | str/null | Per-image failure reason; null when normal |

## 3. detections Array (detection / segmentation)

```json
{"label": "defect", "label_id": 0, "score": 0.9312,
 "bbox": [101.5, 88.0, 190.25, 176.75], "bbox_area": 7792,
 "mask_area": 5120}
```

| Field | Description |
|---|---|
| label / label_id | Class name (index into the class table; when no class table exists label is the index as a string) |
| score | Confidence, 4 decimal places |
| bbox | `[x1, y1, x2, y2]` pixels, 2 decimal places |
| bbox_area | Bounding-box area (px², integer) |
| mask_area | Segmentation mask area; segmentation tasks only |
| text | Recognized text; **OCR tasks only** (V0.7+, exposed per box in `task="ocr"` detections) |

## 4. classifications Array (classification tasks)

`[{"label": "NG", "label_id": 1, "score": 0.9312}]` — Top-5 by descending score;
detection/segmentation tasks keep an empty array (always present, zero
branching for consumers).

## 5. geometries / measurements (task=flow only)

```json
"geometries":   [{"kind": "circle", "data": [99.51, 166.50, 12.95],
                  "subpixel": true}],
"measurements": [{"values": [88.7, 175.4], "unit": "px", "passed": true}]
```

- `geometries.kind`: `point`(N×2) / `line`(2×2) / `circle`(3: cx,cy,r) /
  `polygon`(N×2) / `rotated_rect`(5: cx,cy,w,h,angle);
- `subpixel` is output only when true (noise suppression by default);
- `measurements`: either value or values, `unit` output only when not px,
  `passed` may be null;
- Empty shell entries (no data / no value+values) are dropped entirely;
  NaN/None are never emitted.

## 6. verdict (added v0.5; **key always present**; null = no verdict)

```json
"verdict": {"passed": true, "source": "count_check", "detail": "count check OK"}
```

| Field | Description |
|---|---|
| passed | bool: overall verdict (multiple verdicts combine with AND — any NG fails) |
| source | `"count_check"` (count-check node / legacy detection flow) or `"logic"` (numeric compare / result merge) |
| detail | Human-readable explanation (lists failing nodes) |

Verdict sources: (1) AI detection + detection flow → auto-mapped from
`inference.count_check`; (2) legacy flows → scanned bool passed outputs of all
successful nodes (filter_count_check / compare_value / result_merge).
**With no verdict node, verdict is null** (not an error).

## 7. C# Consumer Example (.NET Framework 4.5+, no third-party dependency)

```csharp
using System.Web.Script.Serialization;   // reference System.Web.Extensions.dll
var ser = new JavaScriptSerializer();
dynamic r = ser.Deserialize<Dictionary<string, object>>(File.ReadAllText(jsonPath));
Console.WriteLine(r["schema_version"]);
var verdict = r["verdict"] as Dictionary<string, object>;   // may be null
bool ok = verdict != null && (bool)verdict["passed"];
foreach (Dictionary<string, object> det in (r["detections"] as IEnumerable
                                            ?? new object[0]))
    Console.WriteLine(det["label"] + " " + det["score"] + " " + det["bbox"]);
```

Or use the bundled `XCcv.Vision.Sdk.cs` from the deploy platform directly
(XCcvClient handles parsing and exception mapping; demo at
platform_data/csharp_demo/XCcvCSharpDemo.exe).

## 8. HTTP API (deploy-platform inference service, 127.0.0.1:8600; response body = this structure)

| Endpoint | Method | Description |
|---|---|---|
| /v1/health | GET | No key; liveness probe |
| /v1/models/load | POST | Load plaintext .pt/.engine artifacts (model stays resident; weight files are never returned) |
| /v1/models/unload · /status | POST/GET | Unload / loaded list |
| /v1/infer/image · /infer/batch | POST | multipart images → unified JSON |
| /v1/flow/run | POST | multipart flow(.json/.xvap)+image → flow JSON (with verdict) |
| /v1/render/overlay | POST | inference + overlay → PNG bytes |
| /docs · /openapi.json | GET | Interactive docs / contract export (while the service runs) |

Auth: everything except health requires the `X-XCcv-Key` header (key shown on
the deploy-platform page).
Errors are uniform `{"code", "message", "detail"}` (hint field added in
0.8.8 for known codes; additive and backward compatible).

## 9. V0.6 Addendum (2026-11-03, append-only — all fields and semantics above unchanged)

This section only documents **value provenance** that V0.6 flow operators add
to existing fields; no JSON field is added or modified.

1. **`detections[].label` may be renamed by the flow "relabel" operator
   (relabel_map)**: label carries the new name; `label_id` points into the
   extended class table — original indices and names are unchanged, new names
   append at the table end (other branches of the same model are unaffected).
   Original names remain internal to the flow (never in JSON).
2. **Cascade flows (detection → crop by detection → segmentation; template
   `tmpl_cascade_det_seg`)**: `source.width/height` come from the image fed to
   the "save result" image port (the crop in the template); bbox/mask
   coordinates in that JSON are **relative to the crop**. The crop's position
   in the original image is given by the in-flow image meta
   `roi_rect=[x1,y1,x2,y2]` (use it to map coordinates back).
3. **`inference.flow_removed`** semantics unchanged (count removed by
   filtering). Filtered-out detections can continue inside the flow through
   the new `removed` output ports of the filter operators (e.g. another
   "save result" node exporting them separately); by default they do not
   enter the JSON.
4. **Region filter parameters** (mask / keep regions) add the shape syntaxes
   `rect:` / `circle:cx,cy,r` / `polygon:x1,y1,…` (no prefix = legacy
   rectangle syntax, zero-change compatible); they affect filtering results
   only, never the JSON structure.
5. **New on-disk forms (not this JSON)**:
   - "Save table" (csv_sink): CSV in utf-8-sig (Excel opens Chinese safely);
     optional columns
     `source,time,index,label,label_id,score,x1,y1,x2,y2,bbox_area,mask_area,value,unit,passed`,
     column semantics same source as detections/measurements above; appending
     with a mismatched header backs the old file up as `*.bak_<timestamp>.csv`
     and rebuilds.
   - "Save image" (image_sink): `<source-image><suffix>.png|jpg|bmp`, overlay
     mode draws detection masks.
   - "Crop by detection" / "grid tiling" with an output directory:
     `<prefix>_<source-image>_<index>.png` /
     `<prefix>_<source-image>_r<row>c<col>.png`.

## 10. V0.8.3 Extension Addendum (2026-11-27, append-only — all fields and semantics above unchanged)

1. **`image_score` (top-level key, only `task="anomaly"`)**: image-level
   anomaly score (float, `probs[0]`; falls back to the max detection score
   when probs are absent). Its semantics are interpreted by the model
   metadata `score_semantics` (e.g. SubspaceAD: "higher score = more
   anomalous, z-calibrated on the OK distribution") — consumers must not
   assume a value range; thresholds follow the model metadata and the
   threshold panel. Other tasks never emit the key; existing consumers are
   compatible without any branching.
2. **`inference.conf` semantics for anomaly detection**: the conf passed to
   `model.predict` and the image-score threshold convert inversely via
   `z = 1/conf − 1` (the testing threshold panel already shows score values
   directly per score semantics); conf in the JSON remains the raw inference
   parameter echo, unchanged.
