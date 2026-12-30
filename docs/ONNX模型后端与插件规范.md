# ONNX 模型后端与插件规范

> 适用版本：V0.8.9 起（ONNX Runtime CPU 后端 + 通用 ONNX 检测模型插件）。
> 推理依赖 **onnxruntime**（`requirements.txt` 已包含）；加载 `.onnx`
> 不导入 torch，可在 CPU 工控机上直接运行。

## 一、分类模型（.onnx，CPU 后端）

### 1.1 加载条件

`.onnx` 分类模型必须携带模型元数据（以下两种方式任选其一，sidecar 优先并
可覆盖内嵌值）：

1. **内嵌元数据**：ONNX `metadata_props` 中加入 `xccv.*` 键；
2. **同名 sidecar**：模型同目录放置 `<模型文件名>.json`（例如
   `best.onnx` → `best.onnx.json`）。

| 键（内嵌带 `xccv.` 前缀 / sidecar 不带） | 必填 | 说明 |
|---|---|---|
| `kind` | 是 | 固定 `"classifier"` |
| `classes` | 是 | 类别名单，如 `["OK", "NG"]` |
| `image_size` | 动态输入时必填 | 预处理尺寸：整数（方形）或 `[高, 宽]`；与静态输入尺寸不一致会拒绝加载 |
| `color_mode` | 否 | `"color"`（默认）或 `"gray"`（推理前同训练口径转灰） |
| `scores` | 否 | 输出语义：`"logit"`（默认，执行 softmax）或 `"prob"`（已是概率） |
| `arch` | 否 | 来源模型名，仅展示用途 |

sidecar 示例（`best.onnx.json`）：

```json
{"kind": "classifier", "classes": ["OK", "NG"], "image_size": 64, "color_mode": "color"}
```

### 1.2 预处理与精度口径

- 输入：BGR → （灰度模型先转灰再复制 3 通道）→ RGB → PIL 双线性拉伸到
  `image_size` → `/255` → ImageNet 均值/方差归一化 → NCHW（模型输入为 NHWC
  时自动适配）；
- 输出：logits 经 softmax 得到各类概率，返回 `Prediction(labels, scores, probs)`；
- 与训练侧 `ClassifierModel.predict` 同口径，回归测试
  `tests/test_onnx_backend.py` 断言逐类概率最大偏差 ≤ 1e-4。

### 1.3 导出方式

**界面（推荐）**：模型工具 → 模型加速 → 导出目标选择「ONNX 模型（.onnx，CPU 通用，
需 onnxruntime）」，指定源权重后点击「导出 ONNX 模型」；产物默认写入源权重同目录同名
`.onnx`。该入口同时支持分类模型与 YOLO 检测模型（分割模型请使用 TensorRT / OpenVINO）。

**命令行**（项目虚拟环境，含 torch / onnx）：

```bat
venv\Scripts\python.exe -m xccv.engine.onnx_runtime --export best.pt --dst best.onnx
rem 分类专用兼容入口：--export-classifier best.pt --dst best.onnx
```

导出脚本会按源权重（`.pt`）的训练输入尺寸、类别名单与 `color_mode` 生成 ONNX 并写入
内嵌元数据；也支持在 Python 中调用
`xccv.engine.onnx_runtime.export_onnx_model(src, dst, imgsz=None)`（分类/检测统一入口）
或 `export_onnx_classifier(src, dst)`。

将生成的 `best.onnx` 放入测试平台/部署服务的权重选择框即可加载
（推理形态显示为 ONNX / CPU 后端）。无训练权重时，第三方导出的分类 ONNX
只需附带上述 sidecar 即可接入。

## 二、YOLO 检测模型（.onnx，CPU 后端，自描述元数据）

通过加速导出 UI 或 `export_onnx_model` 导出的 YOLO 检测 `.onnx` 会内嵌完整的自描述
元数据，加载时**无需**额外 sidecar 或插件清单：

- `xccv.kind = "detection"`、`xccv.classes`、`xccv.arch`、`xccv.color_mode`；
- `xccv.input`：与导出 `imgsz` 对齐的 `size`（从 ONNX 图输入实际尺寸读取）、
  `NCHW`、`rgb`（灰度训练为 `gray`）、`letterbox`、`/255`、`pad_value=114`；
- `xccv.output`：`yolov8` 输出格式、`box_scale=input`、`scores=prob`，默认
  `conf_threshold=0.25`、`iou_threshold=0.45`。

推理时预处理（letterbox 等比缩放 + 居中填充 + RGB + `/255`）、输出解码（`[1, 4+nc, N]`
或 `[1, N, 4+nc]` 的 `cx,cy,w,h,cls...`）与类内 NMS 和 `YoloModel.predict` 对齐，坐标
按预处理参数逆变换回原图。若模型同目录同时提供了插件清单或 sidecar，则清单优先。

## 三、通用 ONNX 检测模型插件

用户无需修改平台源码：把 `模型.onnx` 与插件清单 `*.json` 放进用户插件目录
`platform_data/onnx_plugins/` 即可被平台发现并作为检测模型加载。

### 3.1 清单字段（schema=1）

| 字段 | 必填 | 说明 |
|---|---|---|
| `schema` | 是 | 固定 `1` |
| `id` | 是 | 小写字母开头，仅小写字母/数字/下划线，2~41 位，全局唯一 |
| `name` | 否 | 显示名，缺省取 `id` |
| `task` | 否 | 目前仅支持 `"detection"` |
| `model` | 是* | 相对清单目录的 `.onnx` 路径（不得越出清单目录）；*使用 sidecar 时可省略 |
| `classes` | 是 | 非空类别名数组 |
| `input` | 否 | 预处理配置，见 2.2 |
| `output` | 是 | 解码配置，见 2.3 |

### 3.2 input（预处理）

| 键 | 默认 | 取值 |
|---|---|---|
| `size` | 必填 | `[高, 宽]` 或单个整数（方形）；须与模型静态输入尺寸一致 |
| `layout` | `"NCHW"` | `"NCHW"` / `"NHWC"` |
| `color` | `"rgb"` | `"rgb"` / `"bgr"` / `"gray"`（gray 在模型输入为 1 通道时单通道，否则复制 3 通道） |
| `resize` | `"letterbox"` | `"letterbox"`（等比缩放+居中填充）或 `"stretch"`（直接拉伸） |
| `scale` | `1/255` | 像素乘系数（大于 0） |
| `mean` / `std` | `[0,0,0]` / `[1,1,1]` | 各 1 或 3 个数字，按通道归一化 `(x*scale - mean) / std` |
| `pad_value` | `114` | letterbox 填充值（0~255） |

### 3.3 output（解码）

| 键 | 默认 | 取值 |
|---|---|---|
| `format` | 必填 | `"yolov8"` / `"yolov5"` / `"end2end"` |
| `conf_threshold` | `0.25` | 默认置信度阈值（调用方传入 `conf>0` 时以调用方为准） |
| `iou_threshold` | `0.45` | 默认 NMS 阈值（调用方传入 `iou>0` 时以调用方为准） |
| `box_scale` | `"input"` | 框坐标口径：`"input"`（输入帧像素）/ `"normalized"`（0~1，仅 end2end）/ `"image"`（已为原图坐标，仅 end2end） |
| `scores` | `"prob"` | 分数语义：`"prob"` 已处理，或 `"logit"` 时运行时做 sigmoid |
| `name` | 第一个输出 | 指定模型输出节点名 |

支持的输出布局：

- **yolov8**：`[1, 4+类别数, N]` 或 `[1, N, 4+类别数]`；每行 `cx, cy, w, h, cls0..`（输入帧像素），
  取最大类分数，按 `iou_threshold` 做类内 NMS；
- **yolov5**：`[1, N, 5+类别数]` 或 `[1, 5+类别数, N]`；每行 `cx, cy, w, h, obj, cls0..`，
  分数 `obj × 最大类分数`，类内 NMS；
- **end2end**：`[1, N, 6]`；每行 `x1, y1, x2, y2, score, class_id`，模型已内置 NMS，运行时不再抑制。

`yolov8/yolov5` 与 `end2end` 的输出框坐标均从输入帧按预处理参数逆变换回原图
并裁剪到图像边界（letterbox 自动扣减填充偏移）。

### 3.4 加载方式

1. 清单优先匹配：模型同目录 `<模型>.onnx.json` 且含 `output`/`kind=plugin`；
2. 内嵌元数据含 `xccv.kind="plugin"` 或 `xccv.plugin="<id>"`，按 `id` 在
   `platform_data/onnx_plugins/` 查找清单；
3. 内嵌元数据含完整自描述检测字段（`kind=detection` + `classes`/`input`/`output`）时
   直接按内嵌配置加载；
4. 否则按清单 `model` 字段解析出的绝对路径精确匹配当前 `.onnx` 文件。

加载后在测试平台/部署服务中的表现与内置检测模型一致（任务检测、`conf`/`iou`
阈值、批量、复盘、分块推理 guard、结果 JSON 等均复用既有链路）。

### 3.5 示例

完整示例见 `docs/examples/onnx_plugin/`（`plugin.json` + `README.md`）：
将 Ultralytics 导出的 `best.onnx` 与 `plugin.json` 一起放入
`platform_data/onnx_plugins/`，在测试平台选择 `best.onnx` 即可加载。

## 四、常见错误

| 现象 | 处理 |
|---|---|
| 加载 `.onnx` 提示 onnxruntime 未安装 | 在当前环境安装 onnxruntime（`pip install onnxruntime`，`requirements.txt` 已包含） |
| 无法识别 `.onnx` 模型 | 分类模型补内嵌元数据或 `<模型>.onnx.json`；检测模型补 sidecar、插件清单或使用加速导出生成自描述 `.onnx` |
| 插件 `input.size` 与模型输入尺寸不一致 | 对齐导出时的 `imgsz` 与清单 `input.size`（或 `[高, 宽]`） |
| yolov8/yolov5 输出形状与类别数不匹配 | 核对 `classes` 数量与模型实际输出通道数 |
| 插件清单被跳过 | 查看运行日志中的 `ONNX plugin manifest skipped` 原因 |
| Linux 上想用 ONNX Runtime GPU | `requirements.txt` 默认装的是 CPU 包（`onnxruntime`）；GPU 推理可改用 `onnxruntime-gpu`（与本机 CUDA/cuDNN 版本匹配）或明确使用 CPU 执行提供器，二者不要同时安装 |
