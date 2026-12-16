# ONNX 检测插件示例（YOLOv8）

本目录给出一个无需改平台源码即可接入自定义 ONNX 检测模型的示例。

## 1. 导出 YOLOv8 ONNX（在引擎环境执行）

```bat
venv-engine\Scripts\pip install onnx
venv-engine\Scripts\yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=True
```

导出产物为 Ultralytics 标准 ONNX：单输入 `images`（`1×3×640×640`，RGB、0~1），
单输出形状 `[1, 4+类别数, 8400]`（xywh 输入帧像素 + 类别概率）。
若训练使用了灰度（`color_mode=gray`）或自定义归一化，请按实际训练口径修改
`plugin.json` 的 `input` 字段。

## 2. 安装插件

把 `best.onnx` 与本目录的 `plugin.json` 一起复制到：

```
platform_data/onnx_plugins/
  best.onnx
  plugin.json
```

并将 `plugin.json` 的 `classes` 改成模型实际类别名（顺序须与训练一致）。

也可以不做全局安装：把 `plugin.json` 改名为 `best.onnx.json` 放在
`best.onnx` 同目录作为 sidecar（此时可删除清单中的 `model` 字段）。

## 3. 使用

打开测试平台或部署服务，在权重选择框中选择 `best.onnx`，加载后模型信息显示
任务为检测、类别为清单中的名单；推理阈值 `conf`/`iou` 与内置检测模型同口径。

字段完整说明与支持的其他输出格式（`yolov5` / `end2end`）见
`docs/ONNX模型后端与插件规范.md`。
