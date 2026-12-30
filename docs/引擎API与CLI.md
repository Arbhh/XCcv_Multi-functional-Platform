# 引擎包与命令行使用说明（xccv-engine / xccv CLI）

> 适用形态：pip 安装（wheel）或源码树。桌面界面仍由发布包预编译壳承载；
> 本文档面向以库/命令行方式使用平台引擎能力（推理、训练、导出）的用户。
> 安装方式与产物说明见 README「pip / wheel 形态」一节；离线 wheelhouse 见 FAQ。

## 1. 单一发行包（xccv）

平台以**单一 wheel** 分发：`xccv-<版本>-py3-none-any.whl` = 算法引擎
（模型推理/训练/导出 API、数据集读写、指标、流程算子引擎）+ 各平台后端
（标注 / 训练 / 测试 / 部署服务 / 模型工具 / 流程图 / 缺陷合成），版本单源
`xccv/__init__.py`（构建时动态读取）。

- **基础依赖随包自动安装**（numpy / opencv / Pillow / PyYAML / natsort /
  psutil / requests / loguru，钉版与 requirements.txt 一致），装完即可
  `import xccv.engine`；
- **运行时权重不随包**——仍按「显式下载」口径放置（数据根 `weights/`，
  见下文安装态路径）；
- 可选依赖分组（extras）：`xccv[torch]` 为训练/深度推理栈（**不含
  torch/torchvision**——须按显卡选官方源先单独安装，见 README 版本矩阵口径）；
  `xccv[web]` 为推理服务与桥宿主（fastapi/uvicorn/websockets）；`xccv[dev]`
  为构建期工具链；
- `xccv` 与 `xccv-engine` 两个命令行入口都随包提供（后者面向引擎使用）。

```bash
pip install xccv-<版本>-py3-none-any.whl
```

## 2. 安装态路径（数据根）

pip 安装态的运行数据（日志、项目、权重、服务配置、`python_path.txt`）
全部落在**数据根**，不写入虚拟环境：

| 平台 | 默认数据根 |
|---|---|
| Windows | `%APPDATA%\XCcv` |
| Linux | `$XDG_DATA_HOME/xccv`（缺省 `~/.local/share/xccv`） |

用环境变量 `XCCV_HOME` 可显式指定（便于测试与容器部署）。权重目录 = 数据根
下 `weights/`：源码树的 `tools/download_weights.py` 下载清单与就绪状态口径
见 FAQ「权重与示例数据」；wheel 形态把权重文件放到 `<数据根>\weights\`
即可被引擎识别。`xccv doctor` 会打印当前安装形态、包目录、数据根与可写性。

## 3. 引擎公共 API（`xccv.engine`）

```python
import xccv.engine
from xccv.engine import (
    AUGMENT_OPS, Sample, Shape, TaskType,      # 数据集契约
    Prediction,                                # 推理结果纯数据契约
    create_model, list_models, load_model,     # 模型入口（惰性加载，导入零 torch）
    TrainConfig, TrainReporter,                # 训练配置与进度回调
)
```

导入 `xccv.engine` 本身不加载 PyTorch（模型 API 经惰性转发），可在无 torch
的进程（壳层/轻量服务）安全导入。

### 3.1 推理

```python
from xccv.engine import load_model
from xccv.engine.io_utils import imread_unicode

model = load_model("best.pt", device="auto")     # 自动识别模型家族
pred = model.predict(imread_unicode("sample.png"), conf=0.25, iou=0.2)
print(pred.boxes, pred.labels, pred.scores)      # Prediction 纯数据契约
```

`load_model` 支持 `.pt`（平台各家族自有格式）、`.onnx`（torch-free 后端）、
`.ovir`（OpenVINO 加速包）、`.engine`（TensorRT）。结果 JSON 的持久化契约
见 [result_schema.md](result_schema.md)。

### 3.2 训练（需 `xccv[torch]` 栈）

```python
from pathlib import Path
from xccv.engine import create_model, TrainConfig

cfg = TrainConfig(
    task="detection",
    dataset_dir=Path("D:/datasets/缺陷检测"),     # labelme 风格：图片 + 同名 .json 标注
    output_dir=Path("D:/runs/demo"),
    model_name="maskrcnn18",
    epochs=100, batch_size=8,
)
model = create_model(cfg.model_name, cfg.task, num_classes=3)
metrics = model.train(cfg)                        # 返回最终指标 dict；best.pt 落 output_dir
```

数据集口径与增强算子（`augment_ops` 键位）详见使用手册「模型训练」章节；
`AUGMENT_OPS` 即可用增强算子名集合。

### 3.3 导出

```python
from xccv.engine.model_export import export_ov_model, export_engine
from xccv.engine.onnx_runtime import export_onnx_model

export_onnx_model("best.pt", "best.onnx")                    # ONNX
export_ov_model("best.pt", "best.ovir")                      # OpenVINO 加速包
export_engine("best.onnx", "best.engine", imgsz=640)         # TensorRT（需本机 TRT）
```

## 4. 命令行

### 4.1 `xccv-engine`（引擎命令行，随包入口）

```bash
xccv-engine version
xccv-engine predict --model best.pt --image sample.png [--conf 0.25] [--iou 0.2]
                    [--device auto] [--out result.json]
xccv-engine eval --model best.pt --dataset <图片目录> [--conf 0.25] [--iou 0.2]
                 [--iou-thr 0.5] [--device auto] [--out eval.json]
xccv-engine export --src best.pt --dst best.onnx [--backend onnx|ov|trt]
                   [--imgsz 640 或 高x宽] [--half 1]
```

- `predict`：单图推理，打印结果 JSON（结构同 [result_schema.md](result_schema.md)），
  `--out` 落盘；
- `eval`：遍历目录图片（labelme 标注参与匹配统计），输出 match_stats 汇总；
- `export`：`imgsz` 接受 `640` 或 `高x宽`（如 `586x1920`）；`--half 0` 关闭
  FP16；`trt` 后端需要本机 TensorRT 运行库（可选加速器，不在 requirements）。

### 4.2 `xccv`（平台命令行，随包入口）

```bash
xccv version            # 打印版本
xccv doctor             # 环境体检（依赖/GPU/数据根/桌面壳就绪度）
xccv service --host 127.0.0.1 --port 8600     # 启动推理服务（等价 xccv.service.main）
xccv bridge --key main [--port N] [--state-file F] [--exit-on-stdin-eof]
                                              # 无头桥宿主（桌面壳内部使用）
xccv shell <平台键>     # 启动桌面壳（需发布包或源码构建的壳可执行文件）
```

`xccv service` 依赖 `xccv[web]`；systemd / NSSM 注册方式见使用手册「跨机部署」。

## 5. CI 产物与安装矩阵

- `wheels` job：`python tools/build_wheels.py` 构建 sdist + wheel
  （wheel 由 sdist 复构建以验证完整性），内容断言门
  （`tools/check_wheel_contents.py`）+ sha256 清单并上传产物；
- `install-smoke`：Windows + Linux 干净 venv 安装冒烟（含推理服务
  `/v1/health` 与 `xccv-engine` 命令行探针）；
- `installed-contract`：在安装产物上跑契约测试
  （`python -I tools/installed_contract.py`）；
- `offline-wheelhouse`：基础依赖 + web 范围离线 wheelhouse 安装冒烟
  （torch 等重依赖单列官方源，不入 wheelhouse）。
