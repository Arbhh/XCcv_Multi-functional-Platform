# XC视觉多功能平台（XCcv Multi-functional Platform）

[![CI](https://github.com/Arbhh/XCcv_Multi-functional-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Arbhh/XCcv_Multi-functional-Platform/actions/workflows/ci.yml)

中文 | [English](README_EN.md)

**XCcv Multi-functional Platform** — an offline desktop deep-learning vision
platform for industrial scenarios, fully open source. It covers the complete
**data annotation → model training → testing/evaluation → deployment inference
service** pipeline, plus **model tools** (structured pruning / TensorRT
acceleration), **visual flow orchestration** (59 built-in operators) and
**defect sample synthesis**. Everything runs locally — data never leaves your
intranet. The UI supports **Chinese / English** one-click switching in the
main-window Settings. See [README_EN.md](README_EN.md) for the full English
documentation; guides: [Quick start](docs/quickstart_EN.md) ·
[Usage](docs/使用文档_EN.md) · [Result JSON contract](docs/result_schema_EN.md) ·
[Security policy](SECURITY_EN.md)。

XCcv 是一个面向工业视觉场景的**离线桌面端**多功能深度学习视觉平台，全量开源。
覆盖 **数据标注 → 模型训练 → 测试评估 → 部署推理服务** 全流程，并附 **模型工具**
（结构化剪枝 / TensorRT / OpenVINO / ONNX 加速导出）、**流程图编排**（59 个内置算子）
与 **缺陷样本合成** 工具。从数据、权重到产线服务都在桌面 UI 里完成，本地运行，数据不出内网。
界面支持**中文 / English 切换**，在主界面「设置」中切换后全平台生效。

![XCcv 主界面（AI 平台）](docs/images/main.png)

> 主界面：标注 → 训练 → 测试 → 部署 四步完成模型落地；左侧导航进入传统平台、
> 流程图与部署平台，卡片含模型工具与推理服务状态胶囊。

## 功能总览

| 模块 | 能力 |
|---|---|
| 标注平台 | **独立 Web 标注工作台**（左可收缩数据集树 / 中 Canvas 画布 / 右可增删卡片控制台）：矩形 / 多边形 / 圆 / 直线 / 点绘制与顶点编辑、撤销栈 ≥100、类别管理、自动保存（labelme JSON 兼容）；**AI 智能标注**（S 键 SAM 正负点智能多边形、B 键画笔塑形、L 键单张智能标注、目录批量预标注）；OK/良品目录徽标、标注质量要点、AI 复核疑似漏标 |
| 训练平台 | 项目制管理；**五类任务 14 种内置模型**（分类 / 检测 / 分割 / 无监督与少样本异常检测 PatchCore、CIF、SubspaceAD / OCR CRNN，含 ResNet / MobileNetV3 / YOLO11 / Faster R-CNN / Mask R-CNN）；快速配置与专家模式双轨参数；工业优化（CBAM/ECA、DCNv2、Focal 系损失等）；训练加速（冻结骨干、AMP、TF32、早停、灰度、确定性复现）；P2 小目标头、负样本训练、切图训练；逐类指标表、数据网格、划分环形图随参数实时重绘、图像增强全算子实时预览、Loss 判读、run_manifest、数据体检、多训练对比 |
| 测试平台 | 单图 / 批量推理；置信度与 IOU 阈值实时调节；类别筛选；4K 大图分块推理；结果导出为统一 JSON / labelme / COCO；**标准 / 项目复盘双页**（自动对训练集批量；复盘页**已评估 / 未评估解耦**——已评估按 正确 / 漏检 / 过检 三组，未评估生产图按 OK / NG 两组）、维度阈值拖线与键入（置信度/面积/短边/长边/灰度差，扫描曲线给出阈值处各分组的图数、与右侧分组同口径，切换范围曲线随之换口径）、复判回流、模型 A/B 比对（比对结果缓存复用 + 总体优劣比例条）、推理耗时/显存统计；分数语义随模型声明（置信度 / 分类概率 / 图像分数 z） |
| 部署平台 | **HTTP 推理服务**（FastAPI）：模型/流程加载为常驻 API、单帧与批量推理、叠加图渲染、WebSocket 二进制流推理、耗时分段打点（`X-XCcv-Timing` 响应头）；API Key 认证、并发准入、模型路径白名单、自托管离线 Swagger 文档；**模型加载**窗口与 **C# 测试** Demo（`service/csharp` 单文件 SDK + WinForms 演示，系统 csc 直接编译）；一键一致性自检（本地推理 vs 服务推理逐框比对） |
| 模型工具 | **结构化通道剪枝**（Torch-Pruning DepGraph；训练前预剪枝供迁移学习 / 训练后剪枝，独立子进程 + 内存水位看门狗 + 紧急终止）；**TensorRT 引擎导出**（YOLO 走 ultralytics 原生路径；分类走内存 ONNX→TRT；Mask R-CNN 特征段加速，跨显卡算力预检与友好降级）；**OpenVINO 模型导出**（.ovir，CPU 即可导出与推理，与 TensorRT 档同构：分类 / YOLO / Mask R-CNN 特征段加速）；**ONNX 模型导出**（.onnx，CPU 即可导出，分类与 YOLO 检测模型内嵌自描述元数据，加载无需额外插件） |
| 流程图 | 与 AI 平台同级的独立模块：内置 **59 个 AI 与通用算子**（模型推理 / 传统视觉算子：斑点分析、模板匹配、找线找圆、测量定位 / 检出过滤 / 裁图与合并 / 逻辑判定 / 外部算子插件后端 / 输出）；Web 画布拖拽编排，节点库分「AI 算子 / 传统算子」；支持运行预览、保存 JSON、打包 / 解包 `.xvap`、批量运行；附 9 个模板（AI 过滤、级联裁图合并、检测→分割级联、模板匹配预筛等） |
| 缺陷样本合成 | 把缺陷贴图以泊松融合自然合成到良品图上，扩充稀缺缺陷样本（独立进程，内嵌 Web 界面） |
| 界面语言 | **中文 / English 一键切换**：主界面「设置」对话框切换后全平台自动生效；常驻界面文案与高频消息同步翻译（详见 [README_EN](README_EN.md)） |

> 流程图模块支持 AI 与传统视觉算子的可视化编排（68 个节点 / 9 个模板），覆盖模型推理、
> 传统视觉定位测量、检出过滤、裁图合并、逻辑判定与结果输出等常用产线链路。
> 口径注释：**59 = 注册算子数，68 = 画布节点数（含容器/输出节点）**——两口径并存且
> 固定对账（59+9=68 的差值为容器与输出类节点），`tools/doc_reconcile.py` 每轮核对三数字。

## 环境要求

- Windows 10 / 11（x64）
- Python 3.11（建议使用独立虚拟环境）
- GPU：可选。NVIDIA 显卡可明显加快训练与推理；CPU 也能运行（建议配合小模型）
- 磁盘：依赖（PyTorch 等）约需 6~8 GB 空间
- 可选：TensorRT 运行库（`.engine` 导出/加载需要）。导出在**引擎环境**执行，须装进该环境：
  `venv-engine\Scripts\pip install tensorrt`（与本机 CUDA 大版本匹配），或设置环境变量
  `TENSORRT_DIR` 指向含 `nvinfer_10.dll` 的目录
- OpenVINO 推理库（`.ovir` 加速模型，CPU 即可导出与推理）：引擎环境默认随装（导出与
  加载均可用）；界面环境直接加载 `.ovir` 另需 `pip install openvino==2026.5.1`

## 安装

**一键安装（推荐）**：双击根目录 `install.bat`——自动探测 GPU 与驱动、
选择 torch 安装源、创建**双虚拟环境**（`venv-shell` UI 壳层零 ML +
`venv-engine` 引擎环境含 torch 全家）、安装依赖并写入
`python_path.txt` / `python_engine_path.txt`，随后**检查 Node.js 并构建
Web 前端**（`pnpm install --frozen-lockfile` + `pnpm build` → `xccv/webapp/dist`；
主界面/训练/测试/模型工具等 Web 平台没有该产物会在启动时直接失败），
最后运行环境体检给出双语结论；失败分支（无 GPU / 无网 / 代理 / 权限 /
缺 Node）有中文指引。

> **前端前置**：源码克隆版需 Node.js >=18（`.nvmrc=24`）与 pnpm 10.34.9；
> `install.bat` 会自动执行 `corepack prepare pnpm@10.34.9 --activate` 兜底。
> 发行包若已自带 `xccv/webapp/dist`，可在无 Node 机器上运行
> `python tools\setup_env.py --engine-dir venv-engine --skip-web`。

**手动安装**（等价步骤）：

```bat
:: 1) 壳层虚拟环境（Python 3.11；UI 壳层组零 ML——训练/推理/SAM 全部
::    经 jobs 子进程运行于引擎环境，壳层进程不装 torch）
python -m venv venv-shell
venv-shell\Scripts\activate
pip install -r requirements.txt

:: 2) 引擎虚拟环境（torch 全家 + 引擎依赖组；版本矩阵 torch==2.7.1 +
::    torchvision==0.22.1，与 CI 一致；本地按显卡选源，示例为 CUDA 12.8；
::    ultralytics 8.4.7 约束 torch<2.10，请勿安装 torch 2.10 及以上。
::    +cu128 本地段把变体钉死——pip 配置了 extra-index（镜像站等）时
::    避免按字典序误选 +cpu 变体）
python -m venv venv-engine
venv-engine\Scripts\activate
pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" -c constraints.txt --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-engine.txt

:: 3) 写解释器指针（启动器与 jobs 任务子进程按此解析双环境）
python -c "import pathlib; pathlib.Path('python_path.txt').write_text(str(pathlib.Path('venv-shell/Scripts/python.exe').resolve())+'\n', encoding='utf-8')"
python -c "import pathlib; pathlib.Path('python_engine_path.txt').write_text(str(pathlib.Path('venv-engine/Scripts/python.exe').resolve())+'\n', encoding='utf-8')"

:: 4) 构建 Web 前端（Node >=18；产物 xccv/webapp/dist 为 Web 平台启动前置）
cd xccv\webapp
corepack prepare pnpm@10.34.9 --activate
pnpm install --frozen-lockfile
pnpm build
cd ..\..

:: 5) 环境体检（可选）
python tools\env_check.py
```

> **torch 源与版本矩阵口径**：版本固定为 torch==2.7.1 + torchvision==0.22.1
> （torch 2.9.1 线实测 Windows DataLoader 内存泄漏与训练减速回归，回退固化，
> 升级待上游修复后重评），单一真相源 `tools/versions.json`。本地按显卡选源——较新的 NVIDIA 驱动/
> RTX 50 系用 `cu128`，较旧驱动可退 `cu126`；**CI 用 CPU 源**
> （`--index-url https://download.pytorch.org/whl/cpu`），无 NVIDIA 显卡的
> 机器同样用 CPU 源。GPU/本地源按 wheel 本地版本段钉死（`+cu128` 等），
> 避免镜像 extra-index 干扰下解析器按字典序选错变体。五处口径
> （versions.json / requirements-engine.txt 注释 / constraints.txt / ci.yml /
> README 中英）由 `tools/doc_reconcile.py` 依赖对账保障一致。

## 快速开始

> **启动环境（重要）**：主界面、流程画布、缺陷样本合成都依赖 PyQtWebEngine。
> 根目录 `run_main.bat` 与 `install.bat` 为纯 ASCII 脚本，**不要求本目录存在 venv**，
> 按下列优先级逐个实测；
> 其余平台入口在 `scripts\`（自动回溯仓库根，从任何位置双击均可用）：
>
> 1. `XCCV_PY` 环境变量；
> 2. 本目录 `python_path.txt`（一行：指向 python.exe 的完整路径）；
> 3. PATH 中的 `python`；
> 4. `py` 启动器；
> 5. 本目录 `venv` / `.venv`。
>
> 全部不可用时输出英文指引，并调用 `tools\env_check.py` 打印中文诊断（列出每个候选
> 是否可用及失败原因）。推荐在目标机器上写一行 `python_path.txt`，例如：
> `<项目目录>\venv\Scripts\python.exe`（已加入 .gitignore）。
>
> **双 venv 拆分**：`install.bat` 已默认随装引擎环境（`venv-engine`，torch 全家
> + `requirements-engine.txt`）并写入 `python_engine_path.txt`——训练/剪枝/
> 加速导出等任务子进程（经 `app_paths.engine_python()` 解析）运行于引擎环境，
> UI 壳层进程无需装载 torch 全家。手动安装用
> `python tools\setup_env.py --engine-dir venv-engine --engine-only` 补建；
> 未创建时全部任务回退 `python_path.txt` 解释器（单环境模式）。

双击根目录 `run_main.bat`（或 `python -m xccv.app`）打开主界面，按卡片进入各平台：

1. **标注**：新建项目 → 导入图片 → 绘制矩形 / 多边形（可选按 S 使用 AI 智能多边形）；
2. **训练**：选择项目与模型（分类 / 检测 / 分割 / 异常检测 / OCR）→ 快速配置或专家模式 → 开始训练，实时查看曲线与逐类指标；
3. **测试**：加载项目最新模型（best.pt）→ 单图 / 批量推理 → 标准页看结果，或切「项目复盘」页：
   先「已评估」按 正确 / 漏检 / 过检 调阈值，再切「未评估」看生产图 OK / NG；支持复判回流与 A/B 比对；
4. **部署平台**：启动 HTTP 推理服务 → 加载模型/流程为常驻 API →
   单帧 / 批量 / WebSocket 推理；C# 测试卡片一键编译运行 WinForms Demo；
5. **流程图**：选择数据路径与流程 JSON →「运行流程」看单图结果，
   或「编辑流程」在画布中拖拽 AI / 传统算子编排，支持打包为 `.xvap` 与批量运行；
6. **模型工具**：训练前/后剪枝生成轻量模型；把 best.pt 导出为 TensorRT 引擎（.engine）或 OpenVINO 模型（.ovir）提速产线推理；
7. **缺陷样本合成**（可选）：主界面卡片进入，合成缺陷样本扩充训练集；
8. **界面语言**：主界面「设置」→「界面语言」选 English，保存后全平台窗口自动切换。

命令行入口（等价于主界面卡片，均在 `scripts\`）：

```bat
scripts\run_annotation.bat   :: 标注平台
scripts\run_training.bat     :: 训练平台
scripts\run_testing.bat      :: 测试平台
scripts\run_flow.bat         :: 流程图（独立窗口；主界面左侧导航亦可进入）
scripts\run_modeltools.bat   :: 模型工具（剪枝 / TensorRT / OpenVINO 加速）
scripts\run_deploy.bat       :: 部署平台（推理服务 / 模型加载 / C# 测试）
scripts\run_service.bat      :: 推理服务（无界面服务进程）
scripts\run_defectgen.bat    :: 缺陷样本合成
```

推理服务也可直接以命令行启动：`python -m xccv.service.main --host 127.0.0.1 --port 8600`
（首次启动自动生成 API Key，保存在 `platform_data/service/config.json`；接口文档见
`http://127.0.0.1:8600/docs`；`/metrics` 端点输出 Prometheus 运行指标，只读凭据详见
部署指引）。C# Demo：`xccv\service\csharp\build_demo.bat` 一键编译
（使用系统自带 .NET Framework csc，无第三方依赖）。

详细上手文档见 [docs/quickstart.md](docs/quickstart.md)（English: [docs/quickstart_EN.md](docs/quickstart_EN.md)）。

**文档索引**：项目简介见 [docs/XC视觉多功能平台_项目简介.docx](docs/XC视觉多功能平台_项目简介.docx)
（English: [docs/XC视觉多功能平台_项目简介_EN.docx](docs/XC视觉多功能平台_项目简介_EN.docx)）；
跨机部署、TLS 反向代理与监控接入见
[docs/推理服务跨机部署指引.md](docs/推理服务跨机部署指引.md)
（English: [docs/推理服务跨机部署指引_EN.md](docs/推理服务跨机部署指引_EN.md)）；
安装环境、权重获取、标注、训练、部署等问题见
[docs/FAQ.md](docs/FAQ.md)（English: [docs/FAQ_EN.md](docs/FAQ_EN.md)）。

### 可选：权重与示例数据

> **本仓库不分发任何模型权重与示例数据**。权重按各自发布方许可由使用者自行获取；
> 示例数据以独立数据包分发。仓库与源码包内只有代码、文档与界面图标。

| 资源 | 获取方式 | 放置位置 |
|---|---|---|
| SAM 系列（AI 智能标注） | `python tools/download_weights.py --family sam` 一键下载（许可声明随输出） | `xccv/engine/weights/sam/` |
| DINO ViT-B/8 + DINOv2（CIF / SubspaceAD） | `python tools/download_weights.py --family dino` 一键下载；国内网络可设 `HF_ENDPOINT=https://hf-mirror.com` | `xccv/engine/weights/dino/`、`xccv/engine/weights/dinov2/`（或环境变量 `XCCV_DINO_CKPT` / `XCCV_DINOV2_CKPT`） |
| YOLO COCO / torchvision 基准权重 | `python tools/download_weights.py --family yolo`（复用训练链路的多源下载与校验） | `xccv/engine/weights/` 各族子目录（`--list` 查看落点） |
| 缺陷合成示例数据（约 33 MB） | 下载 `XCcv-Platform-testdata-0.8.0.zip` | 解压到 `xccv/defectgen/`（得到 `testdata/`） |
| maskrcnn18 slim 初始权重 | `python tools/build_maskrcnn18_init.py` 自建；或 `tools/convert_mmdet_r18.py` 转换 mmdet 权重 | `xccv/engine/weights/` |

缺失时相关功能给出明确指引，其余功能不受影响。全部模型权重统一存放于引擎
权重目录 `xccv/engine/weights/`（安装态为 `<安装根>/weights/`）；
`.gitignore` 已排除该目录运行时产物、`xccv/defectgen/testdata/` 与
`*.pt / *.pth / *.onnx / *.engine / *.ovir / *.xva / *.xcs`。

## 目录结构

```
XCcv-Multi-functional-Platform/
├── xccv/                  # 主包
│   ├── annotation/        #   标注平台（Web 独立窗口 + AI 智能标注 + labelme JSON 兼容文件层）
│   ├── training/          #   训练平台
│   ├── testing/           #   测试平台（标准页 + 项目复盘页）
│   ├── deploy_platform.py #   部署平台（推理服务窗口 / 模型加载 / C# 测试）
│   ├── service/           #   HTTP 推理服务（FastAPI + C# SDK 与 Demo）
│   ├── modeltools/        #   模型工具窗口（剪枝 / TensorRT / OpenVINO / 百宝箱）+ 流程画布宿主
│   ├── defectgen/         #   缺陷样本合成（FastAPI + 内嵌 Web）
│   ├── flow_platform.py   #   流程图页（与 AI 平台同级）
│   ├── workbench.py       #   传统算子工作台
│   ├── engine/            #   纯逻辑引擎（数据管线 / 模型注册表 / 指标 / 结果契约）
│   │   ├── models/        #     14 种内置模型（含剪枝 / 导出支持）
│   │   └── flow/          #     流程图引擎（类型化端口 IR / 执行器 / 59 算子）
│   ├── webapp/            #   前端源码（React + TS + Vite；产物 dist/ 由壳承载）
│   └── assets/            #   图标资源
├── labelme/               # vendored labelme 5.8.1（GPLv3；本版仅作格式兼容层/测试参照，V0.8.11 移除）
├── tests/                 # 59 个领域测试模块 + tests/modules 行为锁
├── scripts/               # 各平台启动脚本（自动回溯仓库根）+ run_tools.py
├── tools/                 # 安装器 / 权重下载 / 环境体检 / 文档对账 / 测试运行器
├── docs/                  # 快速上手 / FAQ / 使用文档 / 配图
├── licenses/              # 许可证文本（AGPL-3.0 / GPLv3 / MIT / Apache-2.0 / BSD-3）
├── requirements.txt
├── run_main.bat           # 主界面启动脚本（根目录唯一启动入口）
└── install.bat            # 一键环境安装器入口
```

运行期数据（项目、日志、运行配置）生成于 `platform_data/`，不随仓库分发；
引擎权重（含运行时下载的 sam/ dino/ dinov2/ 等族子目录）统一放
`xccv/engine/weights/`（安装态为 `<安装根>/weights/`，已 gitignore）。

## 双栈开发说明

- **架构分层**：UI 壳层进程（PyQt5/QtWebEngine，`venv-shell`，零 ML）+
  引擎子进程（torch 全家，`venv-engine`）。全部 ML（训练/推理/SAM 智能标注/
  流程 AI 算子/AI 批量预标注/剪枝/加速导出）经 jobs 任务子进程（协议 v1）
  在引擎环境执行；壳层与引擎间为 JSON 行协议（`docs/job_protocol_v1.md`）。
- **双栈纪律**：冻结 Qt 页（`tools/frozen_pages.json` 注册，
  七页在册：testing / training / deploy / modeltools / data_grid / compare / annotation）只修不改——
  新功能一律落 Web 载体（xccv/webapp/），`tools/policy_lint.py` 对冻结页顶类/顶层函数名
  做只减不增对账。标注平台用户入口为独立 Web 平台窗口，旧 Qt 入口仅保留隐藏回退键
  `annotation_qt`（不进 UI，V0.8.11 删除）。
- **前端门禁**：webapp 四门（typecheck/lint/build）+ Playwright E2E
  （mock 桥，无需 Python/Qt）在 CI `web` job 一并执行；各平台 Web 版
  走 QtWebEngine 内嵌（桥宿主 `xccvBridge`），Qt 版经 `*_qt` 键
  保留为隐藏降级回退入口。

## 许可

- 本项目代码以 **GNU Affero General Public License v3.0（AGPL-3.0）** 发布，见 [LICENSE](LICENSE)。
- `labelme/` 目录为 labelme 5.8.1 的 vendored 副本并含本地修改，遵循 **GPLv3**，
  许可文本见 [licenses/labelme-LICENSE-GPLv3.txt](licenses/labelme-LICENSE-GPLv3.txt)。
- 训练链路使用的 ultralytics（YOLO11 / SAM）为 **AGPL-3.0** 许可；如需闭源商用，
  请自行评估其企业许可方案。
- CIF 后端代码源自 [Sunny5250/CIF](https://github.com/Sunny5250/CIF)（MIT），
  SubspaceAD 后端代码源自 [CLendering/SubspaceAD](https://github.com/CLendering/SubspaceAD)
  （Apache-2.0）；剪枝依赖 [Torch-Pruning](https://github.com/VainF/Torch-Pruning)（MIT）。
  修改部分按 AGPL-3.0 授权，许可全文见 `licenses/`。
- 部署服务内置的 Swagger UI 静态资源为 Apache-2.0（Apache Software Foundation）；
  TensorRT 为可选外部运行库（Apache-2.0），不随仓库分发，请自行安装。
- 第三方依赖清单与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，
  论文引用见 [CITATIONS.md](CITATIONS.md)。

## 免责声明

本项目按"现状"提供，不附带任何明示或默示的担保。使用本工具训练的模型用于生产环境前，
请自行完成充分验证。
