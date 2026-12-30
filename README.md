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
[User manual](docs/使用手册_EN.md) · [Result JSON contract](docs/result_schema_EN.md) ·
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

- Windows 10 / 11（x64）或 Ubuntu 22.04 / 24.04（x86_64）
- Python 3.11（建议使用独立虚拟环境）
- GPU：可选。NVIDIA 显卡可明显加快训练与推理；CPU 也能运行（建议配合小模型）
- 磁盘：依赖（PyTorch 等）约需 6~8 GB 空间
- 可选：TensorRT 运行库（`.engine` 导出/加载需要）。导出与加载共用同一虚拟环境，须装进该环境：
  `venv\Scripts\pip install tensorrt`（Windows）或 `venv/bin/pip install tensorrt`（Linux），
  与本机 CUDA 大版本匹配；也可设置环境变量 `TENSORRT_DIR` 指向含 `nvinfer_10.dll`（Windows）
  或 `libnvinfer.so`（Linux）的目录
- OpenVINO 推理库（`.ovir` 加速模型，CPU 即可导出与推理）：默认随 `requirements.txt`
  安装（导出与加载均可用）
- Linux 系统库（Ubuntu/Debian）：`libgl1 libglib2.0-0 fonts-noto-cjk`；
  从源码构建桌面壳另需 `libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev
  librsvg2-dev libssl-dev libxdo-dev patchelf pkg-config build-essential`

## 安装

**一键安装（推荐）**：双击根目录 `install.bat`——自动探测 GPU 与驱动、
选择 torch 安装源、创建**单虚拟环境**（`venv`，桥宿主与引擎任务子进程共用）、
安装 PyTorch 与 `requirements.txt` 全部依赖并写入 `python_path.txt`，
随后检查桌面壳可执行文件：发布包在 `xccv\webapp\src-tauri\target\release\`
自带全部十个平台的预编译壳（前端产物已内嵌，**无需 Node/Rust，零构建**）；
从源码仓库克隆时壳可执行文件不在库中，安装器检测缺壳后**一键构建**——先构建
Web 前端（`pnpm install --frozen-lockfile` + `pnpm build` → `xccv/webapp/dist`）
再执行 `cargo build --release --workspace --features custom-protocol`（需 Node.js
与 Rust 工具链），最后运行环境体检给出双语结论；失败分支（无 GPU / 无网 /
代理 / 权限 / 缺 Node 或 Rust）有中文指引。

> **前端与壳构建前置**：仅源码克隆形态需要 Node.js（版本矩阵固定 `v24.24.0`，`.nvmrc=24.24.0`）、
> pnpm 10.34.9 与 Rust 工具链（`install.bat` 会自动执行
> `corepack prepare pnpm@10.34.9 --activate` 兜底）；发布包已自带预编译壳，
> 开箱即用。**缺 Node 时安装器自动下载版本矩阵中的 Node.js**（官方源失败回退国内镜像，
> SHA-256 校验，解压到 `platform_data/tools/node/`，不入库；`--no-download-node` 可关闭，
> `--node-mirror` 可指定镜像）；**缺 Rust 时安装器以 `[y/N]` 询问是否自动安装 rustup**
> （minimal stable；`--install-rust` / `--no-install-rust` 可免交互指定）。仅用无头推理服务时，
> 可在无 Node 机器上运行 `python tools\setup_env.py --skip-web`。

**手动安装**（等价步骤）：

```bat
:: 1) 虚拟环境（Python 3.11；桥宿主与训练/推理/SAM 等任务子进程共用同一环境）
python -m venv venv
venv\Scripts\activate

:: 2) 安装 PyTorch 与项目依赖（版本矩阵 torch==2.7.1 + torchvision==0.22.1，
::    与 CI 一致；本地按显卡选源，示例为 CUDA 12.8；ultralytics 8.4.7 约束
::    torch<2.10，请勿安装 torch 2.10 及以上。+cu128 本地段把变体钉死——
::    pip 配置了 extra-index（镜像站等）时避免按字典序误选 +cpu 变体）
pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" -c constraints.txt --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

:: 3) 写解释器指针（启动器与任务子进程统一按此解析）
python -c "import pathlib; pathlib.Path('python_path.txt').write_text(str(pathlib.Path('venv/Scripts/python.exe').resolve())+'\n', encoding='utf-8')"

:: 4) 构建 Web 前端并编译桌面壳（仅源码克隆形态；发布包自带预编译壳可跳过本步）
cd xccv\webapp
corepack prepare pnpm@10.34.9 --activate
pnpm install --frozen-lockfile
pnpm build
cd ..\..
cd xccv\webapp\src-tauri
cargo build --release --workspace --features custom-protocol
cd ..\..\..

:: 5) 环境体检（可选）
python tools\env_check.py
```

> **torch 源与版本矩阵口径**：版本固定为 torch==2.7.1 + torchvision==0.22.1
> （torch 2.9.1 线实测 Windows DataLoader 内存泄漏与训练减速回归，回退固化，
> 升级待上游修复后重评），单一真相源 `tools/versions.json`。本地按显卡选源——较新的 NVIDIA 驱动/
> RTX 50 系用 `cu128`，较旧驱动可退 `cu126`；**CI 用 CPU 源**
> （`--index-url https://download.pytorch.org/whl/cpu`），无 NVIDIA 显卡的
> 机器同样用 CPU 源。GPU/本地源按 wheel 本地版本段钉死（`+cu128` 等），
> 避免镜像 extra-index 干扰下解析器按字典序选错变体。各方口径
> （versions.json / requirements.txt 注释 / constraints.txt / ci.yml /
> README 中英）由 `tools/doc_reconcile.py` 依赖对账保障一致。

**Linux 安装（Ubuntu 22.04 / 24.04）**：

```bash
# 1) 系统依赖：Python 3.11（Ubuntu 22.04/24.04 官方源均不提供可用 3.11，
#    22.04 为 rc1、24.04 仅 3.12；统一走 deadsnakes PPA）+ OpenCV 运行库 + 中文字体
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv libgl1 libglib2.0-0 fonts-noto-cjk
#    从源码构建桌面壳还需 C 编译器与 Tauri 开发库（发布包带预编译壳可跳过）：
sudo apt-get install -y build-essential pkg-config libwebkit2gtk-4.1-dev \
  libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf

# 2) 一键安装（等价于 Windows 的 install.bat）：创建 venv、装依赖、写 python_path.txt、体检
bash install.sh

# 3) 启动主界面（其余平台入口在 scripts/run_*.sh，用 bash 调用避免克隆态执行位缺失）
bash run_main.sh
```

发布包自带预编译的 Linux 桌面壳（`xccv/webapp/src-tauri/target/release/XCcv*`），
解压后执行 `bash install.sh` 即可，无需 Node/Rust；从源码克隆时安装器会自动构建前端与壳：
缺 Node 自动下载版本矩阵版本（v24.24.0），缺 Rust 询问 y/n 是否安装，缺 C 编译器/Tauri 开发库时
`install.sh` 会列出缺包并询问是否用 apt-get 安装（也可手工执行上方第二条 apt 命令）。
Linux 推理服务可注册为 systemd 单元：`sudo bash xccv/service/install_service.sh`
（Windows 仍用 `xccv/service/install_service.bat` 注册 NSSM 服务）。

> **Linux 已知差异**：C# 测试示例依赖 Windows .NET Framework，Linux 不提供入口；
> 托盘由 AppIndicator 承载，左键直接弹出菜单（菜单含「显示推理服务窗」）；
> 无合成器的桌面环境会自动把灵动岛降级为不透明胶囊窗。

**pip / wheel 形态（引擎与服务部署）**：除上述桌面发布包外，项目同时提供
Python wheel 分发（单一发行包，产物随 CI `wheels` job 构建并附 sha256 清单，
从 Release 附件或私仓获取）：

- `xccv-<版本>-py3-none-any.whl`：平台全量包——算法引擎（模型推理/训练/导出
  API 与 `xccv-engine` 命令行随包提供）+ 各平台后端与 `xccv` 命令行；
  基础依赖随包自动安装，深度学习栈（`xccv[torch]`，**不含 torch/torchvision**——须按
  显卡选官方源先装，见版本矩阵）与服务栈（`xccv[web]`）按 extras 按需安装。

```bash
pip install xccv-<版本>-py3-none-any.whl
xccv doctor                                        # 环境体检
xccv service --host 127.0.0.1 --port 8600          # 推理服务（/v1/health）
xccv-engine predict --model best.pt --image sample.png   # 引擎命令行推理
```

安装态的运行数据（日志/项目/权重/服务配置）一律落在用户数据根——Windows
`%APPDATA%\XCcv`、Linux `~/.local/share/xccv`，可用 `XCCV_HOME` 环境变量指定——
不写入虚拟环境。引擎 API 与命令行的详细用法见
[docs/引擎API与CLI.md](docs/引擎API与CLI.md)；离线环境的 wheelhouse 组织方式见
FAQ「离线环境怎么装」。桌面界面（各平台窗口）仍由发布包预编译壳承载——
pip 形态定位为引擎使用、推理服务、无头桥宿主与浏览器开发模式，不替代桌面壳。

## 快速开始

> **启动环境（重要）**：全部平台由 Tauri 桌面壳承载（Windows 用 WebView2，Linux 用 WebKitGTK），前端产物内嵌于壳可执行文件；发布包已自带预编译壳，源码克隆形态由安装器一键构建前端与壳。
> 每个平台使用独立可执行文件（`XCcv.exe` 主平台，`XCcvDeploy.exe` 推理服务 /
> `XCcvModelLoad.exe` 模型加载 / `XCcvCSharp.exe` C# 测试 / `XCcvFlow.exe` 流程图编辑器 /
> `XCcvAnnotation.exe` / `XCcvTraining.exe` / `XCcvTesting.exe` / `XCcvTools.exe` /
> `XCcvDefectGen.exe`），任务管理器与任务栏图标按平台区分。
> 根目录 `run_main.bat` / `run_main.sh` 与 `install.bat` / `install.sh` 为纯 ASCII 脚本，**不要求本目录存在 venv**，
> 按下列优先级逐个实测；
> 其余平台入口在 `scripts\`（Windows）或 `scripts/run_*.sh`（Linux，自动回溯仓库根，从任何位置运行均可用）：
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
> **单虚拟环境**：`install.bat` 创建仓库根 `venv` 并写入 `python_path.txt`，桥宿主、
> 训练/剪枝/加速导出等任务子进程共用同一解释器（经 `app_paths.engine_python()` 解析）。

双击根目录 `run_main.bat`（Windows）或运行 `bash run_main.sh`（Linux），等价于 `python run.py main`，打开主界面，按卡片进入各平台：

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

**文档索引**：项目简介见 [docs/项目简介.md](docs/项目简介.md)
（English: [docs/项目简介_EN.md](docs/项目简介_EN.md)；排版 docx 版随发布压缩包分发，不入仓库）；
按平台的操作手册、跨机部署、TLS 反向代理与监控接入见
[docs/使用手册.md](docs/使用手册.md)
（English: [docs/使用手册_EN.md](docs/使用手册_EN.md)）；
安装环境、权重获取、标注、训练、部署等问题见
[docs/FAQ.md](docs/FAQ.md)（English: [docs/FAQ_EN.md](docs/FAQ_EN.md)）。

### 可选：功能示例

以公开数据集 [KolektorSDD](https://www.vicos.si/Downloads/KolektorSDD) 走一遍标注 → 训练 → 测试的完整闭环。数据集取自真实产线的换向器表面照片，共 399 张，其中 52 张带表面裂纹、347 张为良品，原图约 500×1240~1270 像素，是工业表面缺陷检测的常用基准。数据集与模型权重均不随仓库分发，请从发布方页面自行获取。

> 合规提示：KolektorSDD 采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可，仅限非商业用途，需署名并以相同方式共享；商业使用请联系发布方。使用该数据集请引用 Tabernik 等人的论文 *Segmentation-Based Deep-Learning Approach for Surface-Defect Detection*，Journal of Intelligent Manufacturing，2019，DOI: 10.1007/s10845-019-01476-x。

**标注**：导入图片后沿裂纹画轮廓，支持多边形、矩形等工具，标注结果自动保存为 labelme 兼容 JSON。

![标注裂纹缺陷](docs/examples/gif/标注平台.gif)

**训练**：新建实例分割项目，选择 Mask R-CNN 模型，配置图像增强与训练参数后开始训练，实时查看损失和评估曲线。

![新建训练项目](docs/examples/gif/训练平台-新建项目.gif)

![图像增强预览](docs/examples/gif/训练平台-图像增强策略.gif)

![训练参数设置](docs/examples/gif/训练平台-训练参数.png)

![训练过程可视化](docs/examples/gif/训练平台-训练可视化.png)

参考设置：只识别一类缺陷「裂纹」，在预训练模型上微调 20 轮，每批 4 张，学习率 0.005，8 成图片训练、2 成验证；图片统一缩放到 500×1244，随机缩放、调亮调暗、调对比度、加轻微噪声各以一半概率生效，数据倍增扩充 6 倍；开启混合精度与 TF32 提速，检测头用 AdamW 优化，连续 10 轮没有提升就自动提前结束。在 RTX 2080 Ti 上跑满 20 轮约 8 分钟。

参考效果：允许少量位置偏差时，缺陷检出准确率约 90.1%；要求框与真实缺陷高度重合时，平均约 45.5%；缺陷轮廓分割准确度约 90.1%，轮廓贴合质量约 29.8%。第 3 轮检出水平就基本到位，后续轮次主要把框和轮廓修得更准。以上仅供参考，换数据或硬件结果会不同。

**测试**：加载训练结果后单图或批量推理，在标准页调节阈值查看检出框与掩膜，也可切到项目复盘页按正确、漏检、过检分组排查并回流复判。

![标准推理界面](docs/examples/gif/测试平台-标准界面.gif)

![项目复盘界面](docs/examples/gif/测试平台-项目复盘.gif)

## 目录结构

```
XCcv-Multi-functional-Platform/
├── xccv/                  # 主包
│   ├── annotation/        #   标注平台（纯文件层 + SAM/批量预标注 worker）
│   ├── training/          #   训练平台（项目/规格/子进程 worker/数据体检）
│   ├── testing/           #   测试平台（复盘/对比/渲染纯逻辑）
│   ├── bridge/            #   回环 WebSocket 桥宿主 + 命令处理器（111 命令）
│   ├── jobs/              #   引擎子进程任务（推理/训练/导出/剪枝/自检）
│   ├── sessions/          #   常驻推理会话客户端
│   ├── service/           #   HTTP 推理服务（FastAPI + C# SDK 与 Demo）
│   ├── modeltools/        #   流程逻辑 + 旧版流程画布页（flow.canvas）
│   ├── defectgen/         #   缺陷样本合成（零 Qt 服务入口 + 页面）
│   ├── engine/            #   纯逻辑引擎（数据管线 / 模型注册表 / 指标 / 结果契约）
│   │   ├── models/        #     14 种内置模型（含剪枝 / 导出支持）
│   │   └── flow/          #     流程图引擎（类型化端口 IR / 执行器 / 59 算子）
│   ├── webapp/            #   前端源码（React + TS + Vite）+ src-tauri 桌面壳
│   └── assets/            #   图标资源
├── tests/                 # 33 个领域测试模块 + tests/modules/（3 行为锁）
├── scripts/               # 各平台启动脚本（Windows .bat / Linux .sh，自动回溯仓库根）
├── tools/                 # 安装器 / 权重下载 / 环境体检 / 文档对账 / 测试运行器 / Qt 残留扫描
├── docs/                  # 快速上手 / FAQ / 使用手册 / 项目简介 / 配图
├── licenses/              # 许可证文本（AGPL-3.0 / MIT / Apache-2.0 / BSD-3）
├── requirements.txt
├── run_main.bat           # 主界面启动脚本（Windows 根目录唯一启动入口）
├── install.bat            # Windows 一键环境安装器入口
├── run_main.sh            # Linux 主界面启动脚本
└── install.sh             # Linux 一键环境安装器入口
```

运行期数据（项目、日志、运行配置）生成于 `platform_data/`，不随仓库分发；
引擎权重（含运行时下载的 sam/ dino/ dinov2/ 等族子目录）统一放
`xccv/engine/weights/`（安装态为 `<安装根>/weights/`，已 gitignore）。

## 桌面壳与前端开发说明

- **架构分层**：每个平台对应一个独立桌面壳可执行文件（Tauri 2；Windows 用 WebView2、Linux 用 WebKitGTK；`XCcv.exe` 主平台，`XCcvDeploy.exe` / `XCcvModelLoad.exe` / `XCcvCSharp.exe` / `XCcvFlow.exe` / `XCcvAnnotation.exe` / `XCcvTraining.exe` / `XCcvTesting.exe` / `XCcvTools.exe` / `XCcvDefectGen.exe`；Linux 无 `.exe` 后缀，`XCcvCSharp` 仅在 Windows 提供入口）→
  拉起零 Qt 的 Python 桥宿主（`xccv/bridge/ws_server.py`，回环 WebSocket + 令牌/来源校验）→
  页面为 `xccv/webapp/dist`（`ws` / `mock` 两种传输）；全部 ML（训练/推理/SAM 智能标注/
  流程 AI 算子/AI 批量预标注/剪枝/加速导出）经 jobs 任务子进程（协议 v1）执行，
  与桥宿主共用同一虚拟环境，通信为 JSON 行协议（`docs/job_protocol_v1.md`）。
- **Qt 退场（V0.8.11）**：Qt 界面/壳、`labelme/` 与 83 兼容垫片均已物理清除；
  `tools/qt_free_scan.py` 对交付源码做零 Qt 残留扫描并接入 CI 与 `test_arch_closure`。
- **前端门禁**：webapp 四门（typecheck/lint/build）+ Playwright E2E
  （mock 桥，无需 Python/壳）在 CI `web` job 一并执行；全部平台窗口由 Tauri 壳承载，
  子窗为同进程多 WebviewWindow。

## 许可

- 本项目代码以 **GNU Affero General Public License v3.0（AGPL-3.0）** 发布，见 [LICENSE](LICENSE)。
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
