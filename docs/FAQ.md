# XC视觉多功能平台 · 常见问题（FAQ）

> 遇到问题先看本文；仍没解决时，请收集 `platform_data/logs/<平台>.log` 和
> `crash.log` 末尾几行，一并反馈。上手步骤见 [quickstart.md](quickstart.md)；
> 术语和架构见 [项目简介.md](项目简介.md)；按平台操作见 [使用手册.md](使用手册.md)。
> English version: [FAQ_EN.md](FAQ_EN.md)。

**目录**

1. [安装与环境](#1-安装与环境)
2. [权重与示例数据](#2-权重与示例数据)
3. [数据标注](#3-数据标注)
4. [模型训练](#4-模型训练)
5. [测试与项目复盘](#5-测试与项目复盘)
6. [模型工具（剪枝 / 加速导出）](#6-模型工具剪枝--加速导出)
7. [部署与推理服务](#7-部署与推理服务)
8. [流程图与传统算子](#8-流程图与传统算子)
9. [开源与许可](#9-开源与许可)

---

## 1. 安装与环境

**Q1.1　需要什么环境？**
Windows 10 / 11（x64）或 Ubuntu 22.04 / 24.04（x86_64）加 Python 3.11。GPU 可选：有 NVIDIA 显卡时训练和推理会快很多，CPU 也能跑（建议用小模型、小输入尺寸）。依赖大约占 6～8 GB 磁盘。Linux 另需系统库 `libgl1 libglib2.0-0 fonts-noto-cjk`（见 Q1.9）。

**Q1.2　`pip install -r requirements.txt` 报 torch 版本冲突？**
torch 不在 requirements 里，需要先单独安装（版本为 torch==2.7.1 加 torchvision==0.22.1，与 CI 和 README 一致），再装其余依赖：

```bat
python -m venv venv && venv\Scripts\activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

安装源按显卡选：较新的驱动或 RTX 50 系用 `cu128`，较旧的驱动可退 `cu126`；CPU 机器和 CI 用 `cpu` 源。ultralytics 8.4.7 要求 torch 低于 2.10，不要装 2.10 及以上。也可以直接双击根目录的 `install.bat`，它会自动探测显卡、选源、建环境、装依赖并做环境体检。

**Q1.3　双击 `run_main.bat`（根目录主入口）没反应或一闪而过？**
启动脚本按下面的顺序找解释器，判断标准是能否 `import xccv.bridge.ws_server`：
`XCCV_PY` → 仓库根 `python_path.txt` → PATH 里的 `python` → `py -3` → 仓库根的 `venv` / `.venv`。
推荐在仓库根写一行 `python_path.txt`（python.exe 的完整路径，已加入 gitignore）。全都找不到时，脚本会调用 `tools\env_check.py` 打印每个候选失败的原因。注意 PATH 里的 `python` 可能是别的项目装的环境，装完还报错时先核对 `install.bat` 回显的解释器路径是否符合预期。`scripts\` 下的平台入口会以脚本自身位置回溯仓库根，从任何位置双击都能用。

**Q1.4　提示找不到桌面壳可执行文件，或打开窗口后页面空白？**
平台界面由桌面壳（Tauri + WebView2）承载。发布包（Release zip）内已在 `xccv\webapp\src-tauri\target\release\` 附带全部预编译壳可执行文件，解压安装即可使用，无需自行构建；从源码仓库克隆时（壳 exe 不入 git 库）`install.bat` 会检测缺壳并自动一键构建——先产出前端产物再执行 `cargo build --release --workspace --features custom-protocol`（需 Node 与 Rust 工具链），也可手工执行该命令。**缺 Node.js 时安装器会自动下载版本矩阵固定版本 v24.24.0**（SHA-256 校验，落 `platform_data/tools/node/`，`--no-download-node` 可关闭）；**缺 Rust 时安装器会提示 y/n 询问是否自动安装 rustup**（`--install-rust` / `--no-install-rust` 可免交互）。页面错误与壳启动日志在 `platform_data\logs\shell-<平台键>.log`。

**Q1.5　可以用中文路径吗？**
可以。数据集、权重、输出目录都能包含中文，平台内部读写统一走 Unicode 接口。个别第三方组件（某些 OpenCV 版本）对中文路径敏感，平台已做兼容处理。

**Q1.6　启动后窗口迟迟不出现或页面一直空白？**
通常是杀毒软件首次扫描桌面壳程序、浏览器缓存或模型文件造成的。把仓库目录加入杀软白名单；还是慢的话，在任务管理器确认桌面壳与 python 宿主进程是否存活，并查看 `platform_data/logs/`。

**Q1.7　有 GPU 但训练很慢或掉频？**
先确认 `torch.cuda.is_available()` 为真，且设备解析到了 GPU。笔记本的混合显卡可能因功耗调度降频，可以看一下主界面「设置」里的设备和显存面板，必要时关掉系统省电模式。

**Q1.8　能不能不用虚拟环境？**
能，但不推荐。启动脚本（`run_main.bat` / `install.bat`，以及 `scripts\` 下的平台入口）不要求本目录内有 venv，可以用 `XCCV_PY` 指向任意 Python 3.11 环境。混装多个 torch 版本容易出问题，建议一个项目一个环境。

**Q1.9　Linux 上怎么安装和启动？**
Ubuntu 22.04 / 24.04（x86_64）执行：

```bash
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv libgl1 libglib2.0-0 fonts-noto-cjk
# 从源码构建桌面壳另需（发布包自带预编译壳可跳过）：
sudo apt-get install -y build-essential pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev \
  libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf
bash install.sh     # 创建 venv、装依赖、写 python_path.txt、体检（等价于 install.bat）
bash run_main.sh    # 启动主界面；其余平台入口为 bash scripts/run_*.sh
```

> Ubuntu 22.04 官方源中的 `python3.11` 为 rc1、24.04 官方源无 3.11（仅 3.12），故统一经 deadsnakes PPA 安装；也可用 `uv python install 3.11` 等工具自备 3.11 后用 `XCCV_PY` 指定。

发布包自带预编译 Linux 桌面壳（`xccv/webapp/src-tauri/target/release/XCcv*`），解压后执行 `bash install.sh` 即可，无需 Node/Rust；源码克隆时安装器会一键构建前端与壳：缺 Node 自动下载版本矩阵版本 v24.24.0，缺 Rust 以 y/n 询问是否安装，缺 C 编译器/Tauri 开发库时 `install.sh` 会列出缺包并询问是否用 apt-get 安装（报 `linker 'cc' not found` 即缺 `build-essential`）。推理服务可注册 systemd 单元：`sudo bash xccv/service/install_service.sh`。Linux 已知差异：C# 测试示例依赖 Windows .NET Framework，Linux 不提供入口；托盘左键直接弹菜单（含「显示推理服务窗」）；无合成器的桌面环境自动把灵动岛降级为不透明胶囊窗。各平台壳启动时会在 `~/.local/share/applications/` 写入对应的 `<可执行名>.desktop` 并在 `~/.local/share/icons/hicolor/512x512/apps/` 安装图标（内容未变不重写），供任务栏/停靠栏显示平台图标与名称。

**Q1.10　pip / wheel 形态和桌面发布包什么关系？离线环境怎么装？**
两者是**并行的分发轨道**：桌面发布包（源码 + 预编译壳 exe）承载各平台图形界面；
wheel 形态是**单一发行包** `xccv-<版本>-py3-none-any.whl`——算法引擎与平台后端
一体（`xccv` 与 `xccv-engine` 两个命令行入口都随包提供），面向引擎使用、推理
服务、无头桥宿主与部署自动化。安装与命令行用法见 README「pip / wheel 形态」
与 [引擎API与CLI](引擎API与CLI.md)。安装态运行数据落在用户数据根
（Windows `%APPDATA%\XCcv`、Linux `~/.local/share/xccv`，可用 `XCCV_HOME`
指定），不写虚拟环境；`xccv doctor` 输出当前形态与数据根。Linux 跨机部署
主口径为原生安装 + systemd（`xccv/service/install_service.sh`）；容器
（`docker/Dockerfile`）只是可选附录。

离线环境（wheelhouse）：

```bash
# 联网机：下载随包基础依赖 + Web 依赖（torch 等重依赖按 README 口径单列官方源）
pip download numpy==2.4.6 opencv-python==4.11.0.86 Pillow==13.0.0 PyYAML==6.0.3 \
  natsort==8.4.0 psutil==7.2.2 requests==2.34.2 loguru==0.8.0 \
  fastapi==0.168.0 uvicorn==0.56.0 websockets==17.1 pydantic==2.13.5 \
  python-multipart==0.0.34 -d wheelhouse/
pip download torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 -d torchhouse/

# 离线机：本地 wheel + wheelhouse 安装（--no-index 禁网）
pip install --no-index --find-links wheelhouse/ xccv-<版本>-py3-none-any.whl
XCCV_HOME=/data/xccv xccv doctor    # 离线自检；权重预置到数据根 weights/
```

CI 的 `offline-wheelhouse` job 每次发布都会实证该路径可用。

---

## 2. 权重与示例数据

**Q2.1　仓库里为什么没有 `.pt` / `.pth` 权重？**
本项目不分发任何模型权重。各权重的许可不同（Apache-2.0 / AGPL-3.0 / 各发布方自定义），随仓库分发会带来许可风险。平台提供下载和自建脚本，权重由使用者按各发布方的条款自行获取。

**Q2.2　AI 智能标注提示缺权重？**
需要 SAM 系列权重（如 `sam2.1_t.pt`、`mobile_sam.pt`），放到引擎权重目录 `xccv/engine/weights/sam/`。可以用下载脚本按需补齐：

```bat
python tools\download_weights.py --family sam
```

缺权重时，智能多边形、画笔、批量预标注按钮会给出提示，其余标注功能不受影响。

**Q2.3　CIF / SubspaceAD 提示缺骨干？**
CIF 需要 DINO ViT-B/8 权重（`xccv/engine/weights/dino/dino_vitbase8_pretrain.pth`，或环境变量 `XCCV_DINO_CKPT`）。SubspaceAD 优先用 `xccv/engine/weights/dinov2/` 本地目录（或 `XCCV_DINOV2_CKPT`），本地缺失时可能经 transformers 从 Hugging Face 下载标准 DINOv2 权重。国内网络可设 `HF_ENDPOINT=https://hf-mirror.com`。两者都能用下载脚本补齐：`python tools\download_weights.py --family dino`。

**Q2.4　预训练基准权重（YOLO COCO / ImageNet / SAM / DINO）怎么一次备好？**

```bat
python tools\download_weights.py --list      # 查看清单和就绪状态
python tools\download_weights.py             # 按需下载（可用 --family 指定某一族）
```

权重统一放在引擎权重目录 `xccv/engine/weights/` 下各自的族目录里（YOLO / torchvision 放 `ultralytics/` 和 `torch/hub/checkpoints/`，SAM / DINO / DINOv2 放 `sam/`、`dino/`、`dinov2/`，都已加入 gitignore）。离线机器可以先在有网的机器上下载，再把对应目录整体拷过去；或参考离线安装说明：`python tools\setup_env.py --offline`。

**Q2.5　maskrcnn18 的 slim 初始权重从哪来？**

- 自建（推荐）：`python tools\build_maskrcnn18_init.py`（含六项自检，产出 `weights/maskrcnn18_slim_init.pt`）；
- 转换 mmdet 权重：`python tools\convert_mmdet_r18.py 权重.pth --out weights/maskrcnn18_slim_coco.pt`。

两个产物都是明文 `.pt`。训练面板勾选「slim 头 FPN64」并启用预训练时会自动注入，自建的 init 优先。

**Q2.6　缺陷合成的示例图在哪？**
示例背景和缺陷贴图约 33 MB，独立分发：下载 `XCcv-Platform-testdata-0.8.0.zip`，解压到 `xccv/defectgen/`（得到 `testdata/`）。没有它，合成界面仍可用，自行指定背景和贴图目录即可。

**Q2.7　权重可以放进 git 吗？**
不建议，也没必要。`.gitignore` 已排除引擎权重目录 `xccv/engine/weights/`（含运行时下载的 sam/ dino/ dinov2/ 子目录）和 `*.pt/.pth/.onnx/.engine/.xva/.xcs`。确有团队共享需求，请用对象存储或发布页附件。

---

## 3. 数据标注

**Q3.1　支持哪些标注形式？**
矩形和多边形。分类任务用 rectangle 标注，`label` 写类别（或按目录归档）；OCR 任务用 rectangle 标注，`label` 写文本内容。标注结果会自动保存为与图片同名的 labelme `.json`。

**Q3.2　「OK / 良品 / 正常 / 合格 / 负样本 / 背景」目录有什么用？**
这些目录下未标注的图片会作为纯背景样本参与训练和验证（训练面板的「负样本训练」默认开启）。模型会学到「这些图上什么都不该检出」，从而降低误检。建议 OK : 缺陷约为 1:1～1:2。

**Q3.3　AI 智能标注的三种模式怎么用？**

- `S` 智能多边形：左键点目标，实时预览轮廓，右键撤销锚点，回车确认；
- `B` 画笔：左键并集塑形，右键差集挖除；
- `L` 单张智能标注：对当前图生成一次；「工具 → AI 批量预标注」可对整个目录预生成。

**Q3.4　标注格式与 labelme 兼容吗？**
兼容。`shapes/label/points/shape_type/imagePath` 是标准字段，平台另外写入少量附加字段（如来源标记），不影响用 labelme 打开。

**Q3.5　类别体系怎么维护？**
首次标注会提示创建 `labels.txt`；标注页的「类别归并 / 重命名」可统一类别名；导出和训练会同时按 `labels.txt` 与 json 校验，避免类别不一致。

**Q3.6　标注错了怎么快速改？**
在列表里选中形状可编辑顶点；`Ctrl+Z` 撤销；「AI 复核当前图（疑似漏标）」会列出检出但未标注的区域，逐条确认即可补标。

---

## 4. 模型训练

**Q4.1　`CUDA out of memory` 怎么办？**
按代价从低到高试：① 减小批量（4→2→1）；② 减小训练输入尺寸（增强策略里的「调整图像大小」）；③ 勾选「冻结预训练骨干」和 AMP；④ R-CNN 勾「轻量掩码头」；⑤ P2 小目标头显存约为普通情况的两倍，批量从 2 起步。

**Q4.2　损失不动或变成 NaN？**
看训练完成页的 **Loss 自动判读**：欠拟合就加轮次；过拟合就用 best 权重或减少轮次；NaN 就降低学习率、检查空的或损坏的标注；需要复现时勾「确定性训练」。

**Q4.3　验证指标很好，产线却漏检、误检多？**
查这五项：① 产线的打光和机构是否与训练数据一致；② 是否过拟合（看判读）；③ 平台与部署的推理参数是否一致（用部署平台的「一致性自检」）；④ 数据是否不平衡（看 OK 占比）；⑤ **在测试集上调出来的阈值不代表产线效果**，要用新一批产线图复验。

**Q4.4　同一项目两次训练结果不一样？**
深度学习默认不确定（cuDNN 自动调优、并行采样）。勾「确定性训练」后，同机、同种子、同依赖的两次结果一致（速度略慢），并在 `run_manifest.json` 里标记 `deterministic=true`。

**Q4.5　选哪个模型最快？**
分类 < 检测 < 分割；同任务下 n/s 系 < R-CNN50。想快就选 `yolo11n`（检测）、`yolo11n-seg`（分割）、`resnet18`（分类）；再导出 TensorRT FP16 还能更快。

**Q4.6　异常检测的三个后端怎么选？**

| 后端 | 训练方式 | 适用 |
|---|---|---|
| PatchCore | 无监督，只用 OK 图 | 零训练基线，数据充足时首选 |
| CIF | 少样本（k-shot）+ DINO 特征 + 模糊超图 | 缺陷样本极少、纹理复杂 |
| SubspaceAD | 少样本 + DINOv2 PCA 子空间 | 少样本且算力有限 |

三者都会在训练面板自动隐藏轮次类参数，按阶段显示进度。

**Q4.7　切图训练怎么配？**
训练面板勾「切图训练」（R-CNN 家族），设 tile 边长（32 的倍数最佳）。背景 tile 自动保留 15%，混入 10% 的原图，验证集始终用整图评估。**推理侧也要配合分块**（测试平台勾选「4K 大图分块推理」，或服务传 `tiled=true`），否则两边处理方式不一致。

**Q4.8　训练产物是什么？**
`best.pt`（明文权重）加 `metrics.json`、`run_manifest.json`（环境指纹和配置快照）；勾「保存每轮权重」还会生成 `epoch_weights/epoch_NNN.pt`，新训练会清空旧轮次。

**Q4.9　迁移学习权重类别不一致？**
平台会校验类别表，不一致直接拒绝并提示「重新生成」。确实要跨类别迁移，先在同类别数据集上生成剪枝或初始权重，或用「训练前剪枝」按当前数据集重建。

---

## 5. 测试与项目复盘

**Q5.1　阈值怎么调？**
标准页的滑条实时生效；项目复盘页拖动维度阈值（置信度 / 面积 / 短边 / 长边 / 灰度差）只复用已算好的结果重新分组，不重复推理。

**Q5.2　复盘页的「已评估 / 未评估」是什么意思？**
已评估 = 有 GT 或 OK 标记的图（分为正确 / 漏检 / 过检三组）；未评估 = 无标注的生产图（按检出是否过阈分为 OK / NG）。两者分开统计，曲线随当前所选范围切换。

**Q5.3　异常检测的分数为什么不是 0～1？**
异常检测模型用的是 z 分数（`1/conf−1` 变换，没有上界），滑条和曲线按动态上界渲染。分类是概率、检测是置信度，各自的分数含义由模型声明，界面会自动适配。

**Q5.4　A/B 比对会重复推理吗？**
不会。相同权重和参数的比对结果会缓存复用，关掉窗口再打开也不会重推。

**Q5.5　4K 大图怎么做？**
测试平台勾「4K 大图分块推理」：滑窗切分，重叠区去重合并。与「切图训练」配套使用时，两边处理方式一致。

**Q5.6　结果能导出成什么格式？**
统一 JSON、labelme、COCO 三种；批量运行还会输出渲染图和摘要（每类检出数、耗时、GT 匹配统计）。

---

## 6. 模型工具（剪枝 / 加速导出）

**Q6.1　剪枝后精度掉了怎么恢复？**
剪枝按 L1 范数裁通道并对齐 8 的倍数，分类头、检测头、RPN 和工业模块一律跳过。建议剪 20%～40% 后用原数据集微调若干轮；剪枝结果和原模型可以在测试平台直接 A/B 对比。

**Q6.2　YOLO 为什么不能剪枝？**
Torch-Pruning 对 ultralytics 计算图的分组会内存指数级增长，平台默认停用并给出原因。专家模式设 `XCCV_YOLO_PRUNE=1` 可强制启用（务必在独立进程执行，内存看门狗会兜底终止）。

**Q6.3　剪枝、加速过程能中途停止吗？**
能。「紧急终止剪枝」会立即终止子进程；原子落盘保证不留半截文件，源权重不受影响。

**Q6.4　TensorRT 导出报「未检测到 TensorRT 运行库」？**
在本机虚拟环境里装与本机 CUDA 大版本匹配的 TensorRT：`venv\Scripts\pip install tensorrt`；或设置环境变量 `TENSORRT_DIR` 指向含 `nvinfer_10.dll` 的目录。导出需要 NVIDIA GPU；报错末尾括注的路径就是当前环境。

**Q6.5　引擎在另一台机器加载失败？**
TensorRT 引擎与构建时的显卡算力和 TensorRT 版本绑定。换显卡会得到「请在本机重新生成」的明确提示，而不是误报文件损坏。请在目标机器上用源权重重新导出。

**Q6.6　导出的 `.engine` 是明文吗？**
是。容器头（XCVE）记录类别、输入尺寸、构建算力和 TensorRT 版本，不加密；加载侧据此在反序列化前检查兼容性。

**Q6.7　加速导出支持哪些目标？**
模型工具的加速导出提供 TensorRT 引擎（`.engine`）、OpenVINO 模型（`.ovir`）和 ONNX 模型（`.onnx`）。TensorRT 需 NVIDIA GPU；OpenVINO 和 ONNX 用 CPU 即可导出，加载时分别需要对应的运行库。输入尺寸可填 `640`，也可填 `高x宽`（如 `586x1920`，与训练尺寸一致时效果最好）。导出的模型可在测试平台直接加载。

---

## 7. 部署与推理服务

**Q7.1　服务起不来或端口被占用？**
在部署平台看 `platform_data/logs/service.log` 的尾部；端口被占用就改端口（面板里可改）或先停掉旧服务。服务是单 worker 的（多 worker 会重复占用显存）。

**Q7.2　API Key 在哪、怎么换？**
首次启动自动生成，存在 `platform_data/service/config.json`；部署面板可以复制或重新生成（会等端口释放后自动重启服务）。请求头用 `X-XCcv-Key`。

**Q7.3　能跨机访问吗？**
默认只监听 `127.0.0.1`。改成 `0.0.0.0` 前请注意：配置模型路径白名单（非回环时强制启用）、保管好 API Key、确认网络隔离策略。

**Q7.4　C# 测试卡片编译失败？**
需要系统自带的 .NET Framework `csc.exe`（Windows 10/11 默认具备）。也可以手动运行 `xccv\service\csharp\build_demo.bat` 看具体编译错误。Demo 是 WinForms，需要桌面会话。

**Q7.5　「一致性自检」不一致怎么办？**
自检用同一张图分别走本地推理和 HTTP 服务，逐框比较 IoU（≥0.98）和分数差（<0.02）。不一致通常意味着两边权重、参数或预处理不同：检查加载的模型路径、conf/iou，以及是否开了分块推理。

**Q7.6　服务会返回权重吗？**
不会。任何端点都不返回权重字节；模型只在服务进程内加载，接口只给统一 JSON 或叠加图。

**Q7.7　怎么注册成 Windows 服务？**
`xccv\service\install_service.bat`（需要 NSSM 和管理员权限）提供了模板：设置 `NSSM`、`SVC_EXE`、`SVC_ARGS`、`APPDIR` 后执行，然后用 `sc query XCcvInferenceService` 验证。

---

## 8. 流程图与传统算子

**Q8.1　算子有多少个？**
内置 59 个算子，画布上连同容器、输出等节点共 68 个，另有 9 个官方模板。数字由 `python tools\doc_reconcile.py` 随时核对，避免文档和代码脱节。

**Q8.2　「传统平台」工作台和流程图有什么区别？**
工作台用来单算子试跑和组合链验证（快速看效果、调参数）；流程图用来产线级编排（多分支、逐图执行、结果合并、打包分发）。两者共用同一套算子和端口定义。

**Q8.3　自定义算子安全吗？**
自定义算子会在本地用 `exec` 执行你写的脚本，并有 AST 白名单（只允许 import numpy / cv2 / math / statistics，禁双下划线属性，限制 builtins）。但这是防误用的受控环境，**不是用来对抗恶意代码的沙箱**。不要运行来源不明的流程 JSON 或算子包。

**Q8.4　外部算子（HALCON / VisionMaster）还能用吗？**
外部算子采用插件后端：仓库内置一个 OpenCV 展示后端（常见算子名可直接运行），真实厂商 SDK 由使用方按 `ExternalEngine` 接口实现并注册，节点和流程无需改动。仓库不再分发任何厂商适配器或 SDK 文件。

**Q8.5　`.xvap` 怎么用？**
「打包流程」把流程 JSON 和所选模型封进单个 `.xvap`（明文容器）；在另一台机器「解包流程」即可得到流程和「流程模型/」目录，模型引用会自动改成本地路径；推理服务也能直接加载 `.xvap` 作为常驻流程。

**Q8.6　流程跑起来某个节点失败？**
节点异常会被隔离：该节点标红，下游标记 skipped，独立分支继续运行。看工作台或流程图右下角运行日志里的节点级报错，逐节点试跑定位参数问题。

---

## 9. 开源与许可

**Q9.1　项目是什么许可？能商用吗？**
本工程为 AGPL-3.0；训练链路依赖 ultralytics（AGPL-3.0）。AGPL 允许商业使用，但**通过网络对外提供服务时需要履行源码开放义务**。如需闭源集成，请自行评估 ultralytics 的企业许可方案。

**Q9.2　第三方组件与论文引用在哪登记？**
`THIRD_PARTY_NOTICES.md`（组件、许可、用途）和 `CITATIONS.md`（论文出处）；许可全文在 `licenses/`。

**Q9.3　可以提交 PR 吗？**
欢迎。贡献以 DCO 1.1 签署为准（`git commit -s`）；PR 模板要求声明第三方代码来源。第三方代码准入规则和污染协议见 `CONTRIBUTING.md`。

**Q9.4　发现安全问题怎么报？**
不要开公开 Issue。走 `SECURITY.md` 里的私下渠道（GitHub Security Advisories 或邮件），附复现步骤和环境信息。

**Q9.5　文档在哪、怎么保证不过期？**
阅读顺序是 `README*` → `docs/quickstart*` → 本 FAQ → `CHANGELOG*`。算子数、模型数等由 `python tools\doc_reconcile.py` 自动核对，避免文档和代码脱节。
