# Changelog

本文件记录 XC视觉多功能平台的显著变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

English changelog: [CHANGELOG_EN.md](CHANGELOG_EN.md)

## [0.9.0] - 2026-12-29

> 主题：Linux 原生运行支持 + 打包现代化（pip/wheel 单一发行包）+ 全库评阅加固收口。

### 新增

- **Linux 原生运行支持（Ubuntu 22.04 / 24.04 x86_64）**：新增 `install.sh` / `run_main.sh` / `scripts/run_*.sh`（LF）与 `xccv.desktop` 模板，apt 依赖提示、缺包预检与一键安装；Tauri 十平台壳支持 Linux 构建（WebKitGTK/AppIndicator 等依赖清单、PNG 图标，CI `linux-shell` job 经 xvfb 跑十平台自检）；壳进程生命周期 POSIX 化——服务子进程独立进程组、`PR_SET_PDEATHSIG` 父进程监护（经常驻派生线程发布，避免监护线程退出误杀服务）、非 Windows 回退 `python3`；Linux 任务栏图标经 hicolor 图标与 `.desktop` 条目落位；托盘适配 AppIndicator（左键弹菜单、创建/卸载串行化）；灵动岛输入区域按胶囊/面板矩形设置（透明区点击穿透到下层应用）、无合成器环境降级不透明胶囊；前端路径统一 `joinPath()` 并新增"禁反斜杠拼路径"静态门；引擎 Linux 适配——TensorRT 改持 `libnvinfer.so` 定位（`TENSORRT_DIR` → 权重目录 → venv → `tensorrt_libs`，含 `LD_LIBRARY_PATH` 与 ctypes 预加载）、ONNX Runtime Linux GPU 口径写入规范文档、DataLoader fork 安全用例；推理服务新增 systemd 部署（`install_service.sh` 生成加固单元：`Restart=on-failure`、`NoNewPrivileges`、`ProtectSystem=full`、日志落 `platform_data/logs/`，Windows NSSM 脚本保留）；C# 测试平台在 Linux 隐藏入口并给出说明；新增 Linux 发行物打包与校验工具（源码 + 预编译十平台壳 `tar.gz`，含必需文件/脚本格式/无缓存残留校验）。
- **安装器自动准备构建工具链**：缺 Node 时自动下载矩阵版本（官方源 → npmmirror 回退、SHA-256 校验、落 `platform_data/tools/node/`，可 `--no-download-node`/`--node-mirror`）；缺 Rust 时询问是否 rustup 安装（可 `--install-rust`/`--no-install-rust`）；Linux 构建前预检 `cc`/`pkg-config`/Tauri 开发库并给出准确 apt 命令，cargo 失败按日志识别缺链接器/缺系统库/缺 MSVC 并打印日志尾部。
- **pip / wheel 发行形态（单一发行包）**：`pyproject.toml` 成为唯一构建入口（hatchling，动态版本），一条命令产出 sdist + wheel；基础依赖随包（numpy/OpenCV/Pillow 等 8 项钉版），深度学习与服务栈走 extras（`torch` / `web` / `dev`）；`xccv` 与 `xccv-engine` 双命令行入口随包；安装态路径三形态解析（开发态源码树 / 桌面发布态应用根 / pip 安装态数据根），运行数据（日志/项目/权重/服务配置）统一落数据根——`XCCV_HOME` → Windows `%APPDATA%\XCcv`、Linux `~/.local/share/xccv`——绝不写入 venv/site-packages；权重目录经应用桥接注入引擎，落数据根 `weights/`；`xccv doctor` 环境自检；wheel 内容断言门（引擎源码全量随包、权重二进制零混入、包数据必含、依赖钉版对账、双入口）；CI 新增四 job：wheels（构建 + 内容断言 + sha256 上传）、install-smoke（Windows/Linux 干净安装 + CLI/服务健康探测）、installed-contract（安装产物七项契约）、offline-wheelhouse（基础依赖 + web 范围离线安装冒烟）。
- **引擎与平台命令行**：`xccv-engine predict / eval / export`（引擎推理、数据集评估、模型加速导出）与 `xccv version / doctor / service / bridge / shell` 随包可用；新增《引擎 API 与 CLI》文档（中英）覆盖安装形态、公共 API、双 CLI 与 CI 矩阵；FAQ 补离线 wheelhouse 配方（中英）。
- **版本单源自动化**：新增 `tools/sync_version.py`（`--check` / `--set`）——`xccv/__init__.py::__version__` 为版本单一来源，一键同步前端 mock 与十平台 Tauri 配置 / Cargo 工作区；文档对账门扩展全载体版本校验与 wheel 工程对账。
- **容器镜像（可选附录）**：新增 `docker/Dockerfile`（单 wheel 安装 + 数据根卷 + `/v1/health` 健康检查，torch 可选）。Linux 部署主口径为原生安装 + systemd，容器按需采用。

### 变更

- **版本**：0.8.11 → **0.9.0**。
- **入口统一**：平台入口映射单一来源化（`xccv/entrypoints.py` 纯标准库），根 `run.py` 改薄包装与启动器共用；新增 `xccv` 平台 CLI（version / doctor / service / bridge / shell）。
- **数据集统计归属引擎**：实现唯一定位于 `xccv.engine.dataset.stats`，训练装配、剪枝子进程与桥命令三方共用（剪枝子进程零应用层反向依赖，AST 审计进门禁）。
- **权重下载脚本可判定**：全部家族下载失败时以非零退出（脚本化/CI 可判定缺权重）；单一家族的非预期异常不再中断其余家族。
- **权重哈希审计按注册表枚举家族**：新增权重家族自动纳入哈希审计，不再依赖硬编码清单。
- **静态检查范围扩展**：mypy 覆盖扩展至 `xccv/training` 与 `xccv/jobs`；界面策略扫描覆盖 `.ts` / `.tsx` 并清除 Qt 时代死策略；文档对账门对声明数字做命中数断言（删声明绕过即报红）；i18n 审计词表读取失败即违规（fail-closed）。

### 修复

- **Linux 真机反馈**：
  - **训练无轮内进度、停止拖死后被强杀**：Linux fork 的 DataLoader 子进程在 `multiprocessing` 启动时关闭 stdin，与父进程 stdin 监听线程持有的缓冲锁相撞而永久死锁（Windows spawn 不复现）；stdin 监听改 `select` + 原始 fd 读取，训练子进程接入文件日志与异常钩子；R-CNN/分类/OCR 停止请求逐批检查并在停止时跳过整轮验证、逐图统计与混淆矩阵；YOLO 中途停止通道修复（trainer 解析兼容、批级定时停止、trainer 未就绪轮询等待）；
  - **桥连接失败提示不可诊断**：握手失败文案附关闭码与原因，服务端记录来源；壳侧把回环地址并入 `no_proxy` 防代理劫持本地 WebSocket，并记录桥进程意外退出；
  - **托盘与任务栏**：AppIndicator 下托盘同 id 重复导出防抖；任务栏图标经桌面条目匹配落位；
  - **缺陷合成 WebKitGTK 渲染**：Worker 渲染后以 ImageBitmap 回传主线程普通画布贴图，消除缩放/拖动闪烁；掩码/彩色层改脏矩形增量同步；悬停不再整帧重绘；会话令牌随解码请求携带；
  - **训练跨卡停止与灵动岛**：灵动岛悬停判定范围修正并支持点击穿透；窗口尺寸展开/收起仅改高度。
- **全库评阅加固（安全与正确性）**：
  - **闸门与泄漏**：作业运行器对非 dict JSON 行守卫、闸槽独立释放、退出前尾行排空；流程临时目录纳入闸内管理；
  - **模型加载信任边界**：torch 权重加载加容器格式闸门（非容器对象拒绝并给安全指引）；`.xvap` 内嵌模型与外部模型同口径加载并浮出提示；服务端拒绝上传流程携带输出目录参数（封堵任意路径写入）；
  - **自定义算子安检落地**：属性访问链白名单修改区 + 默认拦截、`np.load` 强制关 pickle、单算子执行截止兜底、单坏算子隔离登记、热重载失效会话缓存；
  - **训练与评估正确性**：异常检测标定改按图留出（留出图不入训练库）；分类/R-CNN 首轮评估前停止不再把未评估权重记为 best；ONNX 插件置信度/IoU 改哨兵传参（清单值生效）；插件清单缺模型键校验期拦截、注册表扫描逐插件隔离；TensorRT 检测 IoU 落 RoI 头与 `.pt` 同口径；数据健康尺寸离群统计 zip 错位修正；分块推理实例掩码按 NMS 保留块整幅贴回，掩膜二值化按 dtype 分口径（布尔/浮点/整型）；
  - **持久化原子性**：状态/偏好/台账/复判/标注等 12+ 处裸写点统一原子写（临时文件 + 原子替换），标注标签改写带备份；
  - **并发与竞态**：训练互斥锁改 OS 级守护（读-判-删窗口串行化）+ PID 复用识别；切图排队合并方向修正；SAM 嵌入带进程代次守卫（服务重启后旧代次拒绝）；推理服务模型卸载与响应构建竞态消除；
  - **门禁可信**：i18n 审计词表失败即违规；文档对账数字断言首战即抓到英文 README 声明漂移并修正；
  - **前端一致性**：保存窗口内新编辑不清脏标记；百宝箱确认基于预览时冻结参数；标注目录列表/复盘详情/流程页列表三处乱序响应守卫；批量预标注前自动保存失败即中止；训练项目窗双解码修正；
  - **服务面**：404 路径标签归一 + 指标序列数上限；mock 传输加开发态守卫；探针日志剥离令牌；桥命令权限表补齐（自检/灵动岛输入区域）；WebSocket 解码与缺陷合成重活下放线程池；缺陷合成请求体上限中间件；部署服务子进程 POSIX 独立进程组；桥下行队列背压（事件优先丢弃、响应丢弃补发补偿错误）；反代拓扑收口（经可信代理的非回环实际客户端出现即整体关闭任意路径放行）；跨机错误脱敏补全（盘符/UNC 跨空格、POSIX 顶层目录扩展）。
- **全库评阅加固（健壮性与一致性）**：
  - **作业链路**：看门狗采样加进程身份双校验（防 PID 复用误杀无关进程）；stdout 队列有界化（慢消费者不再无限堆积）；标注内容缓存限量淘汰；SAM 编码参数快照随代次缓存（编码/解码参数不匹配防护）；预标注 sidecar 原子写；训练记录 history 元素类型过滤；项目文件损坏按失败留档、删除失败不再静默成功；导出非法尺寸参数不再静默忽略（告警事件）；推理临时权重文件泄漏修复；控制通道非管道输入降级处理；
  - **模型工具 / 流程图**：大目录枚举先截断后排序；新建流程文件同秒防覆盖；打包覆盖旧包前备份；流程模板列表缓存；会话图键重复计算消除；画布流程保存原子化；
  - **引擎**：空流程文件返回 None 契约兑现；`.engine` / `.ovir` 后缀判定大小写统一；损坏 `.ovir` 报中文重导出指引；加速容器元数据损坏时剥离头字节再回退（不再把带容器头的整段当引擎字节）；ONNX 输出形状判定防"锚点数恰等于类别数+4"误判；OCR 训练缓存清理时机修正并统计截断目标数；免训练范式训练完成事件不再双触发、图像 z 分数取值语义如实声明；分块 NMS 输出按置信度降序；DINO 骨干指纹改分块哈希（不再整文件读入内存）；
  - **数据 / 流程图**：切图导出缺图回退条件修正（并防 `None` 崩溃）、逐图只解码一次、编码失败不再产出孤儿标注；视频抽帧句柄 `finally` 释放、灰度帧哈希兼容；labelme `imagePath` 目录边界校验（防数据集外读取）+ 单坏标注扫描容错；数据集指纹遍历不跟随目录连接点与符号链接目录（防 pnpm 链接网成环悬挂）；增强随机性统一随种子（高斯噪声受控）+ 未知增强算子可读报错；流程连线格式前置校验；指标分数/框数长度校验；批量统计对畸形检出容错；重映射/过滤算子三列表长度对齐；滞回状态按节点实例隔离；列表算子禁止自引用；`.xvap` 短文件可读报错、重名成员拒绝、读取前尺寸预检、解包覆盖前备份；自定义算子定义原子写；流程结果落盘目录约束与原子写；结果 CSV 表头事务化；节点注册表读写锁；标签删除跨盘符备份兜底；
  - **前端 / 壳**：关闭 `withGlobalTauri`（收窄 IPC 暴露面）；生产交互路径调试日志清除；开发态异步监听泄漏修复；死代码导出清除；文件树读屏文案本地化；测试画布滚轮阻止默认滚动；批量结果目录名本地化；训练图表按需序列化；标注形状调序后隐藏/选中态重映射；打开失败可重试；训练起始时间改 epoch 存储（非 en/zh 区域不再显示 `—`）；壳日志文件句柄复用并对页面可控文本做换行净化；端到端测试专用入口移出生产源码目录；
  - **服务 / 桥**：服务 WebSocket 握手加 Origin 校验、首帧类型校验与连接数上限；模型加载加并发闸（并发请求不再绕过容量上限）；数据工具强制显式确认（漏传确认字段不再执行删除/搬移）；图片/标注打开加像素与体积护栏；缺陷合成目录枚举不再经 glob（白名单边界收紧）、响应头文件名按 RFC 5987 编码、原始像素长度校验返回 400；流程会话路径比较按平台大小写语义；
  - **错误指引**：CUDA 相关错误归因优先级修正（先匹配具体症状，避免一切 CUDA 报错都被建议"减小 batch_size"）。
- **收口清理**：交付源码注释统一"需求 / 实现 / 使用"三段式，清零内部开发编号与过程性注释；退役数据集统计兼容层（实现唯一定位于引擎包）；清理退役目录白名单残留与工具链陈旧引用；沿袭注释与历史条目的内部轮次词、开发机目录指向清零。
- **`xccv-engine` 命令行版本输出**：`xccv-engine version` / `--version` 误显示 `0.0.0`（仍按旧发行名 `xccv-engine` 查找元数据，单一发行包后发行名为 `xccv`、引擎版本与主包同源）；改为读取包内版本单源，输出与 `xccv` 一致，并补版本一致断言锁。
- **服务 / 桥 / 引擎 / 壳增补加固**：
  - **服务面**：上传流程拒绝携带任意路径型参数（按节点定义的 path 参数类型识别 + 未注册节点按 `path`/`*_dir`/`*_path` 命名兜底，模型引用收口到本次解包目录内）；流程 / 模型加载锁等待超时返回 429（附 Retry-After）；服务 WebSocket 握手首帧限时（防未鉴权连接占满连接槽）；systemd 单元模板变量加引号、日志改 journald，服务安装脚本校验用户/端口参数并以服务用户身份创建运行目录（防 root 目录权限导致的重启循环）；
  - **桥与缺陷合成**：桥下行队列背压优先保留终态事件与 EOF 哨兵（仅剩哨兵时放弃本次入队并告警）；桥 / 缺陷合成状态文件以 O_EXCL + 0600 原子落盘（消除短暂可读窗口）；缺陷合成 SAM 分段缓存与推理整体加锁（消除并发双载），重负载端点改同步处理、并发交线程池承担；
  - **引擎与流程**：`.xvap` 包名净化防解包写穿（`..xvap` 等非法名拒绝并报错）；内嵌模型导入提示贯通服务与流程页浮出；自定义算子守卫补齐（`import *`、下划线成员、模块型成员导入与守卫内槽全拦截，裸模块不可回取）；自定义算子超时后清空输入引用、游离标记写入会话共享键表（复合算子子上下文同样生效）；`xccv-engine` CLI 参数校验收紧（imgsz 解析、conf/iou 阈值 0..1、`--half` 布尔解析）；视频抽帧结束必释放采集句柄；原子写支持多线程并发（临时名含线程/随机段，Windows 共享冲突短重试）；目录遍历统一入口不跟随目录连接点与符号链接目录（防环悬挂）；CSV 锁目录按用户隔离（0700 + O_NOFOLLOW + 归属校验 + 双端 30s 超时）；TensorRT 运行库按依赖序预载；
  - **桌面壳与前端**：宿主平台识别改用桥自举权威值（不再依赖浏览器 UA，修复自动化浏览器环境下的误隐藏）；流程壳恢复 `withGlobalTauri` 并在页面加载日志剥离 URL 片段（会话令牌不落日志）；服务进程退出后按进程组回收（防引擎工作进程残留）；服务状态文件优先落 `XDG_RUNTIME_DIR` 并带随机段防预置冲突；壳日志首写失败后自动重开；自检模式不再写桌面快捷方式；灵动岛窗口拖拽缩放后同步输入区域；托盘菜单重建入队串行（消除与安装竞态）；流程解包完成浮出导入提示；模型工具预览丢弃过期响应（参数已变不回填）；自定义算子组合 JSON 报错文案本地化；
  - **CI 与打包工程**：工作流补最小权限声明与并发取消；Rust 工具链钉版（`rust-toolchain.toml` = 1.100.1）；linux-shell 依赖全钉版并补 `python-multipart`；wheelhouse 步骤去重；sdist / wheel 构建零容忍排除点文件 / 日志 / 密钥类文件（git 受控清单优先）并输出 SHA256SUMS.txt；Linux 发布包 gzip 头 mtime=0（字节可复现）；SECURITY 支持线由版本单源自动派生；`xccv[torch]` extra 不再裸钉 torch/torchvision（按显卡官方源安装，见 README 版本矩阵）。

### 移除

- **评阅确认的死代码**：弃用的损失变体与无调用点的掩码投影函数（投影逻辑统一走单一实现）、流程区域解析旧函数、前端死导出、Qt 时代死检查策略、数据集统计兼容再导出层。

### 验证

- 版本全载体一致为 **0.9.0**（`xccv/__init__.py` / mock / 十平台 Tauri 配置与 Cargo 工作区，`tools/sync_version.py --check` 全绿）；
- 全量 `run_tests` **36/36 PASS（failed 0）**（最慢 `test_trn_industrial` 45.6s）；web 四门（typecheck / lint / build）通过，E2E **103/103 passed**（1.6m）；`cargo build --release` 十平台壳重建通过并内嵌新前端产物；
- 静态门全绿：`policy_lint` / `doc_reconcile`（含 wheel 工程与版本全载体对账）/ `qt_free_scan` / `i18n_audit`（阻断门 OK）/ `run_lint` / `check_weight_hashes` / `compileall`；文档相对链接 118 条 0 断链；
- 产物：`build_wheels` 全链绿——wheel `xccv-0.9.0-py3-none-any.whl`（287 成员，引擎随包、依赖=基础钉版、双入口）+ sdist `xccv-0.9.0.tar.gz`（293 成员），wheel 由 sdist 复构建、内容断言全绿；**安装态契约模拟 PASS**（wheel 安装至 site-packages 布局后，版本单源 / 引擎公共 API / 安装态数据根落位 / 双 CLI 入口等七项契约全过）；
- 开源树同步 + 树侧静态门全绿 + 发布包 `XCcv-Platform-src-0.9.0.zip` **767 成员**（推送面源码 755 + 10 个预编译壳可执行文件 + 2 份项目简介排版 docx；`*.bat` 成员 CRLF；开发者向文档 / 权重 / 前端构建树零成员；246 个 `.py` 成员逐一密文探针 clean；全成员 SHA-256 对账与版本断言通过）。
- 发布形态：源码包与 wheel / sdist 均为 GitHub Release 附件；预编译壳 exe 与项目简介 docx 不入 git 库。

## [0.8.11] - 2026-12-23

> 主题：桌面壳整体替换为 Tauri + Qt 代码彻底退场 + 单虚拟环境并一。

### 新增

- **Tauri 桌面壳承载全部十个平台**：新增 Tauri 2 + WebView2 桌面壳 `xccv/webapp/src-tauri`（共享核心库 `xccv-shell` + 十个平台应用包），每个平台独立可执行文件并带独立产品名、单实例标识与内嵌图标：`XCcv.exe`（主界面）、`XCcvAnnotation.exe`、`XCcvTraining.exe`、`XCcvTesting.exe`、`XCcvTools.exe`、`XCcvDefectGen.exe`、`XCcvDeploy.exe`、`XCcvModelLoad.exe`、`XCcvCSharp.exe`、`XCcvFlow.exe`；任务管理器名称按平台区分，任务栏与资源管理器使用各平台图标。窗口为无边框并将标题栏交由网页自绘（拖拽区 + 最小化/最大化/关闭；主界面并入顶栏，独立窗口为顶部标题栏，流程画布与缺陷合成页由壳注入同款标题栏）；壳进程启动即拉起并监护 Python 服务（桥宿主或缺陷合成服务），退出时经作业对象整体回收，不留残留进程；同进程多窗口承载训练项目、实验对比与工具箱子窗（已开则激活），部署三模块与流程图编辑器为独立平台进程；推理服务窗关闭缩到托盘（显示 / 灵动岛开关 / 停止服务 / 退出），托盘右键菜单保持展开、左键恢复窗口，托盘退出与停止服务彻底结束平台进程与后台服务；灵动岛为置顶悬浮胶囊（悬停展开快捷面板，位置随共享偏好记忆）；按平台单实例并向已开窗口转发二次启动参数；各平台可执行文件支持 `--selftest` 自检。
- **回环 WebSocket 桥通道**：新增零 Qt 桥宿主 `xccv/bridge/ws_server.py`，一窗一连接承载请求、响应与事件推送，令牌与页面来源校验、健康探测、跨进程主题/语言联动；前端传输收敛为 WebSocket 与模拟两种，开发态由 Vite 同源代理直连，桌面壳内经 IPC 获取端口令牌连接；桥命令 **111** 条（新增 `flow.canvas`）。
- **缺陷合成与流程画布零 Qt 入口**：缺陷合成服务新增 `xccv/defectgen/server.py`（端口优先固定以保持浏览器存储来源稳定，会话令牌经地址片段交给页面）；旧版流程画布页的 Python 侧改为 `xccv/modeltools/canvas_bridge.py`（新建/打开/保存/打包校验/选模型/运行/快照/预览经回环桥往返，文件选择与提示框由页面侧完成），页面传输层按壳环境自适应。
- **发布包附带预编译桌面壳**：发布压缩包在 `xccv/webapp/src-tauri/target/release/` 原路径附带全部十个平台预编译壳可执行文件（前端产物内嵌其中），解压安装即可使用，无需 Node/Rust 工具链；壳可执行文件不入 git 仓库，源码克隆形态由 `install.bat`/`setup_env.py` 检测缺壳后一键构建（先构建前端产物再执行 `cargo build --release --workspace --features custom-protocol`）。
- **文档体系重撰与双语合并**：项目简介按 V0.8.11 现状全量重撰，中英双语 Markdown 版入仓库（`docs/项目简介.md` / `docs/项目简介_EN.md`），排版 docx 版与桌面可执行文件同口径只随发布压缩包分发、不入 git；使用文档、操作流程手册与跨机部署指引三合一去重为中英双语的 `docs/使用手册.md` / `docs/使用手册_EN.md`（旧六份文档删除）；更新 19 张平台界面截图并重绘端到端流程与总体架构示意图；README、FAQ 与快速上手的文档索引同步。
- **功能示例**：README 中英新增公开数据集 KolektorSDD 的标注 → 训练 → 测试完整闭环示例（数据获取与许可、参考训练参数与参考效果、操作 GIF 演示），`CITATIONS.md` 补充该数据集的学术引用；示例配图压缩后入库以控制仓库体积。

### 变更

- **单虚拟环境**：依赖清单合并为 `requirements.txt`（移除 `requirements-engine.txt`），`install.bat` / `setup_env.py` 只创建一个 `venv`；`python_path.txt` 为唯一解释器指针（`python_engine_path.txt` 退役）；`app_paths.engine_python()`、环境体检、测试运行器、文档对账、CI 与 README 中英统一为单环境口径；CI 去除 Qt 系统库与无头环境变量；`tools/qt_free_scan.py` 不再保留依赖/安装文件排除清单。
- **启动链与安装器**：启动脚本与 `launcher.py` 默认拉起对应平台桌面壳（主界面、标注、训练、测试、模型工具、推理服务、缺陷合成、流程图编辑器、模型加载、C# 测试），无头 `service` 入口保留；`setup_env.py` 的 Web 前端与壳构建收敛为按需步骤（预编译壳齐全即零动作，缺壳才构建，`--skip-web` 仅用于无头场景）；`env_check.py` 对前端产物按预编译壳状态给出可选提示。
- **版本**：0.8.10 → **0.8.11**。

### 修复

- **流程图编辑器按钮点击无反应**：生产壳内容安全策略不允许内联事件属性，旧版流程画布页的页签、顶部按钮、日志/属性/区域绘制按钮点击被全部拦截；改为脚本内 `addEventListener` 绑定，并补静态扫描与浏览器交互回归。
- **模型工具与百宝箱卡片布局**：卡片网格解除固定三列与固定卡宽（改自适应列宽），宽屏显示更多列、窄窗不横向溢出；为百宝箱及各壳子窗补齐最小窗口尺寸。
- **全平台英文提示与流程画布可读性**：其它平台宿主在语言偏好变化时刷新翻译缓存，桥响应与事件出口统一补齐动态错误和提示文案；流程画布词表先于节点库到达并在语言切换后重建节点/面板，补齐英文词条；节点按实际字体量测宽度，长英文标题与控件不再相互遮挡；推理服务灵动岛加宽并对长文本、URL 与模型列表做溢出保护。
- **托盘右键菜单与服务窗焦点**：托盘单击回调按按键过滤（仅左键恢复窗口），右键菜单保持展开、不再一闪而过并直接打开推理服务界面。
- **全新安装环境无法建立 WebSocket 桥连接**：依赖清单补齐 `websockets`（uvicorn 的 WebSocket 协议实现）；此前清单仅含裸 uvicorn，全新装机上桥宿主虽能启动但握手必然失败，已由解包发布包的全新安装实测闭环。
- **流程画布在桌面壳中加载报错**：LiteGraph 内置节点注册在加载期用 `Function()` 动态构造节点类，被桌面壳严格内容安全策略拦截并导致页面报错与壳自检失败；改为等价的零 `eval` 构造器（`buildNodeClassFromObject` / `wrapFunctionAsNode`），并补静态守卫锁。
- **CI 前端任务的 pnpm store 缓存对齐**：新增根级 `.npmrc`（与 `xccv/webapp/.npmrc` 同口径，`store-dir=~/.xccv-pnpm-store`），使 CI 的 pnpm store 缓存探针与实际安装路径一致，缓存保存不再失败。

### 移除

- **Qt 界面与壳物理清除**：删除全部 Qt 窗口/壳模块（主界面、各平台窗口、独立 Qt 标注窗、冻结 Qt 页、`bridge/qt_host.py`/`web_shell.py`/`web_platform.py`、`xccv/vc_runtime.py`、Qt 工具与快照锁、旧图标脚本及遗留备份文件）；启动器只保留桌面壳键与无头 `service`。
- **`labelme/` 目录移除**：整目录物理删除（含其 GPL 许可文本与第三方声明条目）；标注数据契约保持 labelme 兼容 JSON。
- **Qt 测试与守卫清理**：测试模块 63→**36**（删除仅覆盖 Qt 的 27 个模块，无 Qt 逻辑保留在既有中性模块）；新增 `tools/qt_free_scan.py` 交付源码零 Qt 残留扫描门并接入 CI 与 `test_arch_closure`；`run_tests`/`env_check` 去除 Qt 预载与探测。
- **双环境文件退役**：删除 `requirements-engine.txt`、`python_engine_path.txt`；`venv-shell` / `venv-engine` 合并为单一 `venv`。
- **webapp 兼容垫片与旧传输移除**：删除 `cssCompat.ts`、`bridge/qt.ts`、`bridge/none.ts`；Vite 移除 `chrome80` 降级、经典脚本与 qrc 注入插件（标准 ESM 单入口 + 独立 CSS）；`BridgeKind` 收敛为 `ws | mock`，移除 `unavailable` 状态与 Qt/QWebChannel 词表；流程画布与缺陷合成移除 `window.qt`/QWebChannel/旧内核兼容分支（保留后端解码兜底）。
- **旧操作文档删除**：使用文档、操作流程手册、推理服务跨机部署指引共六份中英文件由合并后的使用手册取代。

### 验证

- 版本号 `xccv/__init__.py` / `pyproject.toml` / mock / Tauri 工作区（`Cargo.toml` 与十个平台应用配置）一致为 **0.8.11**；前端构建 dist `index-Cd-_15rs.js`；
- 测试规模：Python 测试模块 **36** 个（33 领域模块 + 3 行为锁）；端到端界面回归 **103/103**（18 个 spec）；全量 `run_tests` **36/36 PASS（failed 0）**；`policy_lint` / `qt_free_scan` / `doc_reconcile`（59 算子 / 68 节点 / 14 模型）/ `i18n_audit` / `run_lint` / `check_weight_hashes` / `compileall` 全绿；
- 桌面壳：十个平台可执行文件构建通过并完成自检；解包发布包的全新安装实测通过（安装后探针 12/12），发行包快路径与源码克隆一键构建路径双路实测通过；
- 发布交付：发布压缩包成员与源码工程逐文件 SHA-256 对账一致、零密文、bat 全 CRLF、权重与前端产物零成员；文档相对链接自检 0 断链。

## [0.8.10] - 2026-12-19

> 主题：标注平台 Web 化 + labelme 一次性退役（Web 独立标注工作台成为唯一用户入口）。

### 新增

- **标注平台 Web 化（独立 Web 标注工作台）**：
  - **独立平台窗口**：新增 `xccv/annotation/annotator_web_window.py`，以独立 Web 平台窗（`route=annotate`，1520×940）承载标注平台；主界面标注卡、训练信息页跳转与启动脚本统一只走 `annotation` 键；数据集参数经查询参数/单实例事件透传并支持热切换；旧 Qt 标注入口降级为隐藏回退键 `annotation_qt`（不进 UI，V0.8.11 删除）；`labelme/` 本版保留为 labelme JSON 格式兼容层与测试参照（V0.8.11 物理移除）；
  - **三栏布局与控制台**：左可收缩数据集树（真实嵌套目录、自然排序、搜索、已标注/未标注筛选、勾选=已标注徽标、`[OK]` 徽标、右键「展开全部目录/全部收起」）；中 Canvas 2D 画布（顶部悬浮胶囊工具条 + 底部状态栏：分辨率/缩放/坐标/RGB 实采样/当前工具/保存态）；右可滑动卡片控制台（显示设置/文件操作/标签列表/统计信息/标注列表/类别筛选/标注设置七卡，支持折叠、关闭、添加组件与布局偏好持久化；卡片注册表可扩展）；
  - **画布与交互**：Canvas 2D 自研渲染（图像层/叠加层离屏缓存、rAF 合并、屏幕外不渲染、顶点圆形随类别线色、质心标签置顶、平移/缩放按位移与低质量变换复用位图）；矩形/圆/直线两段式点击（草稿预览按形状语义绘制，最小尺寸按直线长度/圆直径/矩形最小边判定）；多边形逐点、双击/点回首点闭合、右键撤点；顶点拖拽、Alt+点击边插点、Alt+Shift/Backspace 删点、Ctrl 多选拖动；滚轮锚点缩放（1.1/0.9）、左/中键平移；适应窗口/适应宽度/1:1 与打开图片缩放方式；灰度/亮度/对比度仅显示层滤镜；
  - **编辑与数据**：撤销/重做栈 ≥100 步；Ctrl+C/V/D 复制粘贴重复；A/D 上一张/下一张与 Ctrl+Shift 复制标注到下一张；隐藏标注（T/V）；未保存守卫（默认自动保存；关闭后切换弹「保存并切换/不保存/取消」）；类别新增/行内重命名/两段式删除（级联更新形状并可撤销）；行内标签选择器（搜索+候选+新建，支持中文输入法组合态回车）；标注结果自动保存为 labelme 兼容 JSON（`imageData=null`、原子写、`classes.txt`/`label.txt` 同步）；按内容判定已标注（空标注保存删除 sidecar JSON）；保留图片级 `flags` 与未知顶层字段 round-trip；损坏 JSON 自动隔离为 `.corrupt` 并提示；归档到类别子目录与设为 OK 目录；`Ctrl+S` 保存失败显示错误并保持未保存态；
  - **桥命令族**：桥命令 94→**109**：新增 `annot.list/open/save/classes/archive/ok_dir`（纯文件层 `xccv/annotation/annot_store.py`，零 Qt、零 labelme 导入）、`sam.models/encode/decode`（SamSession 转发 + 嵌入 token 缓存）、`anno.batch_start/cancel`（后台批量预标注线程）、`annot.prefs_get/prefs_set`（键位与 AI 偏好合并落盘 `platform_data/annot_prefs.json`）、`sam.params`、`annot.smart_single`；事件 `annot.saved`/`annot.open_dir`/`sam.ready`/`sam.backend_changed`/`sam.progress`/`anno.progress|done|failed|cancelled`；`commands.json` 重生成 109 条；
  - **国际化与样式**：标注域独立 i18n 命名空间（`locales/{zh,en}/annotate.json`，中英对齐）；`annotate.css` 只认设计令牌（零写死色、字号≥15px）、浅/暗双主题与 1520×940 / 1280×780 双断点三栏布局。
- **AI 智能标注**：
  - **S 键智能多边形（SAM）**：`sam.encode` 按图+模型缓存嵌入，左键正点、Alt+左键负点、右键撤销锚点、双击/Ctrl+左键/Enter 完成；悬停实时预览节流与缓存、待提交轮廓叠加显示；无默认类别时提交前弹行内标签选择器；编码/解码失败显示 AI 横幅并解锁重试；始终按整图正/负点提示词解码（`sam.params` 收敛为 `mask_threshold/pick/device/half`）；
  - **B 键画笔塑形**：笔划栅格化后与相交形状合并或新建多边形；右键拖动擦除（轮廓提取阈值 160 去除抗锯齿残片）；掩码轮廓追踪与 RDP 简化在 inline Web Worker 执行（主线程回退）；`[`/`]` 调整笔宽；单步撤销；画笔粗细圆环实时跟随光标；待提交区域在标签选择期间以青色虚线 + 半透明填充显示；轮廓始终按 `max(1.5, 0.004×周长)` 简化，细线退化回退包围矩形；
  - **L 键单张智能标注**：未选权重时先选择并记入 AI 偏好，调用 `annot.smart_single` 追加形状并并入类别，显示结果通知；
  - **目录批量预标注**：文件操作卡入口，配置弹窗选择权重（记忆偏好）与「跳过已标注」；对数据集根目录第一层图片批量推理写标注（不含子目录）；顶部进度横幅实时显示进度/当前图片并可取消；完成后刷新文件树勾选，当前图被批量写入时自动重开；
  - **SAM 权重自动下载**：选中未下载的 SAM 档位后首次使用不再直接报「权重缺失」，由统一运行时下载器自动补齐（多源/超时/校验与训练链路一致），期间 AI 横幅显示下载阶段与百分比进度，下载完成后继续编码并刷新档位可用性；失败给出网络/手动放置指引；训练平台各族预训练权重同样自动下载；
  - **设置中心**：标注平台左上角齿轮（文件树收起态侧轨亦保留）；「控件绑定」页签 32 项动作支持点击捕获改键、冲突提示、Esc 取消、恢复默认（默认键对齐原版配置，快捷键全量改读绑定表）；「AI 标注」页签配置 SAM 模型/设备/半精度/候选/掩膜阈值/轮廓简化/悬停预览/单张权重，保存即写偏好并同步 `sam.params`；AI 复核分组配置复核权重与置信度；
  - **AI 复核（疑似漏标）**：对当前图跑检测/分割权重，未与现有标注重叠（IoU 阈值）的检出列为疑似漏标；结果面板逐条勾选（类别/置信度/位置，默认全选），接受项按模型输出原样入库并并入类别；面板打开期间画布以琥珀虚线候选框叠加显示；
  - **轮廓简化参数**：`sam.decode` 支持 `max_points`/`tolerance`/`largest_only` 并返回多轮廓 `polygons`；`auto_annotate` 增 `mask_to_polygons_ai`/`largest_component`/`simplify_polygon`/`payload_to_shapes`；修复 SAM 引擎子进程请求图像 RGB→BGR 编码通道序（`sam_session._png_b64`）。
- **界面与体验**：全局禁用界面文字选中（双击/拖动不再选中界面文字，含标注文件树 shift+拖动；输入框/可编辑区保留选中）；文件树 A/D 切换或定位到未展开目录内图片时自动展开祖先目录并高亮当前行；移除画布空态操作说明、标签/类别筛选提示行、工具栏快捷键括号等冗余文案。
- **冻结 Qt 页与发布形态**：`xccv/annotation/annotator_window.py`（隐藏 Qt 回退页）登记入 `tools/frozen_pages.json`，冻结 Qt 页共 **七页**（testing / training / deploy / modeltools / data_grid / compare / annotation，只修不增）；`labelme/` 保留为 GPLv3 格式兼容层与测试参照（V0.8.11 移除）。
- **画布引擎决策门**：Canvas 2D 实测（dist 产物，1280×780）：切图→可交互 97ms、平移 60.2fps、缩放 60.1fps、4K 合成连续绘制 60fps → 维持自研 Canvas 2D，不引入 OpenSeadragon。
- **测试规模**：Python 领域测试模块 59 个（另有 `tests/modules` 4 个行为锁模块，共 63 模块；新增 `tests/test_annot_bridge.py`）；E2E 新增 `e2e/annotate.spec.ts` 29 例，全量 **101/101**；`tests/test_webapp_style.py` 纳入 `annotate.css`（零写死颜色、字号≥15px）。

### 修复

- **标注画布多边形命中判定**：多边形选中/拖动按实际区域判定，未落于多边形内部时不再回退到外接矩形（凹口与框内空白区不误选中）；顶点/边半径命中与其它形状口径不变。
- **标注平台 SAM 与画笔**：移除「小目标放大裁剪重解」导致的方窗掩膜（大目标不再出现莫名矩形）；画笔圆环跟随光标、笔划增量贴图不拖慢、轮廓带斜向连接边无像素阶梯；标签选择期间画笔选区可见；
- **Qt 版漏标复核报错**：修复复核结果处理对 `QPointF` 顶点做下标访问导致的崩溃（`'QPointF' object is not subscriptable`）；
- **画布渲染与交互**：圆形/直线草稿按图形语义绘制（不再误画外接矩形），水平/垂直直线可正常提交；无默认类别多边形完成后立即闭合填充；行内标签选择器支持直接输入新标签并修复中文输入法组合态回车被拦截；叠加层缓存纳入视口/hover/live 集合并修复 DPR 二次缩放；`pointermove` 非交互分支统一推送 meta（草稿预览/悬停随鼠标更新）；
- **异常路径反馈**：打开已隔离的损坏 JSON 显示 `.corrupt` 备份与可重新标注提示；`Ctrl+S` 保存失败显示错误并保持未保存状态；
- **训练平台权重下载进度不再占用训练进度条**：选用未下载权重开始训练时，下载进度百分比只作为阶段提示显示；训练进度条按 Qt 原版口径只由轮次/批次计算，轮次开始后清除阶段提示，下载到 100% 不再让进度条卡在终点；
- **pnpm store 不再落到盘符根目录**：`xccv/webapp/.npmrc` 显式把 pnpm store 指向用户目录 `~/.xccv-pnpm-store`，避免安装/构建时在盘符根生成 `.pnpm-store`；新增静态守卫锁。

### 变更

- **标注平台用户入口**：主界面标注卡、训练信息页跳转与启动脚本统一指向 Web 标注平台（`annotation`）；旧 Qt 入口仅保留隐藏回退键 `annotation_qt`（V0.8.11 删除）；`labelme/` 本版仅作格式兼容层与测试参照（V0.8.11 移除）；
- **SAM 设置项收敛**：移除「小目标放大」分组，`sam.params` 收敛为 `mask_threshold/pick/device/half`；
- **移除设置**：标签弹窗预填上次类别设置移除（行内标签选择器交互替代）；
- **版本**：0.8.9 → **0.8.10**。

### 验证

- 版本号 `xccv/__init__.py` / `pyproject.toml` / mock / 版本断言一致为 0.8.10；
- E2E 全量 **101/101**（annotate 29 例）；
- 全量 `run_tests` **63/63 PASS（failed 0）**；`policy_lint` / `doc_reconcile` / `i18n_audit`（webapp 硬编码中文 0）/ `run_lint` / `check_weight_hashes` / `compileall` 全绿。

## [0.8.9] - 2026-12-16

> 主题：功能拓展（平台能力层 / ONNX 后端 / 检测插件 / 分块推理统一）+ 静态检查基线归零与安全加固。

### 新增

- **ONNX Runtime CPU 后端（分类先行）**：新增 `xccv/engine/onnx_runtime.py`
  （torch-free）：`.onnx` 分类模型经 onnxruntime CPUExecutionProvider 推理，
  预处理与 `ClassifierModel.predict` 同口径（PIL 双线性拉伸 + RGB + /255 +
  ImageNet 归一化 + softmax），与 torch 逐类概率最大偏差 ≤1e-4（回归断言）；
  支持内嵌 `xccv.*` 元数据或 `<模型>.onnx.json` sidecar、彩色/灰度、NCHW/NHWC；
  提供 `export_onnx_classifier` 与 CLI
  `python -m xccv.engine.onnx_runtime --export-classifier best.pt --dst best.onnx`；
  `models.load_model` 对 `.onnx` 走 torch-free 后端、`registry.load_model` 同步路由；
  测试平台/服务推理形态展示 ONNX（前端 `form='onnx'` 契约 + 中英词表 + mock）。
- **ONNX 导出接入加速导出 UI 并扩展至 YOLO 检测**：模型加速页新增
  「ONNX 模型（.onnx，CPU 通用）」导出目标（精度仅 TensorRT 可选）；新增统一入口
  `export_onnx_model`，支持分类与 YOLO 检测模型，YOLO 导出内嵌自描述检测元数据
  （输入尺寸从 ONNX 图读取，加载端无需 sidecar/插件清单即可识别）；导出 worker 与
  `tools.export` 支持 `onnx` 后端；规范文档更新 UI/CLI/YOLO 章节。
- **分块推理下沉引擎层统一**：`tiled_infer` 复用切图训练同一窗口起点算法，
  提供 `supports_tiled`/`run_inference` 统一入口（检测分块、非检测回退整图、两段式
  降采样与坐标/掩码还原）；测试平台与部署服务共用同一实现，部署服务非检测任务
  误走分块的问题同步修复。
- **通用 ONNX 检测模型插件**：新增 `xccv/engine/models/onnx_plugins.py`
  （清单校验/注册表/目录扫描/路径匹配/sidecar）与 `OnnxDetectionModel`：
  将 `模型.onnx` + 清单 JSON 放入 `platform_data/onnx_plugins/` 即可免改源码接入
  自定义检测模型；预处理支持 RGB/BGR/gray、letterbox/stretch、scale/mean/std、
  NCHW/NHWC；解码支持 `yolov8` / `yolov5` / `end2end`（含 `box_scale`
  input/normalized/image）、类内 NMS 与坐标逆变换回原图；默认阈值可由运行时
  `conf`/`iou` 覆盖。
- **文档/示例**：`docs/ONNX模型后端与插件规范.md` 与
  `docs/examples/onnx_plugin/`（`plugin.json` + README）。

### 修复

- **生命周期/并发与前端契约修复**：
  - 生命周期/并发：InferSession 旧句柄退出与事件按身份校验（不误清新会话）；
    训练/复盘/A-B 比对/模型工具「先登记后启动 + 失败回滚」，退出按身份清理，
    取消不再误报失败；模型/流程卸载 `retired` 重检与 LRU `last_used`/`_loading`
    回收；训练锁原子写与损坏锁回收，训练子进程管道断开置停止；部署状态轮询
    稳态退出窗口、外部残留服务停止如实返回失败、regen_key 先旧 Key 停服；看门狗
    代次与启动失败不误自愈、terminate 升级 kill；状态栏清理器身份校验；任务运行器
    读线程队列泵（孙进程占管道不拖住并发闸）、异步 stdin 写入、异步关管道、看门狗
    `NoSuchProcess` 退出、POSIX 独立进程组。
  - 前端/契约：调用超时分级（模型加载/卸载、部署加载/自检、C# 编译、应用阈值）；
    `useBridgeReadyEffect` 重连后重新初始化；复盘切项目清空旧状态、测试批量失败
    复位、信息页开始训练异常提示、训练记录异步取数序号守卫、数据网格同步目录 prop；
    模型工具取消/备份目录/预估 rows 契约修复。
  - 数据/安全：视频抽帧帧数未知时按时长上限限帧与估算；滑窗裁图保留点/线标注；
    结果 JSON 有限值清洗与严格 `allow_nan=False`；服务请求体 ASGI 流式限额
    （chunked 同样受限）；C# SDK `ParseBatch` 兼容顶层数组与 `{"results":[]}`；
    Web 硬编码中文扫描补全全角标点并清零 36 站点（本地化标点助手 `lib/punct.ts`）。
- **路径穿越与信任链安全修复**：①服务层 Flow 别名白名单净化
  + 落点目录包含校验 + 失败清理，`.json` 流程模型路径校验改用
  `flow_package.model_refs` 覆盖 `model_file/model_path` 与 `.ovir/.onnx`
  （`PathNotAllowed` 返回 403）；②项目名校验拒绝 `.`/`..`/尾随点并收口
  `load/delete/save(old_name)` 与桥入口（防越界读写/删除项目目录）；③权重
  官方下载域改为精确主机或真子域匹配（防 `evilgithub.com` 类后缀伪造）；
  ④XFF 信任链跳点须为合法 IP、回环仅按数值 IP 判定，开发桥 Origin 改为精确
  主机匹配；⑤自定义算子 `op_id` 统一白名单校验（防越界 `.op.json` 访问）。
- **部署服务页 GPU 状态行缺失与显存不实时刷新**：新增 GPU 状态行（性能状态/温度/
  功耗/利用率/SM 频率），桥状态轮询在 GPU/显存字段变化时也向前端推送（nvidia-smi
  查询 10s 低频缓存），显存占用随健康检查实时更新。
- **训练双开抢显存**：Web 桥 `training.start` 接入跨进程 `train_lock`，锁跟随训练
  子进程 pid（主界面退出后训练继续仍持锁），训练结束/停止/失败统一释放。
- **InferSession 写线程/句柄泄露**：统一 `_retire_writer` 哨兵（退出与重建两处）+
  写线程退出自检，杜绝每次 worker 重启泄漏一个线程与写句柄。

### 变更

- **平台能力集中层**：新增 `xccv/platform_win.py` 统一收口全仓 Windows 专有
  调用（icacls / taskkill / csc / nvidia-smi / 默认程序打开 / 资源管理器定位 /
  隐藏窗口旗标），非 Windows 提供安全降级（chmod 0600 / 进程组终止 / xdg-open）。
- **静态检查基线收缩**：ruff 基线 416→344 条（BLE001/S110/RUF059/E741/F841/TRY004 清零 +
  service 层首批）；mypy 基线 125→56 条（registry/ocr/pruning/subspacead/
  ov_runtime/trt_runtime 语义安全清零）；静默异常补日志 26 处。
- **静态检查基线归零**：mypy engine 基线 **56→0 条**（语义安全逐文件清零）；
  ruff 全仓基线 **344→0 条**（RUF012/RUF046/UP031/G201/PLW1510/SIM117/B008 等
  全规则清零，`lint_baseline.json` 与 `mypy_baseline.json` 归零）；i18n 未包裹中文
  以 **4199 条**设披露基线（`i18n_baseline.json`，A 类 0）；runs 复核三重保留并
  清理本轮临时产物。
- **回归**：新增 `tests/test_platform_win.py`（21 例）、
  `tests/test_session_lifecycle_regress.py`（12 例）、
  `tests/test_safety_regress.py`（8 例）、`tests/test_onnx_backend.py`（14 例）、
  `tests/test_stability_regress.py`（20 例）。

## [0.8.8] - 2026-12-14

> 主题：主界面成为分发枢纽，训练 / 部署 / 模型工具 / 流程图 / 工作台全面
> Web 化；无监督异常检测与 OCR 全链适配；解耦加固与基线收缩；全站英文化
> 与发布面品牌统一。

### 新增

- **主界面 Web 化（分发枢纽）**：新 Web 主窗承载 AI 分发卡片页与部署平台
  页内嵌——最近项目、平台卡、服务状态胶囊与搜索过滤；未 Web 化平台点击
  拉起既有独立平台窗；窗口模型恢复 Qt 口径（每项目独立顶级窗、子窗无
  parent 任务栏独立条目）；run.py 与启动器入口并入主窗并保留 *_qt 回退键。
- **训练平台 Web 化**：项目卡片墙与项目窗（信息页 / 训练页双页签）——
  参数表单（与 Qt 共用 project.json 单一参数源）、数据集可视化三图与增强
  策略预览、快速 / 专家双轨参数与智能推荐、uPlot 实时逐轮曲线、混淆矩阵
  与逐类表、训练前预检与数据体检报告、开发者选项、删除防呆。
- **部署平台 Web 化**：推理服务 / 模型加载 / C# 测试三个独立子窗；推理
  服务状态轮询广播（三态翻转即推送）；子窗宿主灵动岛（悬停快捷面板 /
  位置持久化）与系统托盘。
- **模型工具 Web 化**：剪枝 / 加速导出（TensorRT / OpenVINO / OVIR）/
  百宝箱五个数据工具（各自独立窗、可并行）/ 作业状态与紧急终止；缺陷
  生成工具点击直开独立平台进程。
- **流程图与传统算子工作台 Web 版**：三栏布局（图片树 / 预览 / 编辑运行，
  算子库 / 单算子试跑 / 组合测试）；运行、画布编辑、打包 / 解包、批量
  推理（进度实时推送）、检出结果全节点叠加可视化、自定义算子导入 /
  编辑 / 热重载。
- **错误提示可操作化**：高频错误码 → 原因 / 排查步骤中英目录
  （xccv/error_hints.py），推理服务错误信封附 hint 字段，界面侧统一出口
  在原文下方追加可操作提示；新手引导首次启动四步流程卡（可跳过 / 可重置）。
- **主动学习闭环**：复盘页漏检 / 过检组一键整组回流训练集「待标注」
  （带原标注或预测框预标注，sha1 台账防重复回流并记录批次）。
- **无监督异常检测与 OCR 全链适配**：训练快速配置「建库」预设与阶段化
  进度、家族参数独立显隐；流程图新增「无监督异常检测」「OCR 字符识别」
  节点与阈值路由；测试 / 复盘平台 OK/NG 横幅与 OCR 识别文本渲染；模型
  工具对免训练范式前置拦截；异常检测缺 OK 目录显式告警并记录 ok_source。
- tests 新增 12 个领域模块（模型种类适配、主窗壳、训练配置瘦身、桥扩展、
  解耦守卫、实时换语、流程 Web、收尾加固等）；webapp E2E 扩至 17 个 spec。

### 变更

- **前端工程迁入包内**：webapp/ → xccv/webapp/（运行期包内 dist 优先、
  旧根级布局兼容）；CI 前端 job 的路径与缓存同步。
- **桥命令目录 70 → 94**：system.launch_platform / deploy.island /
  flow.custom_* 等；各域 Web 壳收敛共享基建，gui 命令目录全宿主覆盖。
- **解耦加固**：壳层零 ML 守卫扩面（零 torch 进程内桥命令电池、逻辑层
  不得依赖界面模块、壳层依赖声明闭包负向自检）；共享推理会话支持多模型
  轮转（权重核对不一致自动重载）；模型目录零 torch 化（模型下拉首调不再
  装载 torch）；一致性自检走独立短命引擎会话。
- **训练配置瘦身**：家族专属参数（R-CNN / Mask / YOLO / 切图共 16 项）
  收进 model_params，主配置只留通用项；旧属性访问兼容，project.json 格式
  与 metrics 快照键面不变（旧项目零迁移）。
- **训练图表重构**：uPlot 封装结构 / 数据分离（损失曲线不再叠加）、初始
  宽高比 2:1 且视口收钳、悬停竖虚线吸附最近轮次并实时出值、对比窗筛选
  指标面板。
- **i18n 与体验**：Qt i18n C 类死键清理与 B 类站点包 tr、占位符命名化；
  webapp 硬编码中文扫描门（AST 级）接入发布阻断门，英文模式不再夹中文；
  语言切换页内实时生效（Qt 原生窗就地换语、Web 壳 i18next 原地切换，
  训练运行中亦可切换）。
- **发布面品牌统一**：中文名「XC视觉多功能平台」/ 英文 "XCcv
  Multi-functional Platform"（README、CONTRIBUTING、THIRD_PARTY_NOTICES、
  SECURITY 与简介 docx 同步；简介 docx 改名并统一正文品牌与页眉）；结果
  JSON 契约、操作流程手册、安全策略三册英文版。
- **工具链**：ruff 存量基线 1239 → 416 处（216 槽位）；mypy 引擎层基线
  190 → 121；静默异常清偿 89 处；一次性脚本清理 327 → 94 项；mypy
  基线工具入仓；black 报告制比对变更文件；coverage 门槛 60% 起步。
- **Qt 侧冻结页扩面**：冻结页注册表扩至六页（testing / training / deploy /
  modeltools / data_grid / compare），双栈纪律对账覆盖全平台。

### 修复

- **弹窗首帧闪现根治**：静态 portal 全部改受控 Modal + forceRender，遮罩
  淡入延迟启动；设置 / 关于 / 删除确认等弹窗首帧即持起始态。
- **训练平台**：模型下拉首调卡顿（零 torch 目录 + 幂等预热与 loading
  反馈）；尺寸分布圆函数透传（ECharts 封装不再剥离 symbolSize / tooltip）；
  图表缩窗自适应；模型对比落盘自建父目录；训练记录删除判定与历史扫描
  同源化；训练可视化随所选记录切换、不再被实时记录独占。
- **测试 / 复盘平台**：复盘任务口径回退取所选项目；分块推理仅检测模型
  开放；复判状态实时化；缩略图改 LRU 缓存并降容；数据体检对目录式数据
  集的口径修正。
- **Web 壳稳定性**：语言切换不再重建窗口；桥自愈闭环补全（假 ready 修复、
  握手期调用挂起等待）；跨域导入路径与壳内路由锁竞态；项目窗打开白屏
  （安装器自动构建产物并校验在位）；Chromium 83 flex gap 回归收口。
- **引擎正确性**：检出流程过滤后保留图像级分数与逐框文本；异常 z 分数
  不再误导出为 classifications；灰度训练模型加速导出携带 color_mode；
  YOLO 分类权重 predict 输出类别概率；分块推理对非检测任务回退整图。
- **流程引擎**：执行器超时与取消令牌；环检测改迭代 DFS；morphology 核
  行列修正；locate 空 ROI 崩溃；表格节点 ResultList 取值；流程缓存键改
  BLAKE2b + 生产全图惰性键。
- **标注链路**：L 键 AI 标注结果保存即丢、画笔多连通域丢标注、自动保存
  失败不置脏等六项。
- **缺陷样本合成**：批量内存收口（惰性解码 + 张数 / 像素 / 总量护栏）；
  16 位 / 灰度位深归一；数值确定性快照与统一 JSON golden；克隆与 poisson
  路径修正。
- **推理服务**：批量推理按帧准入 + 429 回写 Retry-After；复盘逐图流式帧
  （消除单行 JSON 内存峰值）；运行期崩溃计数自愈；托盘菜单运行时刷新与
  槽签名兼容；TRT 构建期显示「构建中…」而非 0%。
- **模型工具**：加速导出空产物路径（按源权重派生同名产物）；剪枝相位
  中文事件与完成提示；失败即失效旧计划；执行互斥防重复破坏。
- **部署页 1280×780 横向溢出根修**（三卡自适应）；划分环环心单行百分比
  不裁切；英文态任务徽章 / 模型下拉说明走映射层不漏中文。

### 依赖

- Dependabot 批量合入吸收：anomalib 2.8.0、onnxruntime 1.32.0、
  fastapi 0.165.2（双文件）、openvino 2026.5.1；前端 CI 动作升级
  pnpm/action-setup v6.1.1、actions/setup-node v7.2.0（SHA 钉版 + 注释
  同步）；依赖与工作流自动更新改为双周审查节奏，torch 矩阵锁定不变。

### 安全

- **图像解码炸弹前置护栏**：PIL 读头在解码前拒超限声明 + OpenCV 全局
  像素上限收紧，服务 / 流程 / 缺陷合成 / 统一读图入口全覆盖；labelme
  炸弹阈值恢复。
- CodeQL 与 pip-audit 维持报告制评审。

### 测试

- 测试矩阵 57 个条目（53 领域模块 + tests/modules 4 行为锁）+ web 前端
  Playwright E2E 68 例（mock 桥，CI web job）；新增 webapp 硬编码中文
  扫描阻断门、壳层零 ML 桥命令电池与依赖闭包守卫、模型种类适配行为锁；
  ruff 增量门基线 416 处 / 216 槽位；i18n 对账 A 类 0。

## [0.8.7] - 2026-12-07

> 主题：测试平台迁移 Web 承载与架构解耦。UI 壳层不再依赖 torch，全部 ML
> 迁入引擎子进程（双 venv 安装缺省化）；测试平台切换为 QtWebEngine 内嵌
> React 前端；依赖与安全收口批随本版带出。

### 新增

- **webapp 前端（React 18 + TypeScript + Vite + antd 5）**：测试平台标准页
  与项目复盘页全量落地——检出框/掩码叠加画布、阈值曲线拖线、复判四状态
  （正常/漏检/过检/存疑）、回流训练集、模型 A/B 比对、批量设置与单图
  结果窗；全部文案中英双语，Playwright E2E 26 例。
- **Qt↔Web 桥（xccv/bridge）**：桥命令单一登记（30 命令 + 事件总线）、
  QWebChannel 宿主与错误码体系；webapp 与桥双侧契约快照对账；开发态
  联调服务仅回环监听；浏览器开发态可用 mock 传输完整验证页面功能。
- **引擎作业框架（xccv/jobs）**：训练/推理/导出/SAM 标注/AI 批量预标注
  统一以引擎子进程运行——JSON 行协议 + 事件泵 + 内存水位看门狗 + 进程树
  取消，协议规范见 docs/job_protocol_v1.md。
- **会话客户端（xccv/sessions）**：常驻推理子进程的请求-响应客户端
  （懒启动、同通道只保留最新请求）；流程画布 AI 算子经远程模型工厂
  走引擎子进程。
- tests 新增 8 个领域模块：桥契约、作业运行器、架构收口、壳层零 ML
  扫描、Web 承载守卫、Web 构建 E2E、webapp 壳、跨语言样式对账。

### 变更

- **测试平台入口切换 Web 承载**：QWebEngineView 加载 webapp 构建产物 +
  QWebChannel 桥宿主；Qt 版保留为回退入口（启动器 testing_qt 键，界面
  不暴露）。按壳内 Chromium 83 内核基线做兼容收口：antd 逻辑属性运行时
  垫片、弹窗定位与动画兼容、ES2021 语法降级、经典脚本产物。
- **壳层依赖组拆分（双 venv）**：requirements.txt 精简为 UI 壳层组（零 ML），
  torch 全家移入 requirements-engine.txt；install.bat / setup_env.py 缺省
  一次装齐 venv-shell 与 venv-engine；推理服务子进程改由引擎解释器拉起。
- **模型契约拆分**：Prediction 纯数据契约独立成模块（无 torch 可导入），
  models 包级导入转惰性出口；权重加载信任边界注释补齐。
- **工具链**：run_tests 支持双 venv 失败重试路由；doc_reconcile 新增双
  venv 与作业协议对账；i18n_audit 新增 webapp locales 段与占位符检查；
  policy_lint 新增冻结 Qt 页只减不增策略（tools/frozen_pages.json 基线）；
  ruff 存量基线收缩至 565 槽 / 1347 处；源码内历史版本标记注释清理 97 处。

### 修复

- **训练启动挂死（GUI 形态）**：训练子进程的 stdin 停止监视线程与
  DataLoader multiprocessing spawn 握手互斥——改 PeekNamedPipe 轮询，
  停止协议与优雅停止语义不变。
- **引擎子进程弹出控制台窗口**：作业运行器统一 CREATE_NO_WINDOW，
  子进程树不再新建可见控制台，误关窗口不再连带停止训练。
- **R-CNN 加速容器漏传结构开关**：slim_head/anchor_base 导出时随容器
  封入，轻量头模型加速产物可正常加载；OpenVINO R-CNN 选 CPU 设备时
  特征张量统一落到模型设备。
- **加速导出失败原因不可见**：导出失败统一写平台日志并在界面显示；
  缺 TensorRT/OpenVINO 运行库的报错改为安装口径文案并括注当前解释器
  路径；任务启动日志打出引擎解释器路径与 torch 版本。
- **ONNX 导出钉回 TorchScript**：torch 2.9 起 dynamo 新导出器需额外
  依赖，显式 dynamo=False 保持产线 IR 口径（opset 17）。
- **安装器 torch 变体误选**：按所选源显式钉本地版本段（如 +cu128），
  GPU 机器不再静默装成 CPU 版。
- **任务内存看门狗默认水位 8GB→16GB**：大分辨率训练/验证的合法瞬时
  峰值不再误杀进程树；XCCV_PRUNE_MEM_LIMIT_MB 覆盖能力不变。
- **启动器闪退无报警**：入口脚本失败分支统一暂停等待按键，指引落盘
  platform_data/logs/launcher_last_error.log。
- **中文路径可视化落盘**：批量可视化改 imencode+tofile，GBK 机器不再
  静默乱码。
- **流程加载健壮性**：load_flow 坏 JSON 返回 None 而非抛
  UnboundLocalError；分块推理 bbox 取值恢复生效。
- **桥自愈与触屏可达**：桥调用 45 秒超时 + 非 ready 自动重握手；缩略图
  单击即开单图结果（触摸/无悬停输入可达）；桥状态圆点常显。
- **弹窗视口外与卡顿根治（Chromium 83）**：antd 5.27 的 inset 简写被旧
  内核丢弃导致弹窗落到视口外——样式垫片改文本级预改写并补 Text 节点
  观察；复盘页缩略组件 memo 化 + 遮罩动画短时化，开关卡顿消除；弹窗
  打开首帧偶发自然态闪现（打开期样式表解析滞后于首帧绘制）——弹窗
  portal 与样式表随页面启动期就位（forceRender），首帧即持起始态。
- **i18n 占位符**：webapp 文案单花括号占位符改双花括号，审计工具补
  同类检查。

### 依赖

- **版本矩阵回退 torch 2.9.1 → 2.7.1 / torchvision 0.24.1 → 0.22.1**：
  2.9.1 在 Windows 训练期主机内存持续泄漏且 R-CNN 步速回退约 4 倍；
  回退后同配置单 epoch 加验证全程 96 秒、内存平稳。升级待上游修复后
  按同口径重评。
- Dependabot 批量合入：loguru 0.8.0、PyQt5 5.15.11、uvicorn 0.55.0、
  pyqtgraph 0.14.0、fastapi 0.165.0；actions/checkout v7.0.1、
  actions/setup-python v7.1.0（SHA 钉版 + 注释同步）；codeql-action
  v4.39.5。
- 引擎依赖组默认含 openvino==2026.4.1（CPU 即可导出）；TensorRT 保持
  可选，安装说明统一装进引擎环境；requirements-engine 与主依赖组钉版
  同步。
- CI 新增 web 前端 job（typecheck / lint / build + Playwright E2E）；
  pip-audit 维持报告制。

### 安全

- defectgen 异常回显稳定化：降级与批量失败的 notes 只保留异常类型名，
  错误细节只写日志，批次载荷不再携带 traceback；service 与 defectgen
  补信任边界注释。CodeQL 19 条告警全部收口（4 条修复关闭、15 条附
  理由处置）。

### 测试

- 测试矩阵扩至 46 个模块（41 领域 + tests/modules 5 行为锁）+ web 前端
  E2E；新增冻结页基线、壳层零 ML 扫描、跨语言样式对账、桥契约对账
  守卫；i18n 935 站点 / 1916 键 / A 类 0。

## [0.8.6] - 2026-12-03

> 主题：安全纵深批。权重加载全面去 pickle 化、训练架构子进程化与互斥闸、
> 推理服务安全纵深（反代信任链/路径脱敏/下载哈希/供应链 CI）、YOLO 剪枝
> 剪枝重评估（附实测数据），以及一处影响类别不均衡训练的损失函数缺陷修复。

### 修复

- **FocalLoss 类权重计算顺序缺陷**：类权重此前被塞进 `nll_loss`
  内部，使真实概率被权重污染（p_t = p^w）、调制因子退化为 (1-p^w)^γ——
  启用类别权重时高权重类的高置信样本几乎不降权，Focal 退化回加权 CE。
  现改为：先按无权 CE 求调制因子，类权重只作最终外乘（`p_t` 与权重彻底
  解耦）；回归测试以手工展开对照 + 高置信样本降权数值验证锁死。
- **语言切换监听兜底**：语言偏好监听改双通道——QFileSystemWatcher 文件
  通知为主、1.5 秒轮询内容摘要兜底，两路汇入同一防抖入口；Windows 上
  文件监听偶发丢通知或静默丢路径时，语言切换最迟约 2 秒生效（丢失的
  监听路径自动重挂自愈），不再出现"改了语言要重启才生效"；行为锁覆盖
  轮询兜底入口与真实定时器全链路。

### 安全

- **权重加载去 pickle 化**：新增 `engine/ckpt_safe.py`
  （`weights_only=True` + numpy 2.x 白名单 + 中文迁移指引），自有格式
  （xccv-*）11 处加载点全部接入；旧格式剪枝产物（内嵌整网对象）加载被
  拒绝并给出重新剪枝指引；
- **剪枝产物 v2**：剪枝输出不再内嵌整网 pickle 对象——改为
  `pruned_v2`（结构描述 + state_dict），加载侧按形状移植重建网络
  （拓扑不变、权重逐键还原、前向与原剪后网络一致）；
- **推理服务**：新增 `trusted_proxies` 反代信任链（仅可信代理采信
  X-Forwarded-For，伪造无效）；`/v1/models/status` 与流程状态对外只回
  文件名；流程结果 `source.path` 默认置空（`debug_paths` 或实际回环
  客户端才回显）；错误响应非回环客户端剥离服务端内部路径；
- **权重下载哈希**：全部 13 个 url 条目登记官方 SHA-256 指纹，下载后
  强校验（不符即删除重下）；无指纹条目禁走加速镜像（官方域白名单）；
  CI 新增 `tools/check_weight_hashes.py` 审计门；
- **缺陷合成目录登记收口**：`/api/allow_dir` 要求显式确认
  （`confirm=true`，界面确认弹窗产生）——令牌泄露不再等价任意目录登记。

### 训练

- **训练互斥硬闸**：进程级"同时只允许一个训练"（锁文件 + pid 失活回收），
  第二个训练弹窗提示等待或先停止；
- **训练子进程化**：训练改为独立进程（JSON 行协议回传进度，QProcess
  托管），崩溃隔离；失败原因仍回传界面；子进程收尾自动释放互斥锁；
- **YOLO 停止键启用**：基于 ultralytics 8.4.7 优雅停止（`trainer.stop`），
  停止语义对全部模型家族成立（保存最优权重后退出）；
- **划分口径**：验证集与训练集重叠/复用（自评估口径）在训练页红字提示；
  新增「按原图分组」划分（group split，防切图泄漏），训练结果表新增
  「评估口径」「分组划分」行。

### 服务

- LRU 淘汰两段式：锁内摘表、锁外重清理——长推理不再让秒级内存清理
  阻塞并发的模型管理请求；流程会话缓存按 revision 代清（长驻会话不再
  随参数变更线性膨胀）；
- **崩溃自愈**：部署平台对运行期进程意外退出自动重启（连续 ≤3 次），
  计数告警，超限转人工指引；NSSM 服务形态同样配置 OS 级自愈；
- **OpenVINO 加载健壮性**：动态空间维 IR 加载期拒绝（中文指引重新导出）；
  加载失败立即清理临时目录（长驻服务不再累积）；
- TRT 链路口径统一：R-CNN 预处理对齐 letterbox（与源模型一致，修正
  分数偏差）；分类引擎补 score_semantics；引擎元数据补 color_mode；
  OpenVINO 档 ONNX 导出支持动态 batch。

### 工具链

- mypy 增量基线落仓（`tools/mypy_baseline.json` + CI 报告步，报告制）；
- pre-commit ruff 改接基线增量语义（staged 对账）——存量违规文件不再
  被整文件拦截，消除 `--no-verify` 退化；
- CI 新增 CodeQL（python 周扫）+ Dependabot（pip/actions 周更）+
  actions SHA 钉版；
- 图标生成脚本迁 `tools/icons/`；requirements.txt 补运行依赖/开发工具
  口径说明。

### YOLO 剪枝重评估

- 专项实测：torch-pruning DepGraph 全图路线实测**内存占用一度超过
  30 GB**（组合爆炸，非掉速）——生产口径维持受控停用；手工 BN 通道
  归并路线机制可行性已实证（线性链段 0s 剪枝/前向 ok/ultralytics 导出
  兼容 ok），完整落地需全图连锁表，列入后续版本评估。

## [0.8.5] - 2026-12-01

> 主题：工程基建批。lint / 类型 / 覆盖率三道新门与统一启动器夯实可持续
> 交付底线；新增 OpenVINO 推理后端档；测试锁从"文本比对"转向"行为断言"。

### 模型工具

- **OpenVINO 导出与推理**：加速窗口双档选择 TensorRT 或 OpenVINO；
  `.ovir` 容器格式，CPU 即可导出与推理；分类 / YOLO / Mask R-CNN 三档
  与 TensorRT 档同构，复用同一 predict 契约、文件过滤器与 `.xvap`
  打包白名单；`pip install openvino` 为可选依赖；
- **OpenVINO 修复**（三项，逐项改动）：
  - YOLO 导出不再按固定文件名读 IR——按导出目录实际产物
    （`<权重主干>.xml/.bin` + `metadata.yaml`）成对取用；产物不恰为
    一对时给出明确文案并自动清理导出中间目录（此前 FileNotFoundError）；
  - 加载侧临时目录后缀改为 `_openvino_model`——ultralytics 按目录名
    含该子串判定 OpenVINO 格式（此前 TypeError）；
  - `.ovir` 容器随包 `metadata.yaml`（YOLO 档）；旧容器按容器头合成
    task/batch/imgsz/stride/names 回退——ultralytics xml 分支强依赖
    同目录 metadata.yaml，缺失即 UnboundLocalError；
  - 推理取 `CompiledModel.outputs`——openvino 2026 已移除旧
    `.model` 属性（此前分类/R-CNN 推理 AttributeError）；
  - 契约组新增真实冒烟两例（真实 ultralytics 导出建模 / 最小 IR 真实
    openvino 编译推理，缺依赖自动跳过）。

### 标注平台

- 标签输入对话框补窗口标题「输入标签」（此前打包态标题为空，窗口栏显示
  pythonw 进程名）。

### 训练 / 测试

- **宽松口径指标合一**：IoU 0.10/0.25/0.50 三档 bbox mAP/mAR 收敛到
  `engine/metrics/loose.py` 单一实现，YOLO 与 R-CNN 评估同口径，
  并新增逐类 AP@50 输出。

### 工程

- **三道新门**：ruff 静态检查走豁免基线增量门（tools/run_lint.py，
  存量冻结、新增即红）并配 pre-commit 钩子与 black 报告步；
  coverage 行覆盖率接入 run_tests（`--cov`，CI 门槛 60% 起步）；
  mypy engine 层基线报告制（197 错存量入档，逐版收缩）；
- **版本矩阵单一真相源** `tools/versions.json`：setup_env / doc_reconcile /
  constraints.txt / README 中英五处并列对账；constraints.txt 固化实测
  组合，安装命令统一带 `-c`；CI 增 PR 阶段 pip-audit 报告步；
- **统一启动器** run.py：9 个平台 bat 改 3 行薄转发，解释器探测逻辑单份；
- **测试锁行为化**：评审指出的 106 处读源码断言字面的文本锁逐域改为
  构造窗口、驱动信号、断言实值的行为锁；新增 ultralytics 升级契约组
  `python -m tests.contracts_ultralytics`；
- 测试卫生与提速：--failfast 与逐模块耗时汇总；训练页快照生成脚本入仓
  （字节级可复现）；测试不再触真实 platform_data；i18n 覆盖基线
  （条目 / 文案覆盖率入 tools/i18n_baseline.json）；仓库级策略守卫
  （旧字样 / 按钮固定宽 / 裸 sip / Demo 密钥）迁 CI policy lint；
- labelme vendored 副本补上游 commit 基线与同步流程说明；
  CONTRIBUTING 增跑单测 / 加算子 / 改 i18n 三篇实操。

### 评审止血

- **项目重命名修复**：目标目录已存在时改为逐子项迁移合并（同名冲突保留
  目标侧），不再出现 <新>/<旧> 嵌套目录；迁移后 project.json 内指向旧
  目录的 model_dir/dataset_dir/transfer_file 同步改写到新目录；
- **服务配置损坏防护**：config.json 解析失败时原文件备份为
  config.json.corrupt-<时间戳> 并拒绝启动（部署平台给出中文指引，不再被
  默认值静默覆写）；配置字段逐项类型/范围校验（坏值回退默认并记日志）；
  缺 Key 时只追加密钥字段，不整体覆写既有配置；
- **流程上传护栏统一**：/v1/flows/run 图片上传并入流式计量限额与像素上限
  （与其余上传路径同口径，分块无声明体同样受控）；.xvap 解包上限参数化，
  服务端上传面按 max_upload_mb 收口（本地白名单路径沿用 8 GiB 桌面口径）；
- **流程会话缓存语义修复**：缓存键去除对象 id——输入按内容签名（图像
  SHA-1 摘要、集合逐项展开），源节点按路径参数的文件 mtime_ns+size 纳键；
  源文件覆写 / 目录新增 / 图像内容变化必然重算，同源数据仍命中；共享键
  写入幂等化（值未变不递增缓存代数）——AI 流程会话缓存恢复命中；命中
  日志带键摘要；
- **/metrics 渲染快照化**：锁内取数据快照、锁外执行仪表与拼串——抓取
  /metrics 不再与模型池/推理锁级联互卡；
- **指标标签归一化**：Registry.inc/observe 入参归一（裸字符串按 endpoint
  处理、非成对标签拒绝）；WS 推理耗时上报改标准标签形（消除畸形标签）；
- **服务日志句柄治理**：部署平台拉起服务后立即关闭 GUI 侧 service.log
  句柄（连续启停句柄不累积、不再阻碍服务进程内日志轮转）；日志轮转失败
  降级为切换时间戳新文件继续记录并告警；
- **GPU 状态行空值兜底**：nvidia-smi 返回 [N/A]（None 字段）以"—"占位，
  不再每刷新周期抛 TypeError；刷新定时器回调外层容错；
- **标注归类路径净化**：「归类到类别」的类别名经 basename 净化并拒绝路径
  分隔符——归档目录不可越出数据集根；
- **PyQt5 自带旧版运行库冲突根治**（GUI 进程先导 PyQt5 后延迟 import torch
  时 c10.dll 撞旧版运行库初始化失败 WinError 1114 的产品级修复，三层防线）：
  - 新增 `xccv/vc_runtime.py`——进程入口（包 `__init__` / 平台统一入口 /
    主界面三处）在任何 PyQt5 导入之前用 ctypes 按文件版本择优预载 VC++
    运行库（候选目录覆盖 System32 / SysWOW64 / `scikit_learn.libs` /
    `torch/lib` / Python 根，排除 `PyQt5\Qt5\bin`，9 个 DLL 全家含
    vcomp140 OpenMP）；Windows 加载器同名 DLL 先入为主，预载后 PyQt5
    wheel 自带的 2020 年旧版（14.26 系列）不再占坑，系统运行库偏旧时
    也可由轮子新版胜出；幂等、全兜底，非 Windows / DLL 缺失 / 加载失败
    一律静默跳过；
  - 一键安装器（`tools/setup_env.py`）装依赖时接入 `constraints.txt` 约束，
    装完后自动检测 `PyQt5/Qt5/bin` 内旧于系统 System32 的运行库（按文件
    版本四元组逐段比较），旧则幂等覆盖改名停用为 `.stale-<版本>.dll`
    （改名非删除，去掉后缀即回滚；重装还原后重跑同样幂等）；系统侧缺失
    时不处置（精简系统旧库仍是可用兜底）；随后执行 `verify_runtime_chain`
    真实导入终验（干净环境实跑 `import xccv, PyQt5.QtWidgets,
    PyQt5.QtWebEngineWidgets, torch`），失败时给出 VC++ 2015-2022 x64
    官方下载链接，杜绝安装器报成功却装出无法运行的环境；
  - 环境体检（`tools/env_check.py`）同步检验 `xccv + PyQt5.QtWebEngineWidgets
    + torch` 真实导入链并新增 VC++ 运行库检查段：命中 WinError 1114 /
    c10.dll 或实际加载落入 `PyQt5\Qt5\bin` 即给出中文修复指引与官方下载链接。

## [0.8.4] - 2026-11-29

> 推理服务产线化：安全与可观测水位。新增只读指标端点、健康检查分级、
> WebSocket 通道护栏与跨机响应脱敏；密钥落盘与下发通道全面收紧。
> 本版同批完成外部代码评审 P0 级缺陷的全量止血修复（见文末小节）。

### 推理服务

- **/metrics 指标端点**：Prometheus 文本格式——请求计数按端点/方法/状态码、
  准入拒绝计数、推理与模型加载耗时直方图、模型池与显存仪表、运行时长；
  metrics_key 只读凭据保护，主 Key 亦可读，兼容 Authorization: Bearer；
- **/v1/health 详情分级**：health_detail 配置 auto/full/minimal——回环返回
  完整 GPU 与模型池详情，跨机仅得存活信号与版本；health_require_key 可
  整体上锁；NSSM 等探活默认不受影响；
- **WS 通道护栏**：单帧体积超限按 1009 断连、帧率超限按 1013 断连，
  均可配置；准入闸释放路径结构清理，异常帧跨机脱敏；
- **异常响应分级**：跨机来源的错误响应统一脱敏——服务端路径替换为 <path>、
  超长消息截断；回环保留原文便于排障；
- **密钥治理**：config.json 落盘自动收紧 Windows ACL（仅当前用户/SYSTEM/
  管理员组）；C# 测试程序 Key 改走环境变量 XCCV_API_KEY 或标准输入，
  部署平台不再命令行透传；
- **跨机部署文档**：docs/推理服务跨机部署指引（中英）——nginx 反代 + TLS
  终结示例、X-Forwarded-For 说明、metrics 抓取配置、双机演练清单。

### 缺陷生成工作台

- **会话令牌**：开窗生成一次性令牌经 URL 片段注入页面，全部 /api 数据接口
  校验 X-XCcv-Session 头；令牌不落盘、关窗即失效，config.json 可整体关闭。

### 工程

- 源码存量内部编号清洗：xccv 与 tests 约 140 处历史任务/缺陷编号注释改写为
  需求与功能描述；
- 新增契约测试 tests/test_svc_harden.py 21 例。
- 测试套件治理：测试模块合并至 38 个领域模块（用例总数守恒）；run_tests
  增加运行前后进程差集守卫，推理服务遗留进程先孤儿判定再清理；修复一处
  测试用例误启动真实推理服务的问题（改用替身对象）。

### 评审止血（外部代码评审 P0 全量修复）

- **切图训练坐标平移**：标注在进增强前平移到 tile 本地坐标，归属判定保持
  原图坐标口径——偏移窗口内目标框恢复正确位置且不丢目标；
- **TensorRT 导出自删修复**：ultralytics 构建落点与目标同路径时不再误删
  产物；导出后置存在性校验，缺失即报错；
- **评估 IoU 解耦**：GT 匹配统计固定 EVAL_IOU=0.5，推理 NMS 滑条只影响
  推理——同数据拖滑条不再改变 precision/recall；
- **.xvap 解包收口**：成员名拒绝路径穿越与非白名单后缀，成员数/总长上限，
  截断防护；上传流程 JSON 的节点模型路径过白名单；
- **预标注矩形 2 角点**：检测回退分支写 2 点 rectangle；落盘前形状合法性
  校验（rectangle=2 点、polygon≥3 顶点）；
- **sip 统一出口**：新增 xccv/qt_sip.py，消除 import sip 的导入顺序地雷；
  requirements 显式钉 PyQt5-sip；
- **det_filters 接图修复**：过滤算子改从 ImageData.mat 取像素，三个过滤
  节点接图运行可用；
- **单元素集合解包**：流程执行器对非集合节点解包 len==1 集合，对齐
  "单张=ImageData" 契约；
- **删除工具防误删**：预览按 json_path 去重聚合；执行期标签重匹配 + 形状
  总数校验不符即跳过该文件；备份默认开启且防同名覆盖；
- **门禁补全**：run_tests 递归发现 tests/modules 行为锁；CI 新增
  doc_reconcile 步骤并放开 **.md 触发；doc_reconcile 改 AST 静态解析，
  纯文档对账不再依赖模型层；
- **服务残余安全项**：docs 族端点鉴权、WS 像素上限、无 Content-Length
  上传按流式计量超限 413、config.json 原子写、一致性自检按路径查
  model_id、C# SDK 独立 HttpClient 与安全 Dispose、后台线程异常只记日志
  不弹模态、流程会话缓存容量上限、缺陷合成上传文件名净化、requirements
  注释文件名修正；
- 新增回归测试 tests/test_v084_regress.py 31 例；tests/modules 五个行为锁
  模块并入运行器。

## [0.8.3] - 2026-11-24

> 数据工具拓展批：百宝箱工作台（五个数据小工具）+ 两项体验修复 + 测试模块合并。
> 全部数据操作走"扫描预览 → 确认 → 执行"两步式；纯逻辑层与界面分层
> （xccv/engine/dataops 无 Qt，xccv/modeltools/toolbox 界面）。

### 新增：百宝箱工作台

- 主界面「模型工具」新增【百宝箱】卡片，打开**独立工作台窗口**：子功能以
  项目卡片形式排列，顶部**搜索框**按名称/关键词过滤（注册表驱动）；
  **扩展端口**：新子功能在 toolbox 子包注册即上架，宿主零改动；
- 五个子功能（全部后台执行带忙碌态与关闭确认，界面中英双语）：
  - **一键替换标签**：数据集内按标签名批量替换（可选整词正则），同步形状
    label 与图片级/形状级 flags 键名；
  - **删除指定标签**：只删匹配形状 / 整图过滤（删图片+标注）两种模式；
    删空标注按平台语义移除空 json；同名图片级 flags 键一并清除；
    备份目录**可选，默认关闭**；
  - **移动标注数据**：按标签/关键字筛选，图片+JSON 成对迁移，**支持移动
    未标注纯图片**；同名冲突自动跳过并出移动报告；
  - **滑窗裁图**：大图切块导出并同步切分标注（窗口坐标；多边形逐窗裁剪），
    默认参数对齐切图训练现行口径（tile 640 / 重叠 20% / 背景保留 15% /
    最小可见率 30%），重叠区目标只归首窗（与训练语义一致）；
  - **视频切分图片**：间隔帧数 / 目标帧率 / 时长上限三种抽帧方式 + 导出帧数
    上限，可选感知哈希去重跳过连续近似帧，输出 `<视频名>_f<序号>.png`。

### 标注平台

- **鼠标样式即时切换**：快捷键/右键进出绘制模式（Q/W/E/I/S/B/Esc）后光标
  立即切换（十字/箭头），不再滞留到下一次鼠标移动——修复 `Canvas.setEditing`
  只切模式不刷光标的时序（鼠标不在画布上时不挂全局光标）。

### 训练平台

- **预训练权重可见下载**：缺失的 YOLO 预训练权重在训练启动时**前台可见**
  下载——训练窗口进度条显示"正在下载预训练权重 …"与百分比（新增
  `TrainReporter.on_message` 回调通道与 `status_message` 信号）；
  下载落 `weights/ultralytics/`（与随包口径同位，下次直接命中）；
  失败自动回退原路径（交由 ultralytics 自行处理，默认行为不变）。

### 工程

- **测试模块合并**：`tests/` 101 个历史测试模块按六域（标注/训练/测试/
  服务/流程/工具）合并为 **39 个合并模块**，1375 个用例逐段原样迁移
  （结构等价断言：类名与用例数逐一相符），`tools/run_tests.py` 逐模块
  子进程跑法不变；
- 新增数据工具纯逻辑层 `xccv/engine/dataops/`（labelops / tiling_export /
  video_frames，无 Qt 依赖，可被工具窗口与服务端复用）。

### 测试

- 新增契约/行为锁（全部并入既有合并模块，不新增散文件）：
  标注光标即时性 3 例、预训练权重下载 7 例、数据工具纯逻辑 12 例、
  百宝箱注册表/窗口/卡片墙 7 例；
- 全量回归 `python tools/run_tests.py`：39 模块全绿（逐模块子进程执行）；
  i18n 对账 A 类缺失 0（tr 站点 904 / TABLE 1872）。

### 新增：一键安装器

- 根目录 `install.bat`（纯 ASCII）+ `tools/setup_env.py`：GPU 探测
  （nvidia-smi 算力/驱动分档）→ torch 源自动选择（cu128 / cu126 / cpu）→
  虚拟环境创建 → 两段安装（固定版本 torch → requirements.txt）→ 写
  `python_path.txt` → 环境自检双语结论；Python 3.11 硬门槛，旧版本虚拟环境
  改名留档后重建；失败分支全中文指引（无 GPU / 无网 / 代理 / 权限）。

### 新增：权重两层下载

- `tools/download_weights.py`（CLI：`--list` / 按族下载 / 断点提示）；
- 运行时接管 `xccv/engine/weights/ensure_family_weights.py`：SAM /
  DINO ViT-B/8 / DINOv2 / R-CNN 骨干缺失时训练/推理自动接管下载
  （进度上报、多源回退、SHA-256 校验等）；
  支持 `org/<model>` 两层缓存形态，HF 空壳缓存（仅有 config 无权重）自动剔除；
- 全部权重收敛 `weights/` 族细分目录；DINOv2 缺省走 hf-mirror 镜像。

### 变更：根目录整理

- 根目录只保留 `run_main.bat` 与 `install.bat`，各平台启动脚本迁至 `scripts/`
  （自动回溯仓库根）。

### 变更：测试平台异常检测适配

- 分数语义模型的阈值滑条改**图像分数刻度**（0~50，步长 0.1，默认 3.0，
  与置信度互逆换算 `conf=1/(1+z)`），滑条旁支持数值直接输入，双向同步；
  异常检测下 IOU 滑条隐藏；阈值面板布局防遮挡，窄面板输入框完整可见；
- 检出 JSON 新增 `image_score` 字段（additive）；阈值换算收敛共享模块
  `xccv/testing/review_logic.py`。

### 修复：AI 接管全程进度可见

- 统一下载器全局进度钩子：模型初始化 / 画布推理 / 批量预标注等所有接管入口
  均上报——阶段消息（下载开始 / 换源 / 权重就绪 / 加载中）走状态横幅持续
  显示，百分比进度走状态栏常驻刷新；下载中切换 SAM 档位自动排队，完成后
  按用户所选续载；
- R-CNN 构造期不再触发静默下载（骨干随机初始化，首次训练时经统一下载器
  接管并显示进度）；滚轮在未加载图片时不再报错。

### 工程与测试

- 依赖矩阵对齐：torch==2.9.1 / torchvision==0.24.1（README 双语 /
  requirements / CI 三方一致），`tools/doc_reconcile.py` 新增依赖矩阵对账项；
- 测试：`test_tool_engine` 全离线化（52→54 例）；异常检测契约并入
  `test_tst_platform` / `test_tst_review`。

## [0.8.2] - 2026-11-22

> 用户反馈批：标注交互与训练/工具平台体验修复 + 渲染性能优化。
> 包含一处标注画布手势判定修正（点击节点立即拖动=移动节点）。

### 标注平台

- **拖动时机**：点击多边形节点（含外沿）后立即拖动现在判定为**移动节点**，
  不再被误判为画布平移——平移判定与选择命中统一口径（顶点按 epsilon 半径
  命中优先于形状内部）；顺带修复 Alt+Shift 删点、Alt+边加点被平移吞掉的
  同源缺陷；
- **绘制模式下可删除**：绘制多边形期间，标签列表选中的多边形不再禁用删除
  （Delete 键与右键菜单同步生效；删除只作用于已完成形状，不影响绘制中的
  进行时形状）；
- **删除确认可配置**：删除确认弹窗改为设置开关（默认关闭；「Language 语言」
  菜单 → 删除前确认）；开启时弹窗按**名称从 1 起列出目标**（原"多边形 N"
  数字编号不再出现）；
- **大图/多顶点蒙版渲染优化**：画布引入图像层与静态形状层双离屏缓存，
  逐帧只做两次 1:1 贴绘 + 实时元素（hover 高亮与拖动中的形状走实时层）；
  实测 3000×2000 图 + 12×1000 顶点自交叉多边形：普通帧 1085→110ms（约 10×）、
  hover 2164→221ms（约 10×）、拖动帧 2160→782ms（约 2.8×）；
  paintEvent 异常安全加固（收笔兜底）；
- **Esc 退出修复**：Esc 退出改由应用级事件过滤器接管（`_EscExitFilter`）——
  焦点位于任意停靠面板、浮动标签列表或绘制态时均可正常退出；对话框内的
  Esc 不被拦截；绘制中按 Esc 先丢弃进行时形状；
- **空标注不落盘**：无任何形状且图片级标记全未勾选时，保存与切换不再写出
  空标注文件；历史遗留空文件（`shapes=[]` 且 flags 全为 False）不计入已标注，
  非空标注被清空后切走会删除既有文件。
- **失败通知时序**：SAM 模型后台加载的失败路径改为**先发失败信号再解锁点击**
  ——外部观察到「已解锁」时失败通知必已送达，消除偶发的「界面已可用但无
  失败提示」窗口。

### 训练平台

- 新建项目对话框打开前显示"正在准备新建项目…"悬浮横幅（复用打开项目
  U1 模式，含 repaint 保底与 ≥0.7s 最小可见；中英双语）；
- 开发者选项对话框摘除标题栏「?」上下文帮助按钮（无 WhatsThis 内容，
  点击后问号光标卡死的元凶）；
- **对比窗口混淆矩阵渲染修复**：matplotlib 画布尺寸同步回归——高分屏
  缩放（125%/150%）下旧实现用逻辑像素二次覆写 matplotlib 的物理像素
  同步，产生 sizeHint 收缩反馈环，标题与 x 轴标签被裁掉；现完全交给
  matplotlib 同步（含 tight_layout 与重绘）。

### 模型工具

- 打开剪枝/加速窗口前显示"正在加载工具组件…"悬浮横幅（同 U1 模式）；
- 剪枝/加速窗口约 30 处 UI 文案接入英文翻译层（FP16/FP32 说明、
  浏览、导出等此前英文模式回退中文）。

### 工程与数据

- **数据集指纹 v2**：口径改为 sha1(相对路径+大小)（去掉 mtime）——拷贝
  数据集不再误报"数据已修改"；旧口径记录在对比窗口按"口径变更"提示，
  不判"已修改"；
- 新增 `tools/i18n_audit.py`：AST 扫描中文字符串字面量与 i18n_en.TABLE
  对账（A 类 tr 缺表 / B 类未包 tr / C 类未引用键），CI 接入报告步
  （不阻断，输出统一 UTF-8 以适配非中文控制台）；当前 tr 站点 801 /
  TABLE 1773 / A 类缺失 0。

### 测试

- 新增标注交互 QTest 行为锁 `tests/test_v082_annotation.py`（17 例：
  平移手势现状锁 / 节点拖动 / 绘制期删除 / 删除确认契约 / 渲染缓存行为锁）
  与 `tests/test_v082_ux.py`（6 例：等待横幅 / 帮助按钮摘除 / 画布尺寸
  同步 / 工具开窗横幅）；
- 新增追加修复行为锁 `tests/test_v082_followup.py`（10 例：六类焦点
  场景下的 Esc 退出、对话框 Esc 不拦截、绘制态 Esc 丢弃形状、空标注不落盘、
  清空后删除文件、历史空文件不计已标注、仅 flags 视为已标注）。

## [0.8.1] - 2026-11-21

> 止血与正确性 hotfix：集中修复安全与正确性评审中的"立即级"缺陷。
> 本版包含一处**评估口径修正**（R-CNN NMS），历史评估指标可能与 0.8.0 不完全可比。

### 安全

- `/v1/admin/shutdown` 挂 API Key 依赖（此前本机任意进程可无鉴权停服）；
- `/v1/config` 字段白名单化：`api_key`、`model_dirs`、`allow_any_path` 不再下发；
- **推理服务上传护栏**：单请求批量张数上限（`max_batch`，默认 32，超出 400）、
  请求体体积上限（`max_upload_mb`，默认 100 MB，超出 413）、单图像素上限
  （`max_pixels`，默认 50M，超出 413）；新配置项进 `ServiceConfig`（旧配置缺字段自动回退默认）；
- **模型池并发三修**：同路径并发加载单飞化（只加载一次，防显存翻倍）；
  卸载 / LRU 淘汰与 in-flight 推理互斥（延迟到推理结束再释放）；`last_used`
  锁内更新；流程池同语义对齐；
- **缺陷合成目录白名单**：批量作业的背景/输出目录限定 `platform_data`
  （默认根）与显式授权目录（`platform_data/defectgen/allowed_dirs.json`，
  界面确认后登记），越界 400 且存在性探测不泄漏；作业表 TTL 清理 +
  表容量上限 + 并发作业上限（超限 429）；
- `SECURITY.md` 新增信任边界：模型文件属可信输入（`weights_only` 安全加载
  迁移规划于 0.8.6）。

### 修复

- **R-CNN 评估 NMS 从未生效**：评估期写入的是无效属性 `box_nms_thresh`
  （正确属性为 `roi_heads.nms_thresh`），实际 NMS 阈值随上一次推理残留值漂移。
  现评估口径固定 0.2 并在进出时恢复原值；**历史评估指标与 0.8.0 不完全可比**；
- 降采样推理（`max_side`/自适应）重建 Prediction 时丢失 OCR 文本——`texts` 透传修复；
- 结果 JSON 的 `conf`/`iou` 回显实际生效值（此前未传参时回显请求原值 null）；
- `params_mb` 恒 0：包装类模型沿 `model`/`net` 解包取真实参数量
  （`state_dict` 计数兜底），状态页恢复显示；
- 全量回归不再读入用户语言偏好：`tools/run_tests.py` 子进程统一注入
  `XCCV_UI_LANG=zh`，`i18n` 支持环境变量显式覆盖。

### 测试

- 新增 `tests/test_v081_hotfix.py` 契约测试 28 例：shutdown 鉴权 / config 白名单 /
  体积-像素-批量限额 / conf-iou 回显 / params_mb / OCR texts / 模型池并发
  （单飞 + 卸载互斥）/ 评估 NMS 口径 / defectgen 目录白名单与作业表治理。

## [0.8.0] - 2026-11-20

> **重大更新**：项目正式更名为 **XCcv 多功能视觉平台（XCcv Multi-functional Platform）**，
> 并自本版本起转为**全量开源**——原未开放的四块能力（部署推理服务、模型工具、
> TensorRT/ONNX 导出、传统视觉算子）全部随源码发布；同时**移除权重加解密体系**，
> 训练产物改为明文 `.pt` / `.engine`，并重新设计外部算子为可插拔后端架构。

### 新增（全量开源）

- **部署平台与 HTTP 推理服务**（`xccv/deploy_platform.py` + `xccv/service/`）：
  FastAPI 服务把模型/流程加载为常驻 API（LRU 池 + 逐模型锁），单帧 / 批量 /
  叠加图 / WebSocket 二进制流推理，`X-XCcv-Timing` 分段耗时；API Key 常量时间
  比对、并发准入闸、模型路径白名单、自托管离线 Swagger 文档；部署平台提供
  服务控制台（监听地址/端口/API Key 重置/灵动岛/GPU 洞察）、模型加载窗口、
  C# 测试卡片与一键「本地 vs 服务」一致性自检。
- **C# SDK 与 Demo**（`xccv/service/csharp/`）：单文件 `XCcv.Vision.Sdk.cs`
  薄客户端（.NET Framework 4.5+，系统 csc 直接编译，无第三方依赖）+
  WinForms 测试程序（双语，支持拖图推理与叠加图预览）。
- **模型工具平台**（`xccv/modeltools/modeltools_window.py`）：
  结构化通道**剪枝**（Torch-Pruning DepGraph，训练前预剪枝 / 训练后剪枝，
  独立子进程 + 内存水位看门狗 + 紧急终止）；**TensorRT 引擎导出**
  （YOLO 走 ultralytics 原生路径；分类走内存 ONNX→TRT；Mask R-CNN
  特征段加速，元数据头记录类别/输入尺寸/生成算力，加载侧跨显卡预检）；
  配套 `.engine` 产线推理运行时（`xccv/engine/trt_runtime.py`）。
- **传统视觉算子**（`xccv/engine/flow/ops/`）：预处理 17 个（滤波/阈值/形态学/
  频域/平场校正等）、定位 7 个（斑点分析、模板匹配、找线/找圆/角点、
  线对、矩形拟合）、测量 2 个、逻辑判定 5 个、传统检出过滤 3 个、输出 4 个、
  裁图族 6 个——内置算子由 39 增至 **57**（66 个节点），并附 5 个
  传统视觉模板（模板匹配预筛、圆形定位、线对水平、斑点预筛、裁图导出）。
- **外部算子插件后端**：`external_op` 节点重构为可插拔后端架构
  （`ExternalEngine` 协议 + 注册表），内置 OpenCV 展示后端（mock）让节点
  开箱可跑通全链路；真实厂商 SDK 后端按同一接口注册即可接入，节点零改动。
- **平台体验**：主界面工作台卡片墙与页栈、部署平台/模型工具导航、
  服务健康胶囊与桌面灵动岛、GPU 监控、传统算子工作台（workbench）、
  算子编辑器、训练页级拆分（`training/panels/`）、双击渲染检测结果窗、
  复盘页「前往流程图界面」跳转。
- **测试矩阵**：新增 `tests/modules/` 五大模块行为锁与训练页快照锁；
  新增 `tools/run_tests.py` 逐模块子进程测试运行器（Windows 大套件稳定跑法）。

### 变更

- **项目更名**：仓库/文档更名为 XCcv Multi-functional Platform，版本号去掉
  `-community` 后缀，首个全量开源版本为 0.8.0。
- **移除权重加解密体系**：训练 / 剪枝 / 轮次权重 / 流程包 / TensorRT 导出产物
  全部改为明文（`best.pt`、`best_pruned.pt`、`epoch_NNN.pt`、`.xvap` 明文容器、
  `.engine` 明文引擎）；加载旧版 `.xva/.xcs` 容器时给出明确迁移提示。
- 模型加载入口（registry）重构：按 ckpt format / `.engine` 元数据路由；
  TensorRT 引擎改用 `.engine` 后缀。
- `requirements.txt` 新增 `torch-pruning`、`onnx`、`psutil`；`onnxruntime`
  保留用于 EfficientSAM 辅助标注。
- 测试平台 `.xva` 相关文案/过滤器全部改为明文 `.pt` / `.engine` 口径。

### 移除

- 权重加密/解密工具窗（模型工具「权重加密 / 解密」卡片）与
  `engine/model_crypto.py` 加密容器实现。
- HALCON / VisionMaster 厂商桥接适配器（进程内调用实现与 HALCON 算子迁移
  映射器）；对应能力由「外部算子插件后端」接口承载，厂商适配器不再随仓库分发。

### 测试

- 全量回归：单测（历史锁 + 模块行为锁 + 页快照锁）与四平台离屏自检，
  推荐使用 `python tools/run_tests.py` 逐模块运行。

- CI 双平台（Ubuntu / Windows）全绿：测试运行器自动带齐子进程环境
  （UTF-8 输出、无显示器 Qt/matplotlib 前提、Windows 下 VC++ OpenMP
  运行库预加载），并修正跨平台测试的平台假设（WebEngine 平台选择、
  看门狗探针进程、线程加载等待、日志 glob 顺序）。

### 第三方许可变更

- 新增依赖：Torch-Pruning（MIT）、onnx（MIT）、psutil（BSD-3-Clause）、
  swagger-ui 静态资源（Apache-2.0，自托管于推理服务 /docs）。
- TensorRT 为可选外部运行库（Apache-2.0），不随仓库分发。
- 归属与全文见 `THIRD_PARTY_NOTICES.md` / `licenses/`。

## [0.7.3-community] - 2026-11-18

> 功能版本：新增 CIF / SubspaceAD 两种少样本异常检测后端与免训练范式 UI，
> 统一分数语义与复盘口径，补齐语言重建覆盖面与缺陷样本合成英文界面。

### 新增

- **训练平台：CIF 少样本异常检测后端**（DINO ViT-B/8 + 模糊超图，RGB 分支；
  记忆库共采样、Bi-TF-MP 传播、超边检索、z 标定；权重用户自备）。
- **训练平台：SubspaceAD 少样本异常检测后端**（DINOv2 特征 + PCA 子空间，
  k-shot 支持集 1~12、增强样本数可调；重构残差打分与 z 标定）。
- **免训练范式 UI**：隐藏轮次/批量/学习率等参数，进度按阶段（特征与建库 /
  标定 / 验证评估）展示，Loss 区提示“无损失曲线”，指标曲线支持 AUROC。
- **分数语义元数据**：模型声明 `conf` / `prob` / `z` 语义；测试平台滑条、
  复盘阈值面板与统一 JSON 按语义渲染（z 为无上界动态轴）。
- **复盘弱 GT 口径**：ANOMALY 按来源目录做图像级判定（OK 检出=过检、
  NG 零检出=漏检、NG 检出=正确）；分类按目录真值分对/错组。
- **界面语言**：训练项目窗随宿主语言重建；已加载模型时提示重开窗口；
  缺陷样本合成工具接入中英双语（DOM 词典 + 画布标签）。
- **合规**：CIF（MIT）与 SubspaceAD（Apache-2.0）源码归属头与许可全文、
  `THIRD_PARTY_NOTICES` 条目、`CITATIONS.md`、DCO 与 PR 模板。

### 变更

- 内置模型由 12 种增至 **14 种**（新增 CIF、SubspaceAD）。
- `requirements.txt` 新增 `timm`、`scikit-learn`、`anomalib`、`transformers` 固定版本。
- README 主界面截图与简介 docx 图 1 更新为 0.7.3 渲染。
- 训练产物保持平台明文 `best.pt`；骨架权重不随仓库/源码包分发。

### 修复

- 语言偏好文件由其他进程修改后，平台窗口未重建（进程缓存盲区）。
- ANOMALY 复盘把 OK 图误检计入 TP，导致精确率/召回率虚高。
- 已加载模型时切换语言导致权重丢失；现改为提示重开窗口。

### 测试

- `python -m unittest discover -s tests -p "test_*.py"`：**239 例通过**
  （0.7.2 的 194 例 + CIF/复盘/语义/语言回归 45 例；5 例 CIF 集成测试因
  本地无 DINO 权重按设计跳过）。
- `compileall` 与四平台离屏自检：通过。

### 第三方许可变更

- 新增 CIF（MIT）、SubspaceAD（Apache-2.0）、timm（Apache-2.0）、
  scikit-learn（BSD-3-Clause）、anomalib（Apache-2.0）、transformers（Apache-2.0）；
  均为 AGPL-3.0 兼容许可，归属与全文见 `THIRD_PARTY_NOTICES.md` / `licenses/`。
- 标准 DINO / DINOv2 权重为 Apache-2.0；仓库不分发权重，由用户自备。

## [0.7.2-community] - 2026-11-16

> 同步 V0.7.2 的功能版本：测试平台复盘四项修复 + 平台级**中文 / English 双语一键切换**。

### 新增

- **界面语言：中文 / English 一键切换**：主界面「设置」对话框选择语言，保存后全平台窗口自动切换生效
  （免重启：语言偏好文件监听，主界面即时重建、各平台窗口自动重建）；常驻界面文案、弹窗 / 文件对话框 /
  状态栏 / 提示气泡、matplotlib 与 pyqtgraph 图表文字、流程图 Web 画布（节点库 / 属性面板 / 页内文案）
  同步翻译；未覆盖文案自动回退中文。界面语言偏好存于 `platform_data/ui_lang.json`。
- **测试平台：已评估 / 未评估解耦**：项目复盘页新增范围切换——「已评估」显示 正确 / 漏检 / 过检 三组，
  「未评估」显示无标注生产图按 OK / NG 两组（NG = 有检出通过阈值的图）；统计行随范围切换口径。
- **测试平台：A/B 比对缓存与总览**：比对结果按（模型 A、参数、B 权重、批量指纹）缓存，误关窗口重开
  直接复用不再重推理；判定统计附「A优 / B优 / 一致 / 未评估」四段堆叠比例条。

### 变更

- **测试平台：阈值扫描曲线重设计**：曲线含义改为「阈值 = x 处各分组的**图数**」（与右侧分组 / 统计行
  完全同口径：恒有 正确 + 过检 + 漏检 = 已评估图数；score 维同样有漏检线）；已评估 / 未评估切换时
  曲线与数字行随之换口径，坐标轴仍只随数据集变化（切换不重排轴，阈值线不再被切出视图）。
- 未评估生产图的逐检出记录进入批量统计（OK / NG 扫描与分组的数据源，零重推理）。
- 界面文案精简：流程图页与项目复盘页的啰嗦说明移除（详细说明归使用文档）。

### 修复

- 维度阈值面板底部坐标轴刻度文字挤成一团（根因：对底部轴误用宽度钳制 API，刻度被压进左端几十像素）；
  现渲染级回归锁保护。
- 项目复盘页漏检曲线显示错误 / 不显示（旧曲线为检出实例口径且漏检仅几何维度可画，已随扫描曲线重设计一并解决）。
- 复判与回流、模型 A/B 比对对话框打开即崩溃（动态文案翻译函数漏导入，中文 / 英文模式均触发）；新增
  全库静态扫描回归锁防止再犯。

### 测试

- `python -m unittest discover -s tests -p "test_*.py"`：**194 例全部通过**（0.7.1 的 170 例 +
  0.7.2 新增回归 20 例 + 存量用例随新语义更新 4 例；含阈值面板渲染级回归、扫描曲线数值口径、
  范围切换联动、A/B 缓存复用、双语替换层 / 树遍历 / 语言持久化 / 真窗口集成、文案漏导入静态扫描）。
- 四平台离屏自检（主界面 / 训练 / 测试 / 流程图）：通过。
- 英文模式界面截图核对：主界面、测试平台全英文渲染。

## [0.7.1-community] - 2026-11-14

### 新增

- **测试平台：维度阈值面板重写**：固定坐标轴（置信度恒 0~1、面积/短边/长边/灰度差按本批数据
  自适应外扩取整）；带平滑线的散点曲线（正常 / 过检 / 漏检三线）；阈值支持拖线与数字键入双通道；
  前景占比维度从面板移除（流程图节点保留）。
- **测试平台：漏检维度数据**：漏检 GT 框的面积/短边/长边进入阈值统计（dims_missed），漏检曲线可画。
- **训练平台：图像增强全算子实时预览**：勾选 / 概率 / 参数调整即重新预览，预览信息标注本次生效算子。
- **训练平台：划分环形图贴合参数**：随「训练集比例 / 验证集比例」实时重绘，
  数量按 split_counts 与划分实现同口径推算。
- **工程：数据契约测试** `tests/test_data_contracts.py`（labelme→内部标注→YOLO 行往返一致性、
  流程图端口 schema 拒绝语义）；`pyproject.toml` 项目元数据；CI 单测覆盖随测试扩展。

### 变更

- 全平台 IOU 默认 0.2（测试平台滑条、项目复盘页、自动标注、阈值流程图模板与流程节点默认值）。
- UI 文案精简：括号补充说明移入 tooltip 与操作手册（界面文字简短精确）。
- 项目复盘页左栏 520px；逐类指标表取消末列拉伸、横向像素级滚动。

### 修复

- 训练平台项目卡片等待横幅在重开平台后不出现（repaint 同步绘制 + 最小可见时长）。
- 数据网格筛选 / 切换标签后缩略图空白（缓存图标回贴）。
- 全屏还原窗口后逐类指标表 AP@50 列异常拉宽、横向滑块难拖。
- 项目复盘页数据网格同类空白渲染问题。

### 测试

- `python -m unittest discover -s tests -p "test_*.py"`：**170 例全部通过**（test_v07_* 126 +
  engine purity 2 + test_v071_fixes 30 + 数据契约 12；2 个旧口径用例随 0.7.1 同步更新）。
- `python -m compileall -q xccv labelme tests tools`：通过。

## [0.7.0-community] - 2026-11-13

> 同步 V0.7.0 的功能版本。社区版包含标注 / 训练 / 测试 / 流程图（AI + 通用算子）/ 缺陷样本合成。

### 新增

- **训练平台：无监督异常检测（PatchCore-lite）**：新增 TaskType.ANOMALY 与 PatchCore 模型，
  OK/良品图建特征记忆库，输出异常热力图、连通域框与图像级分数；支持图像级 AUROC/AP 与 OK 误报率，
  测试平台可直接加载 `best.pt` 推理。
- **训练平台：OCR 字符识别（CRNN + CTC）**：新增 TaskType.OCR 与 CRNN 模型；labelme 矩形标注、
  label 即文本内容；训练产出字符集与权重，测试结果列表显示识别文本，统一 JSON detections 增 `text` 键。
- **训练平台：逐类指标表**：训练完成/历史详情显示类别、GT、检出、TP/FP/FN、精确率、召回率、AP@50。
- **训练平台：数据网格**：数据集缩略图墙，后台扫描 + 懒加载 + LRU；按标签/OK/未标注/忽略区域筛选。
- **训练平台：划分环形图、Loss 自动判读、缩放后小实例校验**。
- **训练平台：灰度训练、确定性训练、小目标检测头、负样本训练**。
- **训练平台：run_manifest.json**：记录环境指纹、数据指纹、完整参数快照与产物路径。
- **测试平台：标准 / 项目复盘双页**：复盘页按项目→训练记录自动批量推理训练集，
  结果按正确 / 漏检 / 过检 / 未评估四分组缩略图展示；一次推理后拖阈值只重分组，零重推理。
- **测试平台：六维阈值面板**：置信度 / 面积 / 短边 / 长边 / 前景占比 / 灰度差，
  红绿堆叠直方图 + 可拖线 + 实时 P/R/OK 误检；支持一键生成流程图模板。
- **测试平台：复判与一键回流**：正常/漏检/过检/存疑四状态持久化；
  勾选结果回流到数据集「待标注」，可直接用标注平台继续标。
- **测试平台：模型 A/B 比对**：第二模型后台复推，逐图给出 A优/B优/一致/未评估。
- **测试平台：推理统计**：首图预热、min/p50/avg/max 耗时、显存水位、疑似 GPU 掉频提示。
- **测试平台：OK 图呈现与统计**：OK 负样本占比、训练误检框/张、标注平台 [OK] 徽标与
  「把所在文件夹设为 OK/良品目录」。
- **标注平台：标注质量要点 + AI 复核疑似漏标**：帮助菜单新增质量要点与检测模型复核，
  模型检出但人工未标区域可逐条接受为矩形标注。
- **标注平台：AI 等待横幅**：模型加载/推理等待有顶部可见提示，失败自动解锁可重试。
- **流程图：3 个检出过滤算子**：短长边 / 前景占比 / 灰度差过滤，社区版算子总数 36 → 39；
  新增「检测→裁图→分类」级联模板（模板数 3 → 4）。
- **流程图：运行前选图兜底**：未选图时弹选择器，不再先加载模型后才发现没选图。
- **工程：0.7 回归测试随包**：`tests/` 共 128 例（test_v07_* 126 + engine purity 2；异常检测/OCR/逐类/阈值/复判/A-B/
  数据网格/OK 健康/忽略区域/复盘拆分），一条命令可复跑。

### 变更

- 版本号升至 `0.7.0-community`。
- 数据准备支持负样本独立划分、`__ignore__` 忽略区域近似过滤；YOLO 训练/验证统一 letterbox 几何。
- 训练平台项目配置新增 `use_negatives` / `p2_head` / `color_mode` / `deterministic` 字段，旧项目自动取默认值。
- **文档**：README 功能表、算子数、快速开始同步 0.7.0。

### 修复

- 分割验证器在 OK 负样本图上的空张量索引导致整批检出丢失（改为逐图隔离、自行还原坐标）。
- 标注平台 AI 模型加载失败后 `_ai_loading` 卡住导致后续点击无效。
- 阈值拖线越界、复盘页缓存残留、标准页入口拥挤等 0.7 界面测试发现的问题。

### 测试

- `python -m unittest discover -s tests -p "test_*.py"`：128 例全部通过（30.3s）。
- `python -m compileall -q xccv labelme`：通过。
- 离屏 UI 冒烟：训练平台（5 类任务）、测试平台（双页/复盘页）、流程图页、阈值面板、数据网格均实例化通过。
- 界面验收：主界面 → 训练平台任务下拉（异常检测/OCR）→ 测试平台标准/项目复盘切换 →
  标注平台 [OK]/帮助菜单 → 流程图编辑，均通过。

## [0.6.2-community] - 2026-11-12

### 修复

- `run_*.bat` 启动脚本改为**纯 ASCII**，消除 Windows 代码页差异导致的启动报错提示中文乱码；
  中文诊断指引移至 `tools/env_check.py`

### 新增

- 解释器指定文件 `python_path.txt`（一行完整路径；已加入 .gitignore，每台机器可不同），
  启动脚本候选解释器优先级扩展并逐一实测（`XCCV_PY` → `python_path.txt` → PATH `python` →
  `py -3` → 指定目录的 venv → 本目录 venv/.venv）
- 环境诊断脚本 `tools/env_check.py`：中文输出每个候选解释器可用性与失败原因
- 附录文档 `docs/XCcv社区版_项目简介.docx` 与主界面截图 `docs/images/main.png`

## [0.6.1-community] - 2026-11-11

首个开源发布版本（经发布前评审后发布）。

### 新增

- 标注平台：集成 labelme 5.8.1（vendored，含本地修改，见 `labelme/MODIFICATIONS.md`），
  矩形/多边形标注、自动保存、类别体系管理；AI 智能标注（S 智能多边形 / B 画笔 / L 单张智能标注 /
  目录批量预标注，基于 SAM / EfficientSAM，权重不随仓库分发）
- 训练平台：项目制管理；分类 / 检测 / 实例分割 10 种内置模型；快速配置与专家模式；
  工业优化模块（注意力 / DCNv2 / Focal 系损失等）；训练加速（AMP / TF32 / 早停）；
  切图训练；实时曲线与数据体检
- 测试平台：单图 / 批量推理，阈值实时调节，大图分块推理，结果导出（统一 JSON / labelme / COCO）
- 流程图模块：36 个 AI 与通用算子，Web 画布编排（LiteGraph.js），`.xvap` 打包，3 个模板
- 缺陷样本合成：泊松融合扩充缺陷样本（本地 FastAPI + 内嵌 Web，仅监听回环地址）
