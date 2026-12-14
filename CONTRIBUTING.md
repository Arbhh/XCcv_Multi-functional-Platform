# 贡献指南

感谢关注 XC视觉多功能平台（XCcv Multi-functional Platform）！

## 环境搭建

1. Windows 10/11（x64），Python 3.11；
2. 按 [README](README.md)「安装」章节创建虚拟环境并安装依赖（带 `-c constraints.txt`
   固定实测组合），或直接运行根目录 `install.bat`；
3. 源码克隆版另需 Node.js >=18 与 pnpm 10.34.9：`install.bat` 会自动构建
   `xccv/webapp/dist`（Web 平台启动前置）；也可在 `xccv/webapp/` 手工执行
   `corepack prepare pnpm@10.34.9 --activate && pnpm install --frozen-lockfile && pnpm build`；
4. 运行根目录 `run_main.bat` 确认主界面可打开。

## 开发实操

### 如何跑单测

```bat
:: 全量（逐模块子进程隔离，Windows 上避免 Qt 资源表上限；约 20 分钟）
python tools\run_tests.py

:: 只跑指定模块（点名带包路径）
python tools\run_tests.py tests.test_trn_platform tests.test_svc_service

:: 列出全部模块
python tools\run_tests.py --list

:: 全量 + 行覆盖率报告（60%% 门槛）
python tools\run_tests.py --cov
```

- 运行器自动注入 `XCCV_UI_LANG=zh`、`QT_QPA_PLATFORM=offscreen`，测试与 CI 同口径；
- 新用例并入既有领域模块（标注 ann / 训练 trn / 测试 tst / 服务 svc / 流程 flow /
  工具 tool），核心契约行为放 `tests/modules/`；版本回归集中在
  `tests/test_v084_regress.py` 一类统一出口模块；
- **升级 ultralytics 先跑契约组**：`python -m tests.contracts_ultralytics`
  （聚合版本敏感的导出/验证器/权重行为锁，见 tests/contracts_ultralytics/__init__.py）；
- 训练页结构快照锁：有意变更页面结构后运行 `python tools/gen_training_snapshot.py`
  重生成快照并在 CHANGELOG 登记；
- 提交前本地过一遍 `python tools\policy_lint.py`、`python tools\run_lint.py`
  （ruff 增量门）与 `python tools\doc_reconcile.py`（CI 同款门禁）；
  本地启用 pre-commit：`pip install pre-commit && pre-commit install`。

### 如何加流程算子

1. 在 `xccv/engine/flow/ops/` 新建或并入现有模块，定义算子类并挂 `@register_node`；
   `INPUTS`/`OUTPUTS` 声明端口与类型，参数用 `ParamSpec`（类型/默认值/范围）；
2. 纯逻辑实现放进算子类本体；图像类算子从 `ImageData.mat` 取像素；
   集合型输入按节点语义声明 HANDLES_LIST；
3. 行为测试并入 `tests/test_flow_ops.py`（契约级进 `tests/modules/test_mod_flow_engine.py`）；
4. 对账：`python tools/doc_reconcile.py` 静态统计 @register_node 类数，README 中英的
   算子数/节点数漂移会直接报错——改完算子同步改 README 两处数字；
5. 画布展示名/参数面板由注册元数据驱动，无需改前端。

### 如何改界面文案（i18n）

1. 中文为源语言：界面字符串一律 `tr("中文")` 包裹，动态消息同样走 tr；
2. 英文表在 `xccv/i18n_en.py`：新增 tr 站点必须同步补键，未命中回退中文；
3. 对账：`python tools/i18n_audit.py` 检查 tr 站点覆盖与英文表缺失（CI 报告步同款）；
4. 语言偏好持久化在 `platform_data/ui_lang.json`：测试涉及写盘时把
   `xccv.i18n._LANG_FILE` 重定向到临时目录，勿触真实用户偏好。

## 提交历史约定 / Commit history conventions

- **0.8.4 及以前为版本快照提交**（一版一个提交）；**0.8.5 起按子系统切片**：
  一版切成若干个 `type(scope): subject` 语义提交（build → engine → service →
  training → testing → annotation → modeltools → defectgen → shell → tools →
  tests → docs，scope 固定不变），经 PR `--no-ff` 合并进 master；
- 查看方式：`git log --first-parent master` 看版本脉络；`git log vX.Y.Z..vX.Y.Z+1`
  看单版改动；`git blame` / `git log -S` 可定位到具体文件与行；
- Commits up to 0.8.4 are per-version snapshots; starting with 0.8.5, each release is
  sliced into per-subsystem conventional commits merged into master via PRs. Use
  `git log --first-parent master` for the version line and a `vX.Y.Z..vX.Y.Z+1` range
  for a single release.

## 如何贡献

1. Fork 仓库并创建特性分支（`feat/xxx`、`fix/xxx`）；
2. 保持改动最小、聚焦单一问题；新增代码风格与所在模块保持一致
   （命名、注释密度、中文注释惯例）；
3. 涉及新依赖时：确认许可证与本项目（AGPL-3.0 + GPLv3 组件）兼容，
   并同步更新 `requirements.txt` 与 `THIRD_PARTY_NOTICES.md`；
4. 修改 `labelme/` 内文件时，同步更新 `labelme/MODIFICATIONS.md`（GPLv3 §5a 要求）；
5. 提交 PR 并清晰描述变更内容与验证方式。

## 第三方代码与依赖准入

| 上游许可 | 处置 |
|---|---|
| MIT / BSD-2 / BSD-3 | 可入；保留版权声明与许可全文 |
| Apache-2.0 | 可入；附许可全文，保留 NOTICE/版权声明，修改文件标注 "modified"；与 AGPL-3.0 兼容，无需进程隔离 |
| GPL-2.0+/GPL-3.0 | 可入；按 AGPL-3.0 组合分发，保留原声明 |
| LGPL-2.1/3.0 | 仅动态链接；不复制源码进主包 |
| CC BY-NC / 无许可证 / 自定义非商用 | **禁入**代码与权重链 |
| 论文代码但仓库无 LICENSE | 视为“无许可证”，**禁入**；只能阅读论文后净室重实现并声明 |

**模型权重**是独立许可对象：仓库不分发任何权重；新增后端只能走“用户自备/可选下载”
路径，不提交 `.pt/.pth/.onnx` 或 Hugging Face 缓存目录。

## 开发者原创声明（DCO）

本项目采用 Developer Certificate of Origin（DCO）1.1。提交时请使用：

```bash
git commit -s -m "feat: ..."
```

`-s` 会在提交信息末尾添加：

```
Signed-off-by: Your Name <your@email>
```

该声明表示你确认：①贡献由你原创，或你有权按本项目许可提交；②你同意贡献按
[AGPL-3.0](LICENSE) 随本仓库分发。PR 模板中的 sign-off 勾选项为必填。

## PR 第三方来源声明

涉及第三方代码、算法移植、模型权重或数据集时，PR 描述必须填写：

- 来源 URL 与版本/commit；
- 上游许可证（SPDX）；
- 是否复制了代码（是/否）；若否，是否为阅读后净室重实现；
- 权重来源与许可（若涉及）；
- 是否已更新 `THIRD_PARTY_NOTICES.md` / `CITATIONS.md`。

## 污染协议

接触过与本项目许可不兼容的代码（如 CC BY-NC、无许可证、非商用条款）后，
不得把其实现细节直接改写进本仓库；如确有参考，须在 PR 中先向维护者声明，
由维护者判断是否需要净室重实现与记录。

## 注意事项

- 本仓库不分发模型权重，请勿提交任何 `.pt/.pth/.onnx` 文件（.gitignore 已拦截）；
- 请勿提交真实生产图片、客户数据或任何敏感信息；测试素材使用合成数据；
- 提交前自查不引入密钥 / Token / 内网地址；
- 大型二进制文件（docx、截图、演示数据）请先与维护者确认，避免仓库膨胀。

## 许可

提交的贡献将按 [AGPL-3.0](LICENSE) 授权随本仓库分发。
