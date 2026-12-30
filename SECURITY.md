# 安全策略

## 支持的版本

| 版本 | 支持状态 |
|---|---|
| 0.9.x | ✅ 支持 |
| 0.8.x | ⚠️ 仅安全修复 |
| 0.7.x 及更早 | ❌ 停止支持 |

## 报告漏洞

请**勿**在公开 Issue 中报告安全漏洞。请通过以下方式私下联系维护者：

- GitHub Security Advisories（推荐，仓库 Security 标签页 → Report a vulnerability）
- 邮箱：[arbhh0@163.com](mailto:arbhh0@163.com)

我们将在收到报告后尽快回复。感谢负责任披露。

## 设计边界说明

- 本项目为**离线桌面应用**：缺陷样本合成的内嵌 Web 服务仅监听 `127.0.0.1` 回环地址；
  推理服务默认同样仅监听回环——跨机部署需在部署平台显式切换监听地址并确认路径白名单；
- **推理服务安全边界**：所有业务端点要求 API Key（`X-XCcv-Key` 头，`/v1/health` 除外，
  供监控探活），含 `/v1/admin/shutdown`（无 Key 无法停服）；任何端点不返回权重字节；
  非回环监听时强制启用模型路径白名单；并发准入闸（信号量）超限直接拒绝（429），
  不做无界排队；
- **上传护栏**：推理服务默认限制单请求批量张数（`max_batch`，默认 32，超出 400）、
  请求体体积（`max_upload_mb`，默认 100 MB，超出 413）与单图像素
  （`max_pixels`，默认 50M，超出 413）；均可经 `platform_data/service/config.json` 调整；
- **缺陷合成目录边界**：批量作业的背景目录与输出目录限定在 `platform_data`
  （默认根）与显式登记的授权目录（`platform_data/defectgen/allowed_dirs.json`，
  界面在用户确认后登记）内，越界请求返回 400；
- **权重信任边界（0.8.6 收口）**：模型/流程/算子包一律按**不可信输入**对待。
  加载口径分级：
  1. **自有格式（`format=="xccv-*"`）**：统一经 `xccv/engine/ckpt_safe.py`
     （`torch.load(weights_only=True)` + numpy 白名单）加载——纯数据反序列化，
     不执行任意代码；旧格式剪枝产物（内嵌整网对象）会被拒绝并给出重新剪枝指引；
  2. **剪枝产物 v2**：结构描述 + `state_dict`（无 pickle 对象面），加载侧按
     state_dict 形状重建网络；
  3. **ultralytics 权重（上游格式，含整网对象）**：无法 `weights_only` 加载——
     仅限**本机训练产物**与**显式选择的本地文件**两条入口（训练瘦身落盘、
     YOLO 加载点）；跨机部署走模型路径白名单（`model_dirs`），外部来源权重
     不经白名单无法进入；
  4. **运行时自动下载的官方权重**（SAM/DINO/torchvision）：条目带官方 SHA-256
     指纹，下载后强校验（不符即删除重下）；无指纹条目禁走加速镜像，只许
     官方域名（见 `tools/check_weight_hashes.py` CI 门）。
  **投毒风险声明**：pickle 权重 = "加载即执行代码"。平台已将自有格式全部
  收敛到 weights_only 面，但 ultralytics 上游格式仍是 pickle——请勿加载
  来源不明的 `.pt/.pth`；对外提供服务的部署，应在白名单目录存放**本机训练
  或官方渠道**获取的权重；
- **反向代理信任链（0.8.6 收口）**：服务按"实际客户端"判定可见性（脱敏、
  `?api_key=` 放行、health 分级）。同机 nginx 反代部署时，`config.json`
  的 `trusted_proxies`（默认 `["127.0.0.1/32", "::1/128"]`）声明的代理才被
  采信 `X-Forwarded-For`——不可信来源伪造的 XFF 不改变判定，远端流量不会被
  误判为本机；代理未配置或链条外置于 `trusted_proxies` 时，请将列表补全。
  **部署硬性前提**：反向代理必须以追加方式写入真实对端 IP（如 nginx
  `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;`）；若代理把
  客户端自带的 XFF 原样透传而不追加，远端可伪造 `X-Forwarded-For: 127.0.0.1`
  冒充回环（鉴权仍需要 Key，但会泄露 health 详情并放开 `?api_key=` 通道）。
  流程结果 `source.path` 仅对实际回环客户端或 `debug_paths: true` 回显，
  远端一律置空；
- **路径脱敏（0.8.6 收口）**：`/v1/models/status` 与 `/v1/flows/status` 对外
  只回文件名；错误响应在非实际回环客户端下经 `sanitize_error` 剥离服务端
  内部路径（回环保留原文便于排障）；
- 流程图「自定义算子」功能会在本地执行用户自己编写的脚本（含 `exec`），
  该能力面向本机使用者，已实施 AST 白名单安检（见 `xccv/engine/flow/custom_ops.py`），
  请勿将不受信任的流程 JSON 投入运行；
  **注入面口径（0.8.6 评估）**：脚本环境注入 `np / cv2 / math` 与
  `ImageData / Geometry / MeasureResult / NumberVal` 四个类型构造器——
  为图像处理功能的最小充分集；import 白名单同四模块 + `statistics`。
  **这是防误用的受控环境，不是对抗恶意代码的安全沙箱**——算子文件
  （`.op.json` / `.xcvop`）请只载入本机创建或可信来源的定义；
- 模型权重不随仓库分发，请从官方渠道获取，谨防来源不明的权重文件。
