"""错误提示可操作化：错误码 → 常见原因/排查步骤统一映射。

单一真相源：服务侧 error_envelope（xccv/service/api/schemas.py）命中目录时
注入 hint；UI 侧（webapp/src/bridge/errorHints.tsx）按同一 code 口径本地
解析多语言文案。覆盖高频 20+ 类：桥 code（bad_args/internal/...）、服务
error_<status> 口径、消息片段兜底匹配（显存/端口/文件等更细归因）。
未命中返回 None，调用方按原样展示错误信息。
"""

from __future__ import annotations

# code → 语言 → (原因, [排查步骤, ...])。code 同时收录桥 code 与服务
# error_<status> 口径；两端共用同一套键（两侧统一出口）。
_CATALOG: dict[str, dict[str, tuple[str, list[str]]]] = {
    "bad_args": {
        "zh": ("参数不合法", [
            "检查输入的路径、端口、数值范围是否符合界面提示",
            "文件类参数请确认目标存在且非空"]),
        "en": ("Invalid arguments", [
            "Check the path, port and numeric ranges against the on-screen hints",
            "For file arguments make sure the target exists and is not empty"]),
    },
    "internal": {
        "zh": ("内部错误", [
            "查看日志定位（界面平台看 testing.log，推理服务看服务日志）",
            "携带日志中的异常栈到设置→关于反馈"]),
        "en": ("Internal error", [
            "Check the logs (platform pages: testing.log; inference service: service log)",
            "Report via Settings → About with the stack trace from the log"]),
    },
    "not_found": {
        "zh": ("目标不存在", [
            "确认项目/训练记录/模型文件未被移动、重命名或删除",
            "刷新列表后重试（扫描以当前磁盘状态为准）"]),
        "en": ("Target not found", [
            "Make sure the project / run / model file was not moved, renamed or deleted",
            "Refresh the list and retry (scans reflect the current disk state)"]),
    },
    "unsupported": {
        "zh": ("当前宿主不支持该操作", [
            "浏览器开发态缺少宿主 gui 钩子，属预期限制",
            "请用桌面壳（XCcv 主界面）执行该操作"]),
        "en": ("Not supported by this host", [
            "In browser dev mode host gui hooks are absent — expected limitation",
            "Run this action from the desktop shell (XCcv main window)"]),
    },
    "busy": {
        "zh": ("任务进行中", [
            "等待当前任务完成，或先取消现有任务",
            "同类任务不并行：剪枝/加速/推理各自有并发闸"]),
        "en": ("A task is already running", [
            "Wait for the current task to finish or cancel it first",
            "Same-type tasks do not run in parallel: prune / accel / infer each have a concurrency gate"]),
    },
    "unknown_command": {
        "zh": ("未知命令（界面与宿主版本不匹配）", [
            "重启桌面壳使界面与后端回到同一版本",
            "仍复现请检查 xccv/webapp/dist 是否为当前源码构建产物"]),
        "en": ("Unknown command (UI/host version mismatch)", [
            "Restart the desktop shell so UI and backend return to the same version",
            "If it persists, verify xccv/webapp/dist was built from the current source"]),
    },
    "timeout": {
        "zh": ("响应超时", [
            "任务数据量大或 GPU 繁忙时首响应偏慢，可稍后重试",
            "降低批量/并发后重试；确认推理服务仍在运行"]),
        "en": ("Response timed out", [
            "First responses are slow on large inputs or a busy GPU — retry later",
            "Reduce batch/concurrency and retry; make sure the inference service is still running"]),
    },
    "connecting": {
        "zh": ("桥未就绪", [
            "宿主握手未完成，等待数秒后重试",
            "长时间未恢复请重启平台窗口"]),
        "en": ("Bridge not ready", [
            "Host handshake has not finished — wait a few seconds and retry",
            "If it never recovers, reopen the platform window"]),
    },
    "send": {
        "zh": ("通信失败", [
            "确认宿主进程仍在运行（任务栏/托盘）",
            "重启平台窗口重建通道"]),
        "en": ("Send failed", [
            "Make sure the host process is still running (taskbar / tray)",
            "Reopen the platform window to rebuild the channel"]),
    },
    "closed": {
        "zh": ("桥已关闭", [
            "宿主窗口已退出；重新打开平台窗口",
            "若为意外退出请查看日志中的崩溃栈"]),
        "en": ("Bridge closed", [
            "The host window has exited; reopen the platform window",
            "For unexpected exits check the log for a crash stack"]),
    },
    "network": {
        "zh": ("网络异常", [
            "确认服务地址与端口可达（浏览器直连该地址测试）",
            "检查防火墙/代理是否拦截本机回环"]),
        "en": ("Network error", [
            "Verify the service address and port are reachable (test by opening the address directly)",
            "Check firewall / proxy rules for loopback interference"]),
    },
    "http": {
        "zh": ("桥服务响应异常", [
            "确认桥服务端口未被占用且服务已启动",
            "重启平台窗口后重试"]),
        "en": ("Bridge service responded abnormally", [
            "Make sure the bridge port is free and the service is up",
            "Restart the platform window and retry"]),
    },
    "error_400": {
        "zh": ("请求不合法", [
            "对照接口文档核对请求体字段与取值范围",
            "图片类请求确认已按接口要求编码"]),
        "en": ("Bad request", [
            "Check the request body fields and value ranges against the API docs",
            "For image requests verify the encoding required by the API"]),
    },
    "error_401": {
        "zh": ("API Key 无效或缺失", [
            "请求头携带 X-API-Key，值与服务端配置一致",
            "服务端更换 Key 后客户端需同步更新"]),
        "en": ("API key invalid or missing", [
            "Send the X-API-Key header matching the server-side key",
            "After the server key rotates, update clients to the new value"]),
    },
    "error_403": {
        "zh": ("禁止访问", [
            "请求路径不在服务端白名单目录内",
            "把模型/流程文件移入白名单目录或在服务端放宽目录配置"]),
        "en": ("Forbidden", [
            "The requested path is outside the server allow-list directories",
            "Move model/flow files into an allow-listed directory or widen the server config"]),
    },
    "error_404": {
        "zh": ("资源不存在", [
            "模型/流程须先经 load 接口加载再推理",
            "确认 model_id/flow_id 与加载时返回的一致"]),
        "en": ("Resource not found", [
            "Load the model / flow via the load endpoint before inference",
            "Make sure model_id / flow_id matches what the load call returned"]),
    },
    "error_413": {
        "zh": ("上传超限", [
            "单文件体积或批量总字节超过服务上限",
            "压缩图片/减少单批张数，或调大服务端 max_upload_mb"]),
        "en": ("Upload too large", [
            "The file size or batch total exceeds the server limit",
            "Compress images / shrink the batch, or raise max_upload_mb on the server"]),
    },
    "error_429": {
        "zh": ("推理队列已满", [
            "请求准入队列（queue_size）或模型/流程串行锁等待超时",
            "按 Retry-After 退避重试，或调大 queue_size / infer_wait_s"]),
        "en": ("Inference queue is full", [
            "Request admission (queue_size) or the model/flow serial lock timed out",
            "Retry with the Retry-After delay, or raise queue_size / infer_wait_s"]),
    },
    "error_500": {
        "zh": ("服务内部错误", [
            "查看服务日志中的异常栈（回环请求保留原文便于定位）",
            "确认模型文件完整、依赖版本与服务端一致"]),
        "en": ("Server internal error", [
            "Check the exception stack in the service log (loopback requests keep the original text)",
            "Verify the model file is intact and dependency versions match the server"]),
    },
    # ---- 消息片段归因（比状态码更细的高频根因） ----
    "gpu_oom": {
        "zh": ("显存不足（CUDA out of memory）", [
            "减小 batch_size 或输入分辨率",
            "关闭其他占用显存的程序；必要时换更小模型"]),
        "en": ("GPU out of memory (CUDA OOM)", [
            "Reduce batch_size or input resolution",
            "Close other GPU-heavy programs; switch to a smaller model if needed"]),
    },
    "model_missing": {
        "zh": ("模型未加载或权重缺失", [
            "先在模型面板加载权重再推理",
            "确认权重路径存在且格式受支持（.pt/.engine）"]),
        "en": ("Model not loaded or weights missing", [
            "Load the weights in the model panel before inference",
            "Make sure the weights path exists and the format is supported (.pt/.engine)"]),
    },
    "file_missing": {
        "zh": ("文件或目录不存在", [
            "确认路径未被移动/删除，且盘符大小写正确",
            "用「打开目录」按钮核对实际位置"]),
        "en": ("File or directory not found", [
            "Make sure the path was not moved/deleted and the drive letter is correct",
            "Use the \"Open directory\" button to verify the actual location"]),
    },
    "decode_failed": {
        "zh": ("图片解码失败", [
            "确认文件为受支持格式（jpg/png/bmp/tif）且未损坏",
            "中文路径乱码场景改用 ASCII 路径重试"]),
        "en": ("Image decode failed", [
            "Make sure the file is a supported format (jpg/png/bmp/tif) and not corrupted",
            "For non-ASCII path issues retry from an ASCII path"]),
    },
    "port_conflict": {
        "zh": ("端口占用或不合法", [
            "换一个空闲端口（1024~65535）",
            "用 netstat 查找并释放占用进程后重试"]),
        "en": ("Port in use or invalid", [
            "Pick a free port (1024-65535)",
            "Find and release the occupying process (netstat) and retry"]),
    },
    "permission_denied": {
        "zh": ("权限不足", [
            "确认目标目录未被只读/占用保护",
            "以管理员运行或把输出目录改到用户可写位置"]),
        "en": ("Permission denied", [
            "Make sure the target directory is not read-only or locked",
            "Run as administrator or move the output directory to a user-writable location"]),
    },
}

# 消息片段 → 归一 code（顺序即优先级；作为 code 未命中时的兜底归因）。
_PATTERNS: list[tuple[str, str]] = [
    ("out of memory", "gpu_oom"),
    ("显存", "gpu_oom"),
    ("CUDA", "gpu_oom"),
    ("API Key", "error_401"),
    ("队列已满", "error_429"),
    ("端口", "port_conflict"),
    ("未加载", "model_missing"),
    ("权重", "model_missing"),
    ("不存在", "file_missing"),
    ("No such file", "file_missing"),
    ("解码", "decode_failed"),
    ("cannot identify image", "decode_failed"),
    ("超时", "timeout"),
    ("timed out", "timeout"),
    ("权限", "permission_denied"),
    ("Access is denied", "permission_denied"),
]


def hint_for(code: str, message: str = "", lang: str = "zh") -> dict | None:
    """查提示：code 精确命中优先，消息片段兜底；未命中返回 None。"""
    entry = _CATALOG.get(code)
    if entry is None:
        for frag, normalized in _PATTERNS:
            if frag in message:
                entry = _CATALOG.get(normalized)
                if entry is not None:
                    break
    if entry is None:
        return None
    picked = entry.get(lang) or entry["zh"]
    return {"reason": picked[0], "steps": list(picked[1])}


def catalog_codes() -> list[str]:
    """目录键清单（测试/文档对账用）。"""
    return sorted(_CATALOG)
