"""流程图打包格式 .xvap：流程图（节点/连线/参数，含所选模型引用）+ 引用的
模型文件本体，打包为单一文件（明文容器，可直接分发）。

payload 布局：
    b"XVAP" + <I json 长度> + <I 模型个数>
    + JSON（流程图：nodes/links/参数；模型节点记录模型文件名）
    + 每个模型: <H 文件名长> 文件名 <I 数据长> 数据（模型文件原字节，如
      best.pt / .engine）
"""

import io
import json
import logging
import struct
import zipfile
from pathlib import Path, PureWindowsPath

log = logging.getLogger(__name__)

_MAGIC = b"XVAP"

# 模型引用参数键（预留扩展接口）：两代流程 AI 节点分别用 model_file /
# model_path——收集/解包改写一律遍历本表，新增引用键时只改这里。
MODEL_PARAM_KEYS = ("model_file", "model_path")

# 解包收口：成员数 / 总长上限与成员名白名单（桌面与服务共用本层，恶意包
# 在解析层即拒，防路径穿越写盘与资源放大）
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 128
MAX_TOTAL_BYTES = 8 * 1024 * 1024 * 1024
ALLOWED_MODEL_SUFFIXES = (".pt", ".engine", ".ovir", ".onnx")


def _check_member_name(name: str) -> None:
    """成员名净化：拒绝路径分隔符 / 穿越 / 绝对路径与非白名单后缀。"""
    if (not name or name in (".", "..") or "/" in name or "\\" in name
            or Path(name).is_absolute() or Path(name).name != name):
        raise ValueError(f".xvap 成员名含路径穿越或分隔符: {name!r}")
    if Path(name).suffix.lower() not in ALLOWED_MODEL_SUFFIXES:
        raise ValueError(
            f".xvap 成员后缀不在白名单 {ALLOWED_MODEL_SUFFIXES}: {name!r}")


def model_refs(node: dict) -> list[tuple[str, str]]:
    """节点里出现的模型引用 [(参数键, 值)]（按 MODEL_PARAM_KEYS 顺序去空）。

    公开 API：.xvap 打包/解包/画布导入三处共用——桌面与服务端
    识别"节点引用了哪些模型文件"的唯一口径。
    """
    props = node.get("properties") or node.get("params") or {}
    return [(k, str(props.get(k) or "").strip()) for k in MODEL_PARAM_KEYS
            if str(props.get(k) or "").strip()]


# 兼容别名（历史引用点逐步迁移）
_model_refs = model_refs


def pack_xvap(flow: dict, models: dict[str, bytes]) -> bytes:
    """流程图 + 模型文件字节 → .xvap payload 字节。"""
    flow_b = json.dumps(flow, ensure_ascii=False).encode("utf-8")
    parts = [_MAGIC, struct.pack("<II", len(flow_b), len(models)), flow_b]
    for name, data in models.items():
        name_b = name.encode("utf-8")
        parts.append(struct.pack("<H", len(name_b)) + name_b
                     + struct.pack("<I", len(data)) + data)
    return b"".join(parts)


def unpack_xvap(payload: bytes,
                max_total_bytes: int | None = None) -> tuple[dict, dict[str, bytes]]:
    """解析 .xvap 明文 payload → (流程图, {文件名: 模型字节})。

    成员名强制净化（拒绝穿越 / 分隔符 / 非白名单后缀），成员数与总长
    上限收口。max_total_bytes 覆盖模型总长上限（默认 8 GiB 桌面口径；
    服务端上传面按 max_upload_mb 传入统一口径）。
    """
    cap = MAX_TOTAL_BYTES if max_total_bytes is None else max(1, int(max_total_bytes))
    if not payload.startswith(_MAGIC):
        raise ValueError("不是有效的 .xvap 流程包（魔数不匹配）")
    if len(payload) < 12:
        raise ValueError(".xvap 文件过短（不足 12 字节头部），文件疑似损坏")
    n_json, n_models = struct.unpack_from("<II", payload, 4)
    if n_json > MAX_JSON_BYTES or n_models > MAX_MEMBERS:
        raise ValueError(".xvap 超出解包上限（JSON 长度 / 成员数）")
    if len(payload) > MAX_JSON_BYTES + cap:
        raise ValueError(".xvap 总长超出解包上限")
    off = 12
    if off + n_json > len(payload):
        raise ValueError(".xvap 流程 JSON 区被截断")
    flow = json.loads(payload[off:off + n_json].decode("utf-8"))
    off += n_json
    models: dict[str, bytes] = {}
    total = 0
    for _ in range(n_models):
        if off + 2 > len(payload):
            raise ValueError(".xvap 成员区被截断")
        (n_name,) = struct.unpack_from("<H", payload, off)
        off += 2
        if off + n_name > len(payload):
            raise ValueError(".xvap 成员区被截断")
        name = payload[off:off + n_name].decode("utf-8")
        off += n_name
        _check_member_name(name)
        if name in models:
            raise ValueError(f".xvap 模型成员重名：{name!r}")
        if off + 4 > len(payload):
            raise ValueError(".xvap 成员区被截断")
        (n_data,) = struct.unpack_from("<I", payload, off)
        off += 4
        total += n_data
        if total > cap:
            raise ValueError(".xvap 模型总长超出解包上限")
        if off + n_data > len(payload):
            raise ValueError(".xvap 模型数据被截断")
        models[name] = payload[off:off + n_data]
        off += n_data
    return flow, models


def save_xvap(path, flow: dict, models: dict[str, bytes]) -> None:
    """打包落盘为 .xvap（明文容器，流程与模型文件原字节保存）。"""
    payload = pack_xvap(flow, models)
    Path(path).write_bytes(payload)


def load_xvap(path, max_total_bytes: int | None = None) -> tuple[dict, dict[str, bytes]]:
    """读取 .xvap → (流程图, {文件名: 模型字节})；先按文件大小校验上限再读入内存。"""
    p = Path(path)
    cap = MAX_TOTAL_BYTES if max_total_bytes is None else max(1, int(max_total_bytes))
    if p.stat().st_size > MAX_JSON_BYTES + cap:
        raise ValueError(".xvap 总长超出解包上限")
    return unpack_xvap(p.read_bytes(), max_total_bytes)


def collect_model_files(flow: dict) -> dict[str, bytes]:
    """扫描流程中模型节点引用的模型文件，读取字节（用于打包）。

    同时识别两代 AI 节点的引用键（model_file / model_path），只认单一
    键会静默丢权重。
    """
    models: dict[str, bytes] = {}
    for node in flow.get("nodes", []):
        for _key, name in _model_refs(node):
            if name in models or Path(name).name in models:
                continue
            p = Path(name)
            if not p.is_file():
                raise FileNotFoundError(f"模型节点引用的文件不存在: {name}")
            models[p.name] = p.read_bytes()
    return models


def looks_like_torch_pickle_bytes(data: bytes) -> bool:
    """torch/ultralytics 权重容器字节识别：zip 容器（含 .pkl 记录）或
    pickle 流魔数（0x80）。内嵌模型与外部模型走同一判定口径。"""
    with io.BytesIO(data) as buf:
        try:
            with zipfile.ZipFile(buf) as zf:
                return any(n.endswith(".pkl") for n in zf.namelist())
        except zipfile.BadZipFile:
            pass
    return data[:1] == b"\x80"


def embedded_model_notices(models: dict[str, bytes]) -> list[str]:
    """导入 .xvap 的内嵌模型提示（pickle 容器检测，导入方负责浮出）。"""
    hits = [name for name, data in models.items()
            if looks_like_torch_pickle_bytes(data)]
    if not hits:
        return []
    return ["内嵌模型（" + "、".join(sorted(hits)) + "）为 pickle 反序列化"
            "格式，随流程包分发：请确认来源可信。"]


def unpack_to_dir(path, max_total_bytes: int | None = None,
                  notices: list | None = None) -> tuple[dict, "Path"]:
    """解包 .xvap 到同级：内嵌模型写入「流程模型/」，节点模型引用键改写为
    该目录下的绝对路径（画布编辑/运行/打包可直接使用）。

    返回 (流程 dict, 模型目录)。do_open / _materialize_xvap 共用，
    模型引用键的识别与改写以 MODEL_PARAM_KEYS 为准。
    传入 notices 列表时回填内嵌 pickle 模型的导入提示（不改变返回值）。
    """
    flow, models = load_xvap(path, max_total_bytes)
    # 按包名分子目录存放模型：多个流程包共用同一父目录时互不覆盖同名模型。
    # 包名净化：Path("..xvap").stem == "." / Path("...xvap").stem == ".."
    # 会把 out_dir 解析到包的父目录（解包写穿）；拒绝 . / .. / 分隔符。
    import re as _re

    stem = Path(path).stem
    stem = _re.sub(r"[^0-9A-Za-z_.\-\u4e00-\u9fff]", "_", stem)
    if not stem or stem in (".", "..") or not stem.strip("."):
        stem = "flow"
    base_dir = (Path(path).parent / "流程模型").resolve()
    out_dir = (base_dir / stem).resolve()
    if out_dir.parent != base_dir:
        raise ValueError(f".xvap 文件名非法（解包目标越界）：{Path(path).name!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in models.items():
        (out_dir / PureWindowsPath(name).name).write_bytes(data)
    for n in flow.get("nodes", []):
        props = n.setdefault("properties", {})
        for key, name in _model_refs(n):
            # name 可能来自跨机 payload（Windows 反斜杠路径）——Linux 的
            # Path 不认反斜杠，PureWindowsPath 才能取到真实 basename
            props[key] = str(out_dir / PureWindowsPath(name).name)
    notice = embedded_model_notices(models)
    if notice:
        log.info(".xvap 导入提示: %s", notice[0])
        if notices is not None:
            notices.extend(notice)
    return flow, out_dir


def unpack_to_dir_with_notices(path, max_total_bytes: int | None = None
                               ) -> tuple[dict, "Path", list[str]]:
    """解包 .xvap 并强制返回内嵌模型提示（服务端/流程页等调用方统一出口）。"""
    notices: list[str] = []
    flow, out_dir = unpack_to_dir(path, max_total_bytes, notices=notices)
    return flow, out_dir, notices

