"""labelme 数据集标签批量操作纯逻辑（替换 / 删除 / 迁移）。

约定：
- 数据集目录（含各级子目录）按"图片 + 同名 .json"成对组织；无 json 的
  图片视为未标注样本；
- 所有操作均分两步：plan_* 只读扫描生成预览条目，apply_* 按预览执行；
- JSON 改写保留其余全部字段原样（shapes/flags/imagePath/imageData 等），
  以 utf-8 ensure_ascii=False 落盘；
- 匹配口径：plain 模式为标签全等；regex 模式为 re.fullmatch（整词正则）。
"""

import json
import logging
import os.path as osp
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class SamplePair:
    """一个样本对：image 为主键；json 为 None 表示未标注。"""

    image: Path
    json: Path | None = None

    @property
    def labeled(self) -> bool:
        return self.json is not None


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, data) -> None:
    """原子改写 + 同目录 .bak 备份：标注文件是用户劳动成果，改写损坏或
    误替换都可从备份原样找回（备份仅保留最近一次）。"""
    from ..io_utils import _atomic_write_text

    try:
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    except OSError as exc:
        log.debug("标注备份失败（改写继续）: %s: %s", path, exc)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    _atomic_write_text(path, text)


def scan_pairs(root: Path) -> list:
    """递归扫描目录（含各级子目录）生成样本对列表。

    以图片为锚匹配同目录同名 .json（扩展名与主干比较不区分大小写）；
    另纳入"有 json 无图片"的对（图片缺失，image 字段指向不存在的文件，
    迁移/删除时仍可成对处理）。图片对按源图完整路径排序，孤儿 json 随后
    按目录/主干排序，结果可复现。
    """
    root = Path(root)
    images: list = []
    json_index: dict = {}
    from ..io_utils import iter_files

    for p in sorted(iter_files(root, skip_hidden_files=False,
                               skip_hidden_dirs=False)):
        suffix = p.suffix.lower()
        if suffix == ".json":
            json_index.setdefault((p.parent, p.stem.lower()), p)
        elif suffix in IMAGE_EXTS:
            images.append(p)
    pairs: list = []
    seen_json = set()
    for p in images:
        jp = json_index.get((p.parent, p.stem.lower()))
        if jp is not None:
            seen_json.add(jp)
            pairs.append(SamplePair(image=p, json=jp))
        else:
            pairs.append(SamplePair(image=p, json=None))
    for key in sorted(json_index):
        jp = json_index[key]
        if jp not in seen_json:
            pairs.append(SamplePair(image=jp.with_suffix(""), json=jp))
    return pairs


def iter_labels(pair: SamplePair) -> set:
    """一个样本对的标签集合（形状 label + 图片级 flags 键）。"""
    if pair.json is None:
        return set()
    try:
        data = _load_json(pair.json)
    except Exception:  # noqa: BLE001  扫描面：坏文件按无标签处理
        log.debug("label json read failed (treat as unlabeled): %s", pair.json)
        return set()
    labels = set()
    for s in data.get("shapes", []):
        lab = s.get("label")
        if lab:
            labels.add(lab)
    for k in (data.get("flags") or {}):
        labels.add(k)
    return labels


def _match(label: str, old: str, regex: bool) -> bool:
    if regex:
        try:
            return re.fullmatch(old, label) is not None
        except re.error:
            return False
    return label == old


# ---------------------------------------------------------------- 替换


@dataclass
class ReplaceEntry:
    """一条替换预览：目标 json + 命中的形状序号与新旧标签。"""

    json_path: Path
    hits: list = field(default_factory=list)  # [(shape_idx, old_label, new_label)]
    flag_key_hits: list = field(default_factory=list)  # [(scope, old_key, new_key)]


def plan_replace(pairs: list, old: str, new: str, regex: bool = False) -> list:
    """生成标签替换预览（不改盘）。flags 键同步替换（图片级与形状级）。"""
    entries = []
    for pair in pairs:
        if not pair.labeled:
            continue
        try:
            data = _load_json(pair.json)
        except Exception:  # noqa: BLE001  扫描面：坏文件跳过并计数
            log.debug("label json read failed (replace plan skips): %s", pair.json)
            continue
        entry = ReplaceEntry(json_path=pair.json)
        for idx, s in enumerate(data.get("shapes", [])):
            lab = s.get("label") or ""
            if _match(lab, old, regex):
                entry.hits.append((idx, lab, new))
        for scope in ("image", "shape"):
            if scope == "image":
                flag_keys = list((data.get("flags") or {}).keys())
            else:
                flag_keys = []
                for s in data.get("shapes", []):
                    flag_keys.extend((s.get("flags") or {}).keys())
            for k in flag_keys:
                if _match(k, old, regex):
                    entry.flag_key_hits.append((scope, k, new))
        if entry.hits or entry.flag_key_hits:
            entries.append(entry)
    return entries


def apply_replace(entries: list) -> dict:
    """执行替换，返回统计（改动文件数 / 形状数 / flags 键数）。"""
    n_files = n_shapes = n_flags = 0
    for entry in entries:
        data = _load_json(entry.json_path)
        for idx, _old, new in entry.hits:
            data["shapes"][idx]["label"] = new
            n_shapes += 1
        for scope, old_key, new_key in entry.flag_key_hits:
            n_flags += _rename_flag_key(entry, data, scope, old_key, new_key)
        _dump_json(entry.json_path, data)
        n_files += 1
    return {"files": n_files, "shapes": n_shapes, "flag_keys": n_flags}


def _rename_flag_key(entry: ReplaceEntry, data, scope: str, old_key: str, new_key: str) -> int:
    """把 flags 字典中 old_key 改名为 new_key（保序），返回改动数。"""
    containers = []
    if scope == "image":
        containers.append(data.get("flags") or {})
    else:
        containers.extend((s.get("flags") or {}) for s in data.get("shapes", []))
    changed = 0
    for flags in containers:
        if old_key in flags:
            value = flags.pop(old_key)
            flags[new_key] = value
            changed += 1
    return changed


# ---------------------------------------------------------------- 删除


@dataclass
class DeleteEntry:
    """一条删除预览。

    mode="shapes"：删除指定 json 内的匹配形状（matches 为形状序号列表，
    labels 为命中的目标标签，执行时按标签重匹配并同步清除同名图片级
    flags 键；shapes_total 为规划期形状总数，执行期不符即跳过防误删）；
    mode="images"：整图过滤，删除图片与 json（has_image 表示图片文件是否存在）。
    """

    mode: str
    json_path: Path | None
    image_path: Path | None
    matches: list = field(default_factory=list)
    labels_seen: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    has_image: bool = True
    shapes_total: int = 0


def plan_delete(pairs: list, labels: list, mode: str = "shapes") -> list:
    """生成删除预览。labels 为精确标签集合；images 模式按"含任一标签"整图命中。

    shapes 模式按 json_path 去重聚合：同名不同扩展名的图共用一份 json 时
    只出一条预览（聚合命中序号），防执行期索引重放错位误删。
    """
    want = set(labels)
    entries: dict = {}
    for pair in pairs:
        if not pair.labeled:
            continue
        try:
            data = _load_json(pair.json)
        except Exception:  # noqa: BLE001  扫描面：坏文件跳过并计数
            log.debug("label json read failed (migrate plan skips): %s", pair.json)
            continue
        shape_labels = [s.get("label") or "" for s in data.get("shapes", [])]
        if mode == "shapes":
            matches = [i for i, lab in enumerate(shape_labels) if lab in want]
            if not matches:
                continue
            hit = want & set(shape_labels)
            old = entries.get(pair.json)
            if old is None:
                entries[pair.json] = DeleteEntry(
                    mode=mode, json_path=pair.json, image_path=pair.image,
                    matches=matches, labels_seen=sorted(set(shape_labels)),
                    labels=sorted(hit), shapes_total=len(shape_labels))
            else:
                old.matches = sorted(set(old.matches) | set(matches))
                old.labels = sorted(set(old.labels) | hit)
        else:
            key = (pair.json, pair.image)
            if key in entries:
                continue
            if any(lab in want for lab in shape_labels):
                entries[key] = DeleteEntry(
                    mode=mode, json_path=pair.json, image_path=pair.image,
                    labels_seen=sorted(set(shape_labels)),
                    has_image=pair.image.exists())
    return list(entries.values())


def apply_delete(entries: list, backup_dir: Path | None = None) -> dict:
    """执行删除。backup_dir 给定时先复制待删文件再删（建议开启）。

    shapes 模式按标签重匹配并校验形状总数——与规划期不符（文件被其他
    工具/会话改写）即跳过该文件，防索引重放误删；删空后（无形状且图片级
    flags 全 False）按平台语义删除空 json。
    备份目录防同名覆盖：同名文件追加 _N 序号。
    """
    n_shapes = n_json = n_images = n_skipped = 0
    # 备份镜像相对结构——以全部条目的公共父目录为根（此前扁平化让
    # 子目录同名互相 _N 序号错位，归属难辨）
    _parents = {str(Path(e.json_path).parent) for e in entries if e.json_path} | \
        {str(Path(e.image_path).parent) for e in entries
         if getattr(e, "image_path", None)}
    backup_root: Path | None = Path()
    if _parents:
        try:
            backup_root = Path(osp.commonpath(_parents))
        except ValueError:
            backup_root = None   # 跨盘符无公共父目录：退化为扁平备份（_N 序号防重名）

    def _backup(path: Path) -> None:
        if backup_dir is None:
            return
        try:
            sub = path.parent.relative_to(backup_root) if backup_root is not None else Path()
        except ValueError:
            sub = Path()
        bdir = Path(backup_dir) / sub
        bdir.mkdir(parents=True, exist_ok=True)
        target = bdir / path.name
        if target.exists():
            n = 1
            while (bdir / f"{path.stem}_{n}{path.suffix}").exists():
                n += 1
            target = bdir / f"{path.stem}_{n}{path.suffix}"
        shutil.copy2(path, target)

    for entry in entries:
        if entry.mode == "shapes":
            data = _load_json(entry.json_path)
            shapes = data.get("shapes", [])
            if entry.shapes_total and len(shapes) != entry.shapes_total:
                n_skipped += 1
                continue
            want = set(entry.labels)
            keep = [s for s in shapes if (s.get("label") or "") not in want]
            n_shapes += len(shapes) - len(keep)
            data["shapes"] = keep
            flags = data.get("flags") or {}
            for lab in entry.labels:      # 同名图片级 flags 键一并清除
                flags.pop(lab, None)
            _backup(entry.json_path)
            if not keep and not any(flags.values()):
                entry.json_path.unlink()
            else:
                _dump_json(entry.json_path, data)
            n_json += 1
        else:
            if entry.has_image and entry.image_path and entry.image_path.exists():
                _backup(entry.image_path)
                entry.image_path.unlink()
                n_images += 1
            if entry.json_path and entry.json_path.exists():
                _backup(entry.json_path)
                entry.json_path.unlink()
                n_json += 1
    return {"shapes": n_shapes, "jsons": n_json, "images": n_images,
            "skipped": n_skipped}


# ---------------------------------------------------------------- 迁移


@dataclass
class MoveEntry:
    """一条迁移预览：成对搬运的文件与命中标签（未标注对 labels 为空）。"""

    image_path: Path | None
    json_path: Path | None
    labels: list = field(default_factory=list)
    unlabeled: bool = False


def plan_move(pairs: list, labels: list | None = None, keyword: str = "",
              include_unlabeled: bool = True) -> list:
    """生成迁移预览。

    命中规则：任一形状标签在 labels 集合内，或标签含 keyword（不区分大小写）；
    未标注图（无 json）按 include_unlabeled 纳入；有 json 无图片的对同样可命中。
    """
    want = set(labels or [])
    kw = keyword.strip().lower()
    entries = []
    for pair in pairs:
        pair_labels = iter_labels(pair)
        if not pair.labeled:
            if include_unlabeled:
                entries.append(MoveEntry(image_path=pair.image, json_path=None,
                                         unlabeled=True))
            continue
        hit = bool(want & pair_labels)
        if not hit and kw:
            hit = any(kw in lab.lower() for lab in pair_labels)
        if hit:
            entries.append(MoveEntry(image_path=pair.image, json_path=pair.json,
                                     labels=sorted(pair_labels)))
    return entries


def apply_move(entries: list, dst: Path) -> dict:
    """执行迁移。同名冲突跳过并计数；返回统计供移动报告。"""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    n_pairs = n_files = skipped = 0
    for entry in entries:
        sources = [p for p in (entry.image_path, entry.json_path)
                   if p is not None and p.exists()]
        if not sources:
            continue
        occupied = any((dst / p.name).exists() for p in sources)
        if occupied:
            skipped += 1
            continue
        for p in sources:
            shutil.move(str(p), str(dst / p.name))
            n_files += 1
        n_pairs += 1
    return {"pairs": n_pairs, "files": n_files, "skipped": skipped}
