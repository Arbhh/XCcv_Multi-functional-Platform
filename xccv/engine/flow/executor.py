"""拓扑执行引擎：Kahn 排序 + 环检测（报环路径）+ 端口类型检查 + 会话缓存。

- 输入图 JSON 与画布 serialize 同源（LiteGraph 兼容 nodes/links；
链接兼容 5 元与 6 元格式）；
- 端口按槽序对齐注册类的 INPUTS/OUTPUTS；一个输入端口只允许一条入线；
- 缓存 = 会话内记忆化：键 (node_id, params_hash, revision, 输入内容签名)；
  源节点（无输入连线）按路径参数的文件 mtime_ns+size 纳键，ImageData 等
  输入按内容摘要纳键——同源数据命中，源文件覆写/目录新增必然重算；
  生命周期与 RunContext 相同——"单节点重跑"是调试语义，不做跨运行缓存；
- 错误隔离：单节点异常记入 NodeResult，其下游标记 skipped，独立分支继续；
- **并行输入**：
  任一输入收到多张集合（ImageList/ResultList）且节点非 HANDLES_LIST 时，
  节点按集合逐张自动映射（_map_over）——标量输入广播，输出按端口类型
  重新集合成 ImageList / ResultList；节点实现只面向单张编程。
"""

import hashlib
import json
import logging

log = logging.getLogger(__name__)
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .ir import PORT_TYPES, Geometry, ImageData, ImageList, ResultItem, ResultList, result_kind
from .node_base import RunContext
from .registry import get_node_class

_LOG = logging.getLogger("xccv.engine.flow")   # 平台日志系统统一捕获

# 输入值内容签名的缓存属性名（同对象跨运行复用摘要，大图不重复计算）
_SIG_ATTR = "_flow_key_sig"

# 自定义算子执行截止（秒）：脚本死循环不再拖死整个会话/服务。线程无法
# 强杀，超时后放弃等待并把游离线程留给进程回收；同会话后续自定义算子
# 拒绝执行（防止多个游离线程叠加抢 CPU）。
_CUSTOM_OP_TIMEOUT_SEC = 120.0


def _mat_digest(mat) -> str:
    # BLAKE2b（标准库）替代 SHA1：同量级抗碰撞强度下更快；digest_size=8
    # 输出 16 位十六进制，与旧 SHA1 截断键长度一致，仅作会话键片段。
    h = hashlib.blake2b(digest_size=8)
    h.update(mat.tobytes())
    return h.hexdigest()


def _value_sig(v):
    """输入值内容签名（缓存键成分）：同内容同签名——杜绝对象 id 复用/回收
    导致的误命中，源数据变化必然换键重算。签名在对象上记忆化。"""
    sig = getattr(v, _SIG_ATTR, None)
    if sig is not None:
        return sig
    if isinstance(v, ImageData):
        m = v.mat
        digest = _mat_digest(m) if m is not None and m.size else "empty"
        meta = repr(sorted((str(k), repr(val)[:64])
                           for k, val in (v.meta or {}).items()))
        sig = ("img", digest, meta)
    elif isinstance(v, ImageList):
        sig = ("imgs", tuple(_value_sig(it) for it in v.items))
    elif isinstance(v, ResultList):
        sig = ("rls", tuple(_value_sig(it) for it in v.items),
               repr(v.meta or {}))
    elif isinstance(v, ResultItem):
        sig = ("ri", str(v.kind), _value_sig(v.value), repr(v.roi_rect))
    else:
        try:
            sig = ("obj", hashlib.sha1(
                repr(v).encode("utf-8", "surrogateescape")).hexdigest()[:16])
        except (TypeError, ValueError, RecursionError):
            sig = ("obj", type(v).__name__)
    try:
        setattr(v, _SIG_ATTR, sig)   # dataclass 实例可挂属性；冻结/槽类跳过
    except (AttributeError, TypeError) as exc:
        log.debug("签名记忆化跳过（不可变实例）: %s: %s", type(v).__name__, exc)
    return sig


def _source_sig(params: dict) -> tuple:
    """源节点（无输入连线）签名：路径类参数按文件 mtime_ns+size 纳键；目录源
    按一层成员（名称+mtime_ns+size）摘要纳键——Windows 目录时间戳惰性更新，
    仅取目录自身 mtime 不能感知进程内新增成员，必须枚举成员才保证覆写或
    新增后必然换键重算。"""
    parts: list = []
    for k, val in sorted(params.items()):
        if isinstance(val, str) and 0 < len(val) <= 1024:
            try:
                p = Path(val)
                st = p.stat()
                if p.is_dir():
                    members: list = []
                    for m in sorted(p.iterdir()):
                        try:
                            mst = m.stat()
                            members.append((m.name, mst.st_mtime_ns, mst.st_size))
                        except OSError:
                            members.append((m.name, None, None))
                    digest = hashlib.sha1(
                        repr(members).encode("utf-8", "surrogateescape")).hexdigest()[:16]
                    parts.append((k, "dir", digest))
                else:
                    parts.append((k, st.st_mtime_ns, st.st_size))
                continue
            except OSError:
                pass
        parts.append((k, val))
    return tuple(parts)


class FlowError(Exception):
    """图结构错误（未知节点类型 / 端口类型不匹配 / 有环 / 多重输入）。"""


@dataclass
class NodeResult:
    """单节点执行结果（UI 错误标红与快照查看的数据源）。"""

    node_id: int
    name: str
    ok: bool
    error: str = ""
    outputs: dict = field(default_factory=dict)
    cached: bool = False
    skipped: bool = False


def _params_hash(params: dict) -> str:
    # repr(sort) → json.dumps(sort_keys)——repr 对嵌套 dict 不排序
    #（{"a": {"x":1,"y":2}} 与 {"a": {"y":2,"x":1}} 生成不同哈希，画布
    # 重排属性顺序就会击穿缓存），json 序列化全局键序稳定
    text = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(text.encode("utf-8", "surrogateescape")).hexdigest()[:12]


def _node_params(spec: dict) -> dict:
    """画布节点 properties（兼容 params）里的用户参数。"""
    return dict(spec.get("properties") or spec.get("params") or {})


class Executor:
    """一次图执行的会话：validate → run(to_node=) / rerun_node()。"""

    def __init__(self, graph: dict, ctx: RunContext | None = None,
                 external: dict | None = None):
        """external：{(节点id, 输入槽): 数据}——无连线的输入槽从这里取值
        （自定义复合算子把外部输入注入子流程；默认 None 行为不变）。"""
        self.ctx = ctx or RunContext()
        self._external = dict(external or {})
        self._specs: dict = {}
        for n in graph.get("nodes", []):
            nid = int(n["id"])
            if nid in self._specs:
                raise FlowError(f"节点 id 重复：{nid}")
            self._specs[nid] = n
        self._in_links: dict = {}    # (dst_id, dst_slot) -> (src_id, src_slot)
        self._out_links: dict = {}   # (src_id, src_slot) -> [(dst_id, dst_slot)]
        for lk in graph.get("links", []) or []:
            if not isinstance(lk, (list, tuple)) or len(lk) < 5:
                raise FlowError(
                    f"连线格式非法（应为 [link_id, src_id, src_slot, dst_id, dst_slot, type]）：{lk!r}")
            try:
                src, dst = int(lk[1]), int(lk[3])
                sslot, dslot = int(lk[2]), int(lk[4])
            except (TypeError, ValueError) as e:
                raise FlowError(f"连线字段非法：{lk!r}") from e
            if (dst, dslot) in self._in_links:
                dst_name = self._port_name(dst, dslot, output=False)
                raise FlowError(f"节点 {dst} 的输入端口 {dst_name} 存在多条输入连线")
            self._in_links[(dst, dslot)] = (src, sslot)
            self._out_links.setdefault((src, sslot), []).append((dst, dslot))
        self._outputs: dict = {}     # node_id -> {输出端口名: 数据}（rerun 用）
        self._params: dict = {}      # node_id -> 合并默认后的参数
        self._results: dict = {}     # node_id -> NodeResult

    # ---------- 结构校验 ----------
    def _class_of(self, node_id: int):
        t = str(self._specs[node_id].get("type", ""))
        cls = get_node_class(t)
        if cls is None:
            raise FlowError(f"节点 {node_id} 的类型 {t!r} 未注册")
        return t, cls

    def _port_name(self, node_id: int, slot: int, output: bool) -> str:
        _t, cls = self._class_of(node_id)
        ports = cls.OUTPUTS if output else cls.INPUTS
        if 0 <= slot < len(ports):
            return ports[slot].name
        return f"#{slot}"

    def validate(self) -> None:
        """类型/结构静态校验：未知类型、槽越界、类型不匹配、有环。"""
        for nid in self._specs:          # 无连线的节点也要做类型注册校验
            self._class_of(nid)
        deps: dict = {nid: set() for nid in self._specs}   # dst -> src 集合
        for (dst, dslot), (src, sslot) in self._in_links.items():
            if src not in self._specs or dst not in self._specs:
                raise FlowError(f"连线引用了不存在的节点：{src}→{dst}")
            t_src, cls_src = self._class_of(src)
            t_dst, cls_dst = self._class_of(dst)
            if not (0 <= sslot < len(cls_src.OUTPUTS)):
                raise FlowError(f"节点 {src}（{t_src}）输出槽 {sslot} 越界")
            if not (0 <= dslot < len(cls_dst.INPUTS)):
                raise FlowError(f"节点 {dst}（{t_dst}）输入槽 {dslot} 越界")
            pt_src = cls_src.OUTPUTS[sslot].type
            port_dst = cls_dst.INPUTS[dslot]
            pt_dst = port_dst.type
            if pt_src != pt_dst and pt_src not in port_dst.accepts:
                name = PORT_TYPES.get(pt_src, {}).get("desc", pt_src)
                name2 = PORT_TYPES.get(pt_dst, {}).get("desc", pt_dst)
                raise FlowError(
                    f"端口类型不匹配：{src}:{cls_src.OUTPUTS[sslot].name}"
                    f"（{name}）→ {dst}:{port_dst.name}（{name2}）")
            deps[dst].add(src)
        self._check_cycle(deps)

    def _check_cycle(self, deps: dict) -> None:
        """Kahn 拓扑；有剩余节点即存在环，DFS 还原一条环路径用于报错。"""
        indeg = {n: len(s) for n, s in deps.items()}
        succ: dict = {}
        for dst, srcs in deps.items():
            for s in srcs:
                succ.setdefault(s, []).append(dst)
        queue = [n for n, d in indeg.items() if d == 0]
        seen = 0
        while queue:
            n = queue.pop()
            seen += 1
            for m in succ.get(n, []):
                indeg[m] -= 1
                if indeg[m] == 0:
                    queue.append(m)
        if seen == len(deps):
            return
        left = {n for n, d in indeg.items() if d > 0}

        # 迭代 DFS 还原环路径（递归版在长链上 RecursionError）；
        # 起点取剩余节点中仍依赖其余剩余节点的（必在环上）——原
        # sorted(left)[0] 可能命中环下游汇点，报出"存在环：None"
        def _cycle_path(start: int):
            stack = [(start, iter(sorted(succ.get(start, []))))]
            path = [start]
            onpath = {start}
            while stack:
                _, it = stack[-1]
                advanced = False
                for m in it:
                    if m in onpath:
                        i = path.index(m)
                        chain = [self._specs[x].get("type", x) for x in path[i:]]
                        return " → ".join(chain + [chain[0]])
                    if m in left:
                        stack.append((m, iter(sorted(succ.get(m, [])))))
                        path.append(m)
                        onpath.add(m)
                        advanced = True
                        break
                if not advanced:
                    stack.pop()
                    onpath.discard(path.pop())
            return None

        start = next((n for n in sorted(left) if deps[n] & set(left)),
                     min(left))
        raise FlowError(f"流程图存在环：{_cycle_path(start) or '（含环）'}")

    # ---------- 拓扑与执行 ----------
    def topo_order(self, to_node: int | None = None) -> list:
        """Kahn 序；to_node 给定时只返回该节点的上游闭包（含自身）。"""
        self.validate()
        deps: dict = {nid: set() for nid in self._specs}
        succ: dict = {}
        for (dst, _ds), (src, _ss) in self._in_links.items():
            deps[dst].add(src)
            succ.setdefault(src, []).append(dst)
        if to_node is not None:
            keep = set()
            stack = [to_node]
            while stack:
                n = stack.pop()
                if n in keep:
                    continue
                keep.add(n)
                stack.extend(deps[n])
            deps = {n: {s for s in srcs if s in keep}
                    for n, srcs in deps.items() if n in keep}
            succ = {n: [m for m in ms if m in keep] for n, ms in succ.items()
                    if n in keep}
        indeg = {n: len(s) for n, s in deps.items()}
        order, queue = [], sorted(n for n, d in indeg.items() if d == 0)
        while queue:
            n = queue.pop(0)
            order.append(n)
            for m in sorted(succ.get(n, [])):
                indeg[m] -= 1
                if indeg[m] == 0:
                    queue.append(m)
        return order

    def _gather_inputs(self, node_id: int):
        _t, cls = self._class_of(node_id)
        inputs = {}
        for slot, port in enumerate(cls.INPUTS):
            link = self._in_links.get((node_id, slot))
            if link is None:
                if (node_id, slot) in self._external:
                    inputs[port.name] = self._external[(node_id, slot)]
                    continue
                if port.required:
                    raise RuntimeError(f"缺少必需输入「{port.name}」")
                continue
            src, sslot = link
            src_out = self._outputs.get(src)
            if src_out is None:
                raise RuntimeError(f"上游节点 {src} 尚未产出结果")
            src_cls = self._class_of(src)[1]
            oname = src_cls.OUTPUTS[sslot].name
            if oname not in src_out:
                raise RuntimeError(f"上游节点 {src}（{src_cls.NAME}）本次运行未产出"
                                   f"「{oname}」输出（该节点本次无此输出）")
            inputs[port.name] = src_out[oname]
        return inputs

    def _fill_params(self, node_id: int) -> dict:
        _t, cls = self._class_of(node_id)
        merged = {k: s.default for k, s in cls.PARAMS.items()}
        merged.update(_node_params(self._specs[node_id]))
        return merged

    # ---------- 并行输入：多张集合的逐张自动映射 ----------
    @staticmethod
    def _bundles(inputs: dict) -> dict:
        """输入中的多张集合（长度 ≠1 的 ImageList/ResultList；0 张也算集合）。"""
        return {k: v for k, v in inputs.items()
                if isinstance(v, (ImageList, ResultList)) and len(v) != 1}

    @staticmethod
    def _scalarize_singletons(inputs: dict) -> dict:
        """单元素集合解包：对齐"单张=ImageData"端口契约。

        ImageList len==1 → 其首项（ImageData）；ResultList len==1 → 该项
        value（剥掉 ResultItem 壳）。0 张/多张保持集合，交并行映射处理。
        """
        out = {}
        for k, v in inputs.items():
            if isinstance(v, ImageList) and len(v) == 1:
                out[k] = v.items[0]
            elif isinstance(v, ResultList) and len(v) == 1:
                out[k] = v.items[0].value
            else:
                out[k] = v
        return out

    @staticmethod
    def _in_roi(inputs: dict, k: int) -> list | None:
        """第 k 张对应的原图矩形（优先取图像集合项的 roi_rect）。"""
        for v in inputs.values():
            if isinstance(v, ImageList) and len(v) > k:
                r = v.items[k].meta.get("roi_rect")
                return [int(t) for t in r] if r else None
        for v in inputs.values():
            if isinstance(v, ResultList) and len(v) > k:
                return v.items[k].roi_rect
        return None

    @staticmethod
    def _unwrap_at(v, k: int):
        """集合输入的第 k 张原值：图像集合→ImageData；结果集合→ResultItem.value
        （节点面向单张原值编程，不感知 ResultItem 壳）。"""
        if isinstance(v, ImageList):
            return v.items[k]
        if isinstance(v, ResultList):
            return v.items[k].value
        return v

    def _invoke_node(self, cls, inputs: dict, params: dict,
                     op_type: str = "") -> dict:
        """节点调用入口：先解包单元素集合，多张集合再逐张映射（并行输入语义）。

        自定义算子（custom/ 前缀）同样遵守并行输入映射（逐张调用并各自
        走截止兜底）；单张调用直接走截止兜底。
        """
        if op_type.startswith("custom/"):
            inputs = self._scalarize_singletons(inputs)
            bundles = self._bundles(inputs)
            if bundles:
                return self._map_over(cls, inputs, params, bundles, guarded=True)
            return self._invoke_custom_op_guarded(cls, inputs, params)
        if not getattr(cls, "HANDLES_LIST", False):
            inputs = self._scalarize_singletons(inputs)
            bundles = self._bundles(inputs)
            if bundles:
                return self._map_over(cls, inputs, params, bundles)
        return cls().run(inputs, params, self.ctx)

    def _invoke_custom_op_guarded(self, cls, inputs: dict, params: dict) -> dict:
        """自定义算子截止兜底：独立线程执行 + 超时放弃等待。

        脚本在宿主进程内运行（非子进程沙箱），线程不可强杀——超时后本
        节点按失败收尾、同会话后续自定义算子拒绝执行（防游离线程叠加），
        流程与服务主链路不再被死循环脚本拖死。游离标记写共享键表，复合
        算子子上下文同样生效；超时后清空输入引用，避免游离线程继续持有大图。
        """
        ctx = self.ctx
        if getattr(ctx, "custom_op_runaway", False):
            raise RuntimeError(
                "本会话已有超时游离的自定义算子，后续自定义算子不再执行"
                "（请修正脚本后新建会话重跑）")
        box: dict = {}
        holder = {"inputs": inputs}

        def _work() -> None:
            try:
                box["out"] = cls().run(holder["inputs"], params, ctx)
            except BaseException as e:  # noqa: BLE001 — 异常对象原样转交主线程判定
                box["err"] = e

        th = threading.Thread(target=_work, daemon=True, name="custom-op-run")
        th.start()
        th.join(_CUSTOM_OP_TIMEOUT_SEC)
        if th.is_alive():
            holder["inputs"] = None
            try:
                ctx.custom_op_runaway = True
            except Exception:
                log.debug("会话游离标记失败（不影响超时收尾）", exc_info=True)
            raise RuntimeError(
                f"自定义算子执行超时（>{_CUSTOM_OP_TIMEOUT_SEC:.0f}s）——已放弃等待；"
                "请检查脚本是否存在死循环或长时间阻塞")
        if "err" in box:
            raise box["err"]
        return box.get("out")  # type: ignore[return-value]

    def _map_over(self, cls, inputs: dict, params: dict, bundles: dict,
                  *, guarded: bool = False) -> dict:
        """逐张映射：标量输入广播、集合输入按 k 取第 k 张，输出重新集合。

        - 图像输出 → ImageList（每张的 meta 继承输入项 meta——roi_rect/
          source_size 得以沿链传递，结果合并换算原图坐标依赖它）；
        - 其余输出（result/number）→ ResultList（ResultItem 带 roi_rect
          与 index）；映射内层已产出集合（ImageList/ResultList）时直接
          摊平（如整条链都是逐张节点）。
        - 任一张失败即整节点失败（错误信息带张序号，与单节点错误隔离口径
          一致：下游 skipped，独立分支继续）。
        """
        lengths = {k: len(v) for k, v in bundles.items()}
        n = next(iter(lengths.values()))
        if any(v != n for v in lengths.values()):
            raise ValueError(
                "并行输入的张数不一致（" + "、".join(
                    f"{k}={v}" for k, v in lengths.items())
                + "）；请检查上游集合是否来自同一来源")
        collected: dict = {}
        for k in range(n):
            sub = {name: self._unwrap_at(v, k) if isinstance(v, (ImageList, ResultList))
                   else v for name, v in inputs.items()}
            try:
                if guarded:
                    out = self._invoke_custom_op_guarded(cls, sub, params)
                else:
                    out = cls().run(sub, params, self.ctx)
            except Exception as e:  # noqa: BLE001  上下文并入消息，由上层统一转译
                raise ValueError(f"第 {k} 张执行失败：{e}") from None
            for name, v in out.items():
                is_image = any(p.name == name and p.type == "image"
                               for p in cls.OUTPUTS)
                bucket = collected.setdefault(name, [])
                if is_image and isinstance(v, ImageData):
                    base = {}
                    for iv in sub.values():
                        if isinstance(iv, ImageData):
                            base = dict(iv.meta)
                            break
                    bucket.append(ImageData(mat=v.mat, meta={**base, **dict(v.meta)}))
                elif isinstance(v, (ImageList, ResultList)):
                    bucket.extend(v.items)
                else:
                    bucket.append(ResultItem(kind=result_kind(v), value=v,
                                             roi_rect=self._in_roi(inputs, k),
                                             meta={"index": len(bucket)}))
        merged: dict = {}
        for name, items in collected.items():
            if not items:
                continue
            if isinstance(items[0], ImageData):
                merged[name] = ImageList(items=items)
            else:
                merged[name] = ResultList(items=items)
        return merged

    def _run_one(self, node_id: int, use_cache: bool = True) -> NodeResult:
        t, cls = self._class_of(node_id)
        params = self._fill_params(node_id)
        t0 = time.perf_counter()
        try:
            inputs = self._gather_inputs(node_id)
        except Exception as e:  # noqa: BLE001  错误隔离：结果置 skipped 并双通道告警
            res = NodeResult(node_id, t, ok=False, error=str(e), skipped=True)
            self._results[node_id] = res
            self.ctx.node_log(node_id, t, f"跳过：{e}", level="WARN")
            _LOG.warning("节点 %s(#%s) 跳过：%s", t, node_id, e)
            return res
        key = None
        if use_cache:
            if inputs:
                input_sig = tuple(sorted((k, _value_sig(v))
                                         for k, v in inputs.items()))
            else:
                input_sig = _source_sig(params)   # 源节点：路径参数按文件状态纳键
            key = (node_id, _params_hash(params), self.ctx.revision, input_sig)
            cached = self.ctx.cache_get(key)
            if cached is not None:
                key_digest = hashlib.sha1(
                    repr(key).encode("utf-8", "surrogateescape")).hexdigest()[:8]
                res = NodeResult(node_id, t, ok=True, outputs=cached, cached=True)
                self._outputs[node_id] = cached
                self._results[node_id] = res
                self._params[node_id] = params
                if self.ctx.snapshot_store is not None:
                    # 会话缓存命中仍补快照：全图运行会先清快照库，同源重跑
                    # 不落快照会让 UI 快照面板整批丢失（与重新执行同观感）
                    self._save_snapshot(node_id, inputs, cached)
                self.ctx.node_log(node_id, t,
                                  f"命中会话缓存（键 {key_digest}，未重新计算）")
                _LOG.debug("节点 %s(#%s) 命中缓存", t, node_id)
                return res
        try:
            errs = cls().validate(params)
            if errs:
                raise ValueError("；".join(errs))
            prev_node = self.ctx.node_id
            self.ctx.node_id = node_id
            try:
                out = self._invoke_node(cls, inputs, params, op_type=t)
            finally:
                self.ctx.node_id = prev_node
            if not isinstance(out, dict):
                raise TypeError(f"run() 应返回 dict，得到 {type(out).__name__}")
            allowed = {p.name for p in cls.OUTPUTS}
            bad = set(out) - allowed
            if bad:
                raise ValueError(f"run() 返回了未声明的输出端口：{sorted(bad)}")
            if use_cache:
                self.ctx.cache_set(key, out)
            res = NodeResult(node_id, t, ok=True, outputs=out)
            if self.ctx.snapshot_store is not None:
                self._save_snapshot(node_id, inputs, out)
            dur = (time.perf_counter() - t0) * 1000.0
            self.ctx.node_log(node_id, t, f"执行成功（{dur:.1f} ms）")
            _LOG.info("节点 %s(#%s) 执行成功（%.1f ms）", t, node_id, dur)
        except Exception as e:  # noqa: BLE001  错误隔离：记录后由下游标记 skipped
            tb = traceback.format_exc(limit=3)
            res = NodeResult(node_id, t, ok=False, error=f"{e}")
            self.ctx.node_log(node_id, t,
                              f"执行失败：{e}（{tb.splitlines()[-1] if tb else ''}）",
                              level="ERROR")
            _LOG.error("节点 %s(#%s) 执行失败：%s", t, node_id, e)
        self._outputs[node_id] = res.outputs if res.ok else None
        self._results[node_id] = res
        self._params[node_id] = params
        return res

    def _save_snapshot(self, node_id: int, inputs: dict, out: dict) -> None:
        """节点成功后自动捕获调试快照。

        - 有 image 输出：存输出图（降采样副本），geometry 存叠加要素；
        - 无 image 输出（定位/逻辑/过滤类节点）：把结果叠加到首个 image
          输入上生成"输入+结果叠加"快照（blob/find_* 等节点可见结果）。
        """
        from .ir import ImageList, ResultList
        from .snapshot import mosaic, overlay_result

        images: dict = {}
        overlays: dict = {}
        for name, v in out.items():
            if isinstance(v, ImageData):
                images[str(name)] = v.mat
            elif isinstance(v, ImageList):   # 列表端口：拼图快照
                images[f"{name}（{len(v)} 张拼图）"] = mosaic([it.mat for it in v.items])
            elif isinstance(v, ResultList):   # 逐图结果：叠加到对应输入图后拼图
                src = next((iv for iv in inputs.values() if isinstance(iv, ImageList)), None)
                if src is not None and len(src):
                    try:
                        by_index = {it.meta.get("index", i): it for i, it in enumerate(v.items)}
                        images[f"{name}（逐图叠加拼图）"] = mosaic(
                            [overlay_result(img.mat, {"r": by_index[k].value})
                             if k in by_index else img.mat
                             for k, img in enumerate(src.items)])
                    except Exception:  # noqa: BLE001  快照调试面：省略叠加即可
                        log.debug("快照叠加构建失败（本轮省略叠加）")
            elif isinstance(v, Geometry):
                overlays[str(name)] = v.to_json()
        if not images:
            for v in inputs.values():
                if isinstance(v, ImageData) and v.mat.size:
                    try:
                        images["输入+结果叠加"] = overlay_result(v.mat, out)
                    except Exception:  # noqa: BLE001  快照调试面：省略叠加即可
                        log.debug("结果叠加渲染失败（快照省略叠加）")
                    break
        if images or overlays:
            self.ctx.snapshot_store.save(node_id, images, overlays)

    def run(self, to_node: int | None = None,
            cancel_check=None, deadline: float | None = None,
            use_cache: bool = True) -> dict:
        """按拓扑序执行全图（或 to_node 的上游前缀）。返回 {node_id: NodeResult}。

        超时/取消令牌：cancel_check 为节点间轮询的取消探针（返回 True
        即以 FlowError「执行已取消」中止）；deadline 为 time.monotonic()
        绝对时限（超时以 FlowError 中止）。检查点在节点之间——单节点内部
        的长任务由调用方进程级管控（与 jobs 取消同口径）。

        use_cache=False：跳过会话缓存与键计算（生产全图运行/批量每帧都会
        换图，缓存不可能命中，内容摘要纯属开销）；调试重跑保持 True。
        """
        import time as _time

        self._outputs.clear()
        self._results.clear()
        for nid in self.topo_order(to_node):
            if cancel_check is not None and cancel_check():
                raise FlowError("执行已取消")
            if deadline is not None and _time.monotonic() > deadline:
                raise FlowError(f"执行超时（节点 {nid} 前中止）")
            self._run_one(nid, use_cache=use_cache)
        return {k: v for k, v in self._results.items()}

    def rerun_node(self, node_id: int) -> NodeResult:
        """仅重跑单节点：上游取上一次运行的输出（命中缓存时 O(1)）。"""
        if node_id not in self._specs:
            raise FlowError(f"节点 {node_id} 不存在")
        return self._run_one(node_id, use_cache=True)

    @property
    def results(self) -> dict:
        return self._results

    @property
    def session_logs(self) -> list:
        """本次会话的节点级结构化日志（ctx.logs 的引用）。"""
        return self.ctx.logs


def format_session_logs(logs: list) -> str:
    """结构化节点日志 → 人读文本（UI 日志面板 / 日志文件落盘用）。"""
    lines = []
    for e in logs:
        lines.append(f"[{e['level']}] {e['node']}(#{e['node_id']})：{e['message']}")
    return "\n".join(lines)


