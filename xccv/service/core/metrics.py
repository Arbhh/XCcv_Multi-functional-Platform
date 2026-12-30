"""服务运行指标：进程内自采集，Prometheus 文本格式输出（/metrics 端点）。

无第三方依赖：计数器/直方图/仪表为标准实现，一把锁串行化全部读写
（每请求一两次 inc/observe，锁竞争可忽略）。仪表为惰性回调，渲染期
先在锁内取数据快照，仪表执行与文本拼串都在锁外完成——仪表内部可能
再取模型池等锁，持锁执行会造成 /metrics 抓取与业务互卡。返回 None
的样本跳过不上报。

标签元组即指标实例键（endpoint/method/code 组合有界，无基数风险）；
入参经 _norm_labels 归一（裸字符串按 endpoint 处理）。
"""

import threading

DEFAULT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _escape_label(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _norm_labels(labels) -> tuple:
    """标签入参归一：裸字符串 → (("endpoint", 值),)；元素必须 (str, str) 二元组。"""
    if labels is None:
        return ()
    if isinstance(labels, str):
        return (("endpoint", labels),)
    try:
        pairs = tuple(labels)
    except TypeError as e:
        raise ValueError(f"指标标签须为 (键, 值) 二元组序列: {labels!r}") from e
    for pair in pairs:
        if not (isinstance(pair, tuple) and len(pair) == 2
                and all(isinstance(x, str) for x in pair)):
            raise ValueError(f"指标标签须为 (str, str) 二元组: {pair!r}")
    return pairs


class Registry:
    """一个服务实例的指标集合（挂 app.state.metrics）。

    序列数护栏：单指标标签组合数超过 _MAX_SERIES 后新序列并入 overflow
    桶——标签值取自请求方（路径/代码）时兜底防内存无界增长。
    """

    _MAX_SERIES = 512

    def __init__(self, prefix: str = "xccv"):
        self._prefix = prefix
        self._lock = threading.Lock()
        self._counters: dict = {}   # fullname -> {labels_tuple: value}
        self._histos: dict = {}     # fullname -> (buckets, {labels: {b,s,c}})
        self._gauges: dict = {}     # fullname -> callable
        self._help: dict = {}       # fullname -> (typ, help)

    # ---- 采集 ----
    def describe(self, name: str, typ: str, help_text: str) -> None:
        with self._lock:
            self._help[self._prefix + "_" + name] = (typ, help_text)

    def inc(self, name: str, labels: tuple = (), amount: float = 1.0) -> None:
        labels = _norm_labels(labels)
        with self._lock:
            row = self._counters.setdefault(self._prefix + "_" + name, {})
            if len(row) >= self._MAX_SERIES and labels not in row:
                labels = (("series", "overflow"),)
            row[labels] = row.get(labels, 0.0) + amount

    def observe(self, name: str, labels: tuple = (), value: float = 0.0,
                buckets: tuple = DEFAULT_BUCKETS) -> None:
        labels = _norm_labels(labels)
        with self._lock:
            full = self._prefix + "_" + name
            row = self._histos.setdefault(full, (tuple(buckets), {}))
            if len(row[1]) >= self._MAX_SERIES and labels not in row[1]:
                labels = (("series", "overflow"),)
            cell = row[1].setdefault(
                labels, {"b": [0] * len(row[0]), "s": 0.0, "c": 0})
            for i, ub in enumerate(row[0]):
                if value <= ub:
                    cell["b"][i] += 1
            cell["s"] += value
            cell["c"] += 1

    def gauge(self, name: str, fn, help_text: str = "") -> None:
        """注册仪表：fn() 渲染期调用，None 跳过样本（探测失败等场景）。"""
        with self._lock:
            self._gauges[self._prefix + "_" + name] = fn
            if help_text:
                self._help[self._prefix + "_" + name] = ("gauge", help_text)

    # ---- 渲染 ----
    def _snapshot(self) -> dict:
        """锁内取不可变快照（计数/直方图/仪表回调表）；渲染与 gauge 执行
        全部在锁外——仪表可能再取模型池/推理锁，持锁执行会级联卡顿。"""
        with self._lock:
            return {
                "help": dict(self._help),
                "counters": {n: dict(row) for n, row in self._counters.items()},
                "histos": {n: (b, {k: {"b": list(c["b"]), "s": c["s"], "c": c["c"]}
                                       for k, c in cells.items()})
                           for n, (b, cells) in self._histos.items()},
                "gauges": dict(self._gauges),
            }

    def render(self) -> str:
        snap = self._snapshot()
        out: list[str] = []
        for name, (typ, text) in sorted(snap["help"].items()):
            out.append(f"# HELP {name} {text}")
            out.append(f"# TYPE {name} {typ}")
        for name, row in sorted(snap["counters"].items()):
            if name not in snap["help"]:
                out.append(f"# TYPE {name} counter")
            for labels, v in sorted(row.items()):
                out.append(f"{name}{_labels(labels)} {v:g}")
        for name, (buckets, cells) in sorted(snap["histos"].items()):
            if name not in snap["help"]:
                out.append(f"# TYPE {name} histogram")
            for labels, cell in sorted(cells.items()):
                for ub, n in zip(buckets, cell["b"]):
                    out.append(f"{name}_bucket{_labels(labels, ub)} {n}")
                out.append(f"{name}_bucket{_labels(labels)} {cell['c']}")
                out.append(f"{name}_sum{_labels(labels)} {cell['s']:g}")
                out.append(f"{name}_count{_labels(labels)} {cell['c']}")
        for name, fn in sorted(snap["gauges"].items()):
            if name not in snap["help"]:
                out.append(f"# TYPE {name} gauge")
            try:
                v = fn()
            except Exception:  # noqa: BLE001 - 单个 gauge 采集失败按无数据跳过
                v = None
            if v is not None:
                out.append(f"{name} {v:g}")
        return "\n".join(out) + "\n"


def _labels(labels: tuple, le: float | None = None) -> str:
    parts = [f'{n}="{_escape_label(v)}"' for n, v in labels]
    if le is not None:
        parts.append(f'le="{le:g}"')
    return ("{" + ",".join(parts) + "}") if parts else ""
