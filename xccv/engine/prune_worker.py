"""剪枝子进程入口（强制防死机项）。

用法（父窗口 QProcess 启动）::

    python -m xccv.engine.prune_worker --mode post --src ... --dst ... --ratio 0.3
    python -m xccv.engine.prune_worker --mode pre  --dataset-dir ... --task detection \
        --model-name yolo11n --width 0 --height 0 --ratio 0.3 --dst ...
    python -m xccv.engine.prune_worker --selftest

协议（stdout，每行一个 JSON 对象，写后立即 flush）::

    {"event": "phase", "name": "scan|load|trace|apply|cleanup|save", "detail": "..."}
    {"event": "done",  "result": {prune_checkpoint / pretrain_prune 的返回 dict}}
    {"event": "error", "message": "..."}

退出码：0=done；1=error（未捕获异常）；2=用法错误。
- **CPU 强制**：入口先把 CUDA_VISIBLE_DEVICES 置空（先于一切 torch 导入）——
  剪枝全程 CPU，不占显存、不与训练/推理抢卡；
- 主窗口进程零剪枝内存：torch/torch_pruning/模型权重全部活在本子进程，
  内存失控时父窗口按水位自动终止（psutil 轮询），本进程无从拖垮界面；
- --sleep-after PHASE:SECONDS（隐藏参数，仅供测试）：发出该相位后挂起指定
  秒数——父窗口的紧急终止/水位自动终止测试需要一个"可被杀中的"子进程。
"""

import argparse
import json
import os
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 必须先于任何 torch 导入

# 允许任意工作目录启动（launcher/platform_entry 不保证 cwd=项目根）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_EMIT_LOCK = threading.Lock()   # CR#4：看门狗线程与主线程共用 stdout——整行原子写出


def _emit(**kw) -> None:
    try:
        line = json.dumps(kw, ensure_ascii=False)
    except TypeError:
        # 防御：结果混入不可序列化对象时降级为字符串，保证协议行可产出
        line = json.dumps(
            {k: (v if k == "event" else str(v)) for k, v in kw.items()}
            | {"stripped": True},
            ensure_ascii=False)
    with _EMIT_LOCK:
        print(line, flush=True)


def _progress_factory(sleep_map: dict):
    """把 pruning 的 progress 回调接到 JSON 行协议；支持测试挂起钩子。"""

    def _progress(phase: str, detail: str = "") -> None:
        _emit(event="phase", name=phase, detail=detail)
        secs = sleep_map.get(phase)
        if secs:
            time.sleep(secs)

    return _progress


def _install_memory_guard(limit_mb: int = 0) -> None:
    """内存自保兜底：子进程 RSS 超限即主动退出（中文事件行）。

    父窗口水位看门狗只在 UI 发起剪枝时存在；CLI/复现直跑本 worker 没有
    父看门狗，DepGraph 组合爆炸（实测工业优化 R-CNN 45GB+、YOLO 30GB+）
    会拖垮整机。看门狗线程为守护线程，正常完成路径不受影响。
    limit_mb<=0 时取默认 8192，可用环境变量 XCCV_PRUNE_MEM_LIMIT_MB 覆盖
    （低内存工控机下调低阈值）。
    """
    limit_mb = int(os.environ.get("XCCV_PRUNE_MEM_LIMIT_MB")
                   or limit_mb or 8192)   # CR#5：阈值可配置
    try:
        import psutil
    except ImportError:
        # CR#5：兜底缺席必须留痕——静默跳过 = 兜底不存在
        _emit(event="phase", name="watchdog",
              detail="psutil 不可用：内存自保看门狗未启用")
        return

    proc = psutil.Process()

    def _watch():
        peak = 0
        fails = 0
        while True:
            try:
                rss = proc.memory_info().rss // (1024 * 1024)
                fails = 0
                peak = max(peak, rss)
                if rss > limit_mb:
                    _emit(event="error", message=(
                        f"剪枝进程内存超限（{rss} MB > {limit_mb} MB，"
                        f"峰值 {peak} MB）——依赖分组组合爆炸，已自动终止。"
                        "该结构请改用受支持的剪枝路径或关闭相应结构后重试"))
                    _flush_and_exit(3)
            except Exception as e:  # noqa: BLE001
                # CR#1：瞬时异常（如句柄竞态）容忍重试；连续失败才放弃
                # 兜底，且放弃前必须留痕——静默失效 = 兜底不存在
                fails += 1
                if fails >= 5:
                    _emit(event="error", message=(
                        f"剪枝内存看门狗连续 {fails} 次采样失败，已停用"
                        f"（最后一次：{type(e).__name__}）——内存失控时"
                        "请依赖外部终止手段"))
                    return
            time.sleep(1.0)

    threading.Thread(target=_watch, daemon=True).start()


def _flush_and_exit(code: int) -> None:
    try:
        sys.stdout.flush()
    finally:
        os._exit(code)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="xccv.engine.prune_worker")
    ap.add_argument("--mode", choices=["pre", "post"])
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--ratio", type=float, default=0.0)
    ap.add_argument("--dataset-dir")
    ap.add_argument("--task")
    ap.add_argument("--model-name")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--sleep-after", action="append", default=[],
                    help="测试钩子：PHASE:SECONDS，相位上报后挂起")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    sleep_map = {}
    for spec in args.sleep_after:
        name, _, secs = spec.partition(":")
        sleep_map[name] = float(secs or 1)

    _emit(event="hello", protocol_version=1, task_kind="prune",
          pid=os.getpid())

    if args.selftest:
        _emit(event="phase", name="start", detail="selftest")
        _emit(event="done", ok=True, message="selftest",
              metrics={"status": "applied", "detail": "selftest"})
        return 0
    if args.mode not in ("pre", "post"):
        _emit(event="error", message="--mode 必须为 pre/post（或用 --selftest）")
        return 2
    if not args.dst or args.mode == "post" and not args.src:
        _emit(event="error", message="缺少 --dst（post 模式还需 --src）")
        return 2

    progress = _progress_factory(sleep_map)
    _install_memory_guard()
    try:
        if args.mode == "post":
            from xccv.engine.models.pruning import prune_checkpoint

            _emit(event="phase", name="start",
                  detail=f"post src={args.src} ratio={args.ratio:g}")
            result = prune_checkpoint(args.src, args.dst, args.ratio,
                                      progress=progress)
        else:
            from xccv.engine.models.pruning import pretrain_prune
            from xccv.training.dataset_stats import collect_stats

            _emit(event="phase", name="start",
                  detail=f"pre model={args.model_name} ratio={args.ratio:g}")
            progress("scan", detail="扫描数据集类别…")
            stats = collect_stats(args.task, args.dataset_dir)
            if not stats.classes:
                _emit(event="done", ok=True,
                      message=f"数据集中未发现类别（{args.dataset_dir}）",
                      metrics={"status": f"数据集中未发现类别"
                                          f"（{args.dataset_dir}）"})
                return 0
            result = pretrain_prune(
                args.model_name, args.task, len(stats.classes), args.ratio,
                classes=stats.classes, image_width=args.width,
                image_height=args.height, device="cpu", progress=progress)
            if result.get("status") == "applied":
                import torch

                tmp = str(args.dst) + ".part"
                with open(tmp, "wb") as f:
                    torch.save(result["ckpt"], f)
                os.replace(tmp, args.dst)
                result["dst"] = str(args.dst)
        # ckpt 含整个网络对象（不可 JSON 序列化也不该走 stdout）——
        # 产物已落盘，emit 前剥离，避免 done 行崩溃
        result.pop("ckpt", None)
        _emit(event="done", ok=True,
              message=str(result.get("status", "")),
              metrics=result)
        return 0
    except Exception as e:  # noqa: BLE001  任何未捕获异常=error 事件+退出码 1
        _emit(event="error", message=f"{type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

