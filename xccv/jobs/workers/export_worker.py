"""加速导出子进程（TensorRT / OpenVINO / ONNX，协议 v1）。

用法：
    python -m xccv.jobs.workers.export_worker --backend trt --src <best.pt>
        --dst <out> [--imgsz 640 | 586x1920] [--half 1|0]
    python -m xccv.jobs.workers.export_worker --backend ov --src <best.pt>
        --dst <out> [--imgsz 640 | 586x1920]
    python -m xccv.jobs.workers.export_worker --backend onnx --src <best.pt>
        --dst <out> [--imgsz 640 | 586x1920]

stdout 事件行：hello → phase(load/build/save) → progress(frac, text) →
done(ok/message/metrics)；异常走 error 事件 + 退出码 1；参数/用法错误走
error 事件 + 退出码 2。
torch / TensorRT / OpenVINO 全部在本进程加载——UI 壳层进程零推理内存。
"""

import argparse
import json
import logging
import os
import sys
import threading
import time

log = logging.getLogger(__name__)

_EMIT_LOCK = threading.Lock()   # 进度回调与主流程共写 stdout——整行原子


def _emit(**kw) -> None:
    line = json.dumps(kw, ensure_ascii=False, default=str)
    with _EMIT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def _parse_imgsz(text: str | None):
    """'640' 或 '高x宽'（如 586x1920）；空返回 None。

    口径与 modeltools 窗口侧 _parse_imgsz 一致：原文顺序 (高, 宽)，
    支持 ×/X/* 分隔；每侧 32~2048；两侧相等折叠为 int——export_engine
    的 imgsz 即此语义。
    """
    if not text:
        return None
    t = str(text).strip().lower().replace("×", "x").replace("*", "x")
    if not t:
        return None
    parts = [p.strip() for p in t.split("x") if p.strip()]
    try:
        vals = [int(p) for p in parts]
    except ValueError:
        return None
    if not vals or any(v < 32 or v > 2048 for v in vals):
        return None
    if len(vals) == 1:
        return vals[0]
    if len(vals) == 2:
        return vals[0] if vals[0] == vals[1] else (vals[0], vals[1])
    return None


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="xccv.jobs.workers.export_worker")
    ap.add_argument("--backend", choices=["trt", "ov", "onnx"], default="")
    ap.add_argument("--src", default="")
    ap.add_argument("--dst", default="")
    ap.add_argument("--imgsz", default="")
    ap.add_argument("--half", default="1")
    ap.add_argument("--selftest", action="store_true",
                    help="协议自检：hello/phase/progress/done 全链路 emit"
                         "（不加载 torch，供门禁快速回归）")
    args = ap.parse_args(argv)

    _emit(event="hello", protocol_version=1, task_kind="export",
          pid=os.getpid())

    if args.selftest:
        _emit(event="phase", name="start", detail="selftest")
        _emit(event="progress", frac=0.5, text="halfway")
        _emit(event="done", ok=True, message="selftest",
              metrics={"dst": "selftest.engine", "seconds": 0.0})
        return 0
    if args.backend not in ("trt", "ov", "onnx") or not args.dst:
        _emit(event="error",
              message="--backend 必须为 trt/ov/onnx，且 --src/--dst 必填"
                      "（或用 --selftest）")
        return 2

    raw_imgsz = str(args.imgsz or "").strip()
    imgsz = _parse_imgsz(raw_imgsz)
    if raw_imgsz and imgsz is None:
        _emit(event="log", level="warning",
              text=f"非法 imgsz={raw_imgsz}（每侧 32~2048），已按模型默认尺寸导出")
    half = str(args.half).strip() not in ("0", "false", "False")
    _emit(event="phase", name="load",
          detail=f"backend={args.backend} src={args.src} imgsz={imgsz}")

    def _progress(frac: float, text: str = "") -> None:
        try:
            _emit(event="progress", frac=float(frac), text=str(text))
        except Exception:  # noqa: BLE001  进度上报失败不影响导出本体
            log.debug("进度上报失败（不影响导出本体）")

    try:
        from xccv.engine.model_export import export_engine, export_ov_model

        t0 = time.monotonic()
        if args.backend == "trt":
            _emit(event="phase", name="build", detail="TensorRT engine build")
            result = export_engine(args.src, args.dst, imgsz=imgsz,
                                   half=half, progress=_progress)
        elif args.backend == "onnx":
            from xccv.engine.onnx_runtime import export_onnx_model

            _emit(event="phase", name="build", detail="ONNX export")
            result = export_onnx_model(args.src, args.dst, imgsz=imgsz,
                                       progress=_progress)
        else:
            _emit(event="phase", name="build", detail="OpenVINO export")
            result = export_ov_model(args.src, args.dst, imgsz=imgsz,
                                     progress=_progress)
        result = dict(result or {})
        result.setdefault("dst", args.dst)
        result["seconds"] = round(time.monotonic() - t0, 1)
        _emit(event="done", ok=True, message="", metrics=result)
        return 0
    except Exception as e:  # noqa: BLE001  失败原因带回界面
        _emit(event="error", message=f"{type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())