"""jobs 任务子进程集合（协议 v1：docs/job_protocol_v1.md）。

每个 worker 独立模块零 UI 依赖；由调用方（桥处理器 / 训练运行器）经
app_paths.engine_python() 取解释器并以 `python -m <worker>` 拉起。
"""