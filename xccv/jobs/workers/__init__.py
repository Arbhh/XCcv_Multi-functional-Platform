"""jobs 任务子进程集合（协议 v1：docs/job_protocol_v1.md）。

每个 worker 独立模块零 UI 依赖；解释器经 app_paths.engine_python()
（引擎 venv）由 jobs 运行器拉起。
"""