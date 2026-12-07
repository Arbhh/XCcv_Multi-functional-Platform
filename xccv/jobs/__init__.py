"""xccv/jobs：纯逻辑任务运行器。

子进程托管统一收敛点：训练（train_proc）与模型工具剪枝托管壳两套实现
按 docs/job_protocol_v1.md 收敛至此。零 Qt、零应用层 import（纯净性
门禁覆盖，见 tests/test_flow_app.py EnginePurityTest）。
"""

from .runner import JobHandle, JobRejected, JobRunner, job_runner

__all__ = ["JobHandle", "JobRejected", "JobRunner", "job_runner"]