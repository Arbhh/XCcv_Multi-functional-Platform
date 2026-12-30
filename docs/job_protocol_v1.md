# 任务运行协议 v1（job_protocol_v1）

> 以 0.8.6 两套已运行的子进程 JSON 行协议为底料
> 统一收敛：training/train_worker.py（训练）与 engine/prune_worker.py（剪枝）。
> 消费方：xccv/jobs/ 运行器（train_proc.py 与 modeltools 剪枝托管壳
> 收敛目标）。doc_reconcile 将校验本文 protocol_version: 1 与实现一致性。

## 一、总则

- 传输：子进程 stdout，每行一个 JSON 对象（UTF-8），写后立即 flush；
  父进程逐行读取解析（半行/截断行丢弃不中断）。
- 原子性：子进程内多线程共写 stdout 时必须持锁整行写出（_EMIT_LOCK
  先例——看门狗线程与主线程并发 emit）。
- 进程启动：python -m <worker_module> <args>；父侧以 cwd= 显式传工作
  目录；GUI 进程拉起子进程必须重定向 stdin/stdout/stderr（stdin/stdout/stderr 三件套）。
- 握手：protocol_version 载于首个事件行 hello；父进程校验不匹配即
  终止并上报（防新旧 worker/壳错配）。
- 编码：JSON ensure_ascii=False；不可序列化值经 default=str 兜底。

## 二、事件集

### 子 → 父（stdout 事件行）

| event | 字段 | 语义 | 底料映射 |
|---|---|---|---|
| hello | protocol_version=1, task_kind, pid | 首行握手 | 新增（两 worker 首行补发） |
| phase | name, detail="" | 阶段进入（scan/load/trace/apply/cleanup/save…任务自定义） | prune_worker 现状 |
| status | text, frac: number 或 null | 人话状态 + 可空进度分数 [0,1] | train_worker 现状 |
| batch | epoch, batch, total | 训练批次进度 | train_worker 现状 |
| epoch | epoch, logs: object | 逐轮指标 | train_worker 现状 |
| log | level, text | 日志透传 | 新增（两 worker 现走 stderr） |
| error | message, detail="" | 可报告失败（之后必发 done=false 或进程退出 1） | prune_worker 现状 |
| done | ok, message="", metrics: object | 终态；ok=true 才有 metrics | train_worker 现状 |

### 父 → 子（stdin 控制行）

| 行 | 语义 | 底料映射 |
|---|---|---|
| stop | 请求优雅停止：分类/R-CNN/OCR = 当前轮结束保存退出；YOLO = trainer.stop 优雅退出（停止后 done/metrics 照常） | train_worker 现状；prune_worker 仅支持进程终止（DepGraph 无法中断） |

## 三、退出码

| 退出码 | 语义 |
|---|---|
| 0 | 正常收尾（done 已发，含 ok=false 的优雅停止/失败收尾——推理复盘失败走此路径） |
| 1 | 异常（error 已发或崩溃；训练异常为 error + done(ok=false) + 退出码 1；父侧读日志尾部上报） |
| 2 | 参数/用法错误（error 已发：export_worker 缺 backend/dst、infer_worker 复盘缺必填参数等） |
| 其他 | 崩溃/被杀（Job Object 终止常见 1/137）；父侧按无 done 处理 |

## 四、父侧托管语义（jobs/ 运行器契约）

1. 状态订阅：spawn(task_kind, cmd, cwd, on_event, on_exit, name)；
   事件行经 JSON 解析后回调 on_event(dict)；进程退出回调 on_exit(code)。
2. 并发闸：训练类互斥（同一时刻 <=1，与 train_lock 语义对齐）+
   其他任务 <=1；闸满即拒绝入队并上报（不排队阻塞调用方）。
3. 水位看门狗：psutil 采样 RSS，超限（默认 8GB，XCCV_PRUNE_MEM_LIMIT_MB
   可配置）→ 进程树终止 + error 事件上报（CLI 直跑兜底同款）。
4. 进程树终止：Windows Job Object（子进程全家桶一次性结束）；取消目标
   <=3 秒生效、无孤儿残留。
5. 事件顺序保证：hello 必为首行；done/进程退出后不再有事件。

## 五、worker 迁移清单（落地时逐个对齐）

| worker | 现状 | 对齐项 |
|---|---|---|
| training/train_worker.py | status/batch/epoch/done + stop | 补 hello 首行；status.frac 语义归一 |
| engine/prune_worker.py | phase/error + 看门狗 | 补 hello、done（现以退出码收尾） |
| 批量推理/预处理/导出/缺陷合成 | 进程内线程（未子进程化） | 逐类迁移，逐项验证 |

## 六、会话态扩展（常驻推理 worker，2026-12-05）

`xccv.jobs.workers.infer_worker` 在本协议之上增补**会话态**（请求-响应），
托管仍走 jobs 运行器（闸/水位/杀树不变）：

- 父 → 子（stdin 控制行）：裸 `stop` 行语义不变；会话请求为每行一个 JSON
  对象 `{"cmd": "load|predict|batch|set_flow|unload", "id": <任意值>, ...参数}`；
- 子 → 父（stdout 事件行）：`{"event": "result", "id", "ok", "data"| "error"}`
  与 `{"event": "progress", "id", "frac", "text", "done", "total"}`；id 与
  请求一一对应；
- 读线程必须先于控制行读启动完成重型导入（Windows 下 PeekNamedPipe 轮询，
  重型导入先行完成）；连续排队的 predict 只保留最新一条，其余立即回
  `error={"type":"Superseded"}`；
- 管道断开（父进程退出/关闭 stdin）即自行退出，不残留占用显存的子进程；
- 一次性复盘作业（`--review`）事件集：`hello` / `progress` / `done` +
  逐图 `review_image`（`data`=单图结果）与 `review_stats_row`（`data`=单图
  匹配统计）。`done.metrics` 只带摘要（`stats` 不含 `per_image`/`dims`
  逐检出数组），bridge 由逐图帧拼回 ReviewState——**禁止把全量结果塞进
  单行 done**。
