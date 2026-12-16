"""模型抽象基类、训练配置与训练回调协议。"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..dataset.base import TaskType
from ..dataset.prepare import PreparedData, prepare
from ..io_utils import save_json
from .prediction import Prediction  # 纯数据契约在 torch-free 模块，此处再导出


def resolve_device(device: str = "auto") -> str:
    """auto：有 NVIDIA GPU 用 GPU，否则 CPU。"""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


# ---- 家族专属参数（TrainConfig 瘦身收纳）----
# 语义属特定模型家族/切图流程的参数不再占用主配置字段，统一收进
# model_params；缺省值集中此处——Web/Qt 训练表单 spec 与训练装配共用
# 同一口径。属性访问经 TrainConfig.__getattr__ 兼容旧消费点，语义不变。
FAMILY_PARAM_DEFAULTS: dict = {
    # R-CNN 家族
    "rpn_reduced": False,         # 削减 RPN 候选框（2000→256）
    "anchor_small": False,        # 小目标锚框自适应：底径=入网短边/80
    "rcnn_optimizer": "adamw",    # 优化器（adamw|sgd）
    "rcnn_learning_rate": 0.0,    # 0=自动（AdamW→1e-4；sgd→learning_rate）
    "rcnn_weight_decay": 0.05,    # AdamW 权重衰减（sgd 走 weight_decay）
    "train_input": 0,             # 两段式缩放：0=跟随画布；显式设 32 的倍数
                                  # 且<画布短边时入网前 keep_ratio 缩到该尺寸
    # Mask R-CNN / maskrcnn18
    "mask_head_light": False,     # 轻量掩码头（4 层 256 → 2 层 128）
    "slim_head": False,           # slim 头（仅 maskrcnn18）：FPN64+两层256FC
    # YOLO 家族
    "p2_head": False,             # P2 小目标检测头（stride 4 第四检测层）
    # 切图训练（R-CNN 家族 opt-in；验证集始终整图评估）
    "tiling": False,              # 需配合推理侧分块 tiled_infer
    "tile_size": 640,             # tile 边长（像素）
    "tile_overlap": 0.2,          # 相邻 tile 重叠比例
    "bg_tile_keep": 0.15,         # 无目标 tile 保留率（负样本防刷屏）
    "min_visibility": 0.3,        # 裁剪后可见面积比低于此值的目标丢弃
    "mix_full_view": 0.1,         # 整图混入比例（防"只见局部"分布偏移）
    # 划分口径
    "group_split": False,         # 按原图分组划分（外部切图数据集防同图泄漏）
}


def family_params_view(model_params: dict | None) -> dict:
    """model_params → 家族参数完整视图（缺省补齐；表单 spec/快照展示用）。"""
    out = dict(FAMILY_PARAM_DEFAULTS)
    out.update({k: v for k, v in (model_params or {}).items()
                if k in FAMILY_PARAM_DEFAULTS})
    return out


@dataclass
class TrainConfig:
    """一次训练的通用设置（训练平台各表单的落点）。

    TrainConfig 瘦身：家族专属参数（R-CNN/Mask/maskrcnn18/YOLO/
    切图）收进 model_params，主配置只留通用项；旧属性访问
    （cfg.rpn_reduced 等）经 __getattr__ 兼容，引擎消费点语义不变。
    """

    task: TaskType
    dataset_dir: Path
    output_dir: Path            # 本次训练输出目录（权重、指标、导出数据）
    model_name: str
    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_ratio: float = 0.2      # 验证集比例
    train_ratio: float = 0.0    # 训练集占比（0=自动 1-val_ratio；与 val_ratio 之和>1 时允许重叠）
    eval_interval: int = 1      # 每多少轮验证一次
    multiply_factor: int = 1    # 每轮重复学习次数（epoch 内训练集重复遍数）
    augment_ops: dict = field(default_factory=dict)  # {"random_brightness": {"max_delta": 30}, ...}
    augment_probs: dict = field(default_factory=dict)  # 每算子启用概率 {"random_flip_h": 0.5}；缺失按 0.5
    image_size: int = 0         # 0 表示用模型默认值（方形）；被宽高指定覆盖
    image_width: int = 0        # 训练输入宽（>0 且高>0 时生效，与增强 resize 统一）
    image_height: int = 0       # 训练输入高
    device: str = "auto"
    seed: int = 42
    use_pretrained: bool = True
    workers: int = 4
    industrial_opt: bool = True  # 工业场景优化（注意力 + 改进损失，关闭即为基线对照）
    patience: int = 10           # 早停耐心：连续 N 次验证无提升则停止（0 关闭）
    # ---- 训练加速（默认全关，GPU 工控机上按需开启）----
    freeze_backbone: bool = False  # 冻结预训练骨干，仅训练头部/工业模块（快速迁移）
    use_amp: bool = True           # AMP 混合精度（仅 GPU 生效，CPU 自动关闭）
    tf32: bool = True              # GPU 提速：TF32 + cuDNN 自动调优（Ampere+ 显卡，CPU 无影响）
    save_epoch_weights: bool = True  # 每轮保存权重到共用 epoch_weights 文件夹（覆盖式）
    resume_from_pruned: bool = False  # 从项目自有的剪枝预训练模型开始训练（不重建网络）
    # ---- 负样本（检测/分割全家族）----
    use_negatives: bool = True    # 负样本文件夹（OK/良品/负样本/背景…）内未标注图作背景训练
    # ---- 范式自有参数（0.7.3 起）与家族专属参数（瘦身收纳）----
    model_params: dict = field(default_factory=dict)  # {"k_shot": 4, ...；家族键见 FAMILY_PARAM_DEFAULTS}
    # ---- 颜色模式 ----
    color_mode: str = "color"     # "color"=彩色（现状）；"gray"=训练读图转灰再复制 3 通道
    # ---- 确定性训练 ----
    deterministic: bool = False   # opt-in：种子全集+确定性算法开关（同机同种子结果可复现）

    def __getattr__(self, name: str):
        """家族参数属性访问兼容：字段已收进 model_params（瘦身收纳），
        引擎侧 cfg.rpn_reduced 等旧访问点语义不变；未收录名照常抛
        AttributeError（hasattr/复制/序列化协议不受影响）。"""
        try:
            mp = object.__getattribute__(self, "__dict__").get("model_params")
        except AttributeError:
            raise AttributeError(name) from None
        if mp is not None and name in FAMILY_PARAM_DEFAULTS:
            return mp.get(name, FAMILY_PARAM_DEFAULTS[name])
        raise AttributeError(f"{type(self).__name__} 无属性 {name!r}")


class TrainReporter:
    """训练进度回调。界面层继承它，把消息转发到 UI 线程。

    stop_requested 置 True 后，支持中断的模型（分类/R-CNN 家族）会在
    当前轮结束后停止训练并保存已有最优权重。
    """

    stop_requested: bool = False

    def on_epoch(self, epoch: int, logs: dict) -> None:
        """每完成一次验证触发，logs 如 {"train_loss": .., "val_top1": ..}。"""

    def on_train_progress(self, epoch: int, batch_index: int, batch_total: int) -> None:
        """每个批次训练后触发（轮内进度，用于总体进度条的实时百分比）。"""

    def on_message(self, text: str, frac: float | None = None) -> None:
        """阶段性消息（如预训练权重下载进度）；frac 为 None 表示不确定进度。"""

    def on_finish(self, success: bool, message: str = "") -> None:
        """训练结束（无论成败）触发。"""


def _with_run_meta(metrics: dict, cfg: TrainConfig, started: datetime,
                   ended: datetime, status: str, error: str = "") -> None:
    """把时间、状态、进度与参数快照写入指标字典（训练历史记录的数据源）。"""
    metrics["status"] = status
    metrics["start_time"] = started.strftime("%Y-%m-%d %H:%M:%S")
    metrics["end_time"] = ended.strftime("%Y-%m-%d %H:%M:%S")
    metrics["duration_sec"] = round((ended - started).total_seconds())
    metrics["epochs_planned"] = cfg.epochs
    if cfg.save_epoch_weights:
        metrics["epoch_weights_dir"] = str(Path(cfg.output_dir).parent / "epoch_weights")
    try:  # 数据集指纹（对比视图提示"数据集已修改"用）；失败不阻塞训练收尾
        from ..dataset.prepare import dataset_fingerprint

        metrics["dataset_fingerprint"] = dataset_fingerprint(cfg.dataset_dir)
    except Exception:  # 指纹辅助面：失败不阻塞训练收尾
        logging.getLogger(__name__).debug(
            "dataset fingerprint failed (history record lacks fingerprint)",
            exc_info=True)
    metrics["config"] = {
        "model_name": cfg.model_name, "epochs": cfg.epochs,
        "batch_size": cfg.batch_size, "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay, "val_ratio": cfg.val_ratio,
        "train_ratio": cfg.train_ratio,
        "eval_interval": cfg.eval_interval, "multiply_factor": cfg.multiply_factor,
        "augment_ops": cfg.augment_ops, "augment_probs": cfg.augment_probs,
        "image_size": cfg.image_size,
        "image_width": cfg.image_width, "image_height": cfg.image_height,
        "device": cfg.device, "seed": cfg.seed, "industrial_opt": cfg.industrial_opt,
        "patience": cfg.patience, "use_pretrained": cfg.use_pretrained,
        "freeze_backbone": cfg.freeze_backbone, "rpn_reduced": cfg.rpn_reduced,
        "use_amp": cfg.use_amp, "mask_head_light": cfg.mask_head_light,
        "slim_head": cfg.slim_head,
        "anchor_small": cfg.anchor_small,
        "rcnn_optimizer": cfg.rcnn_optimizer,
        "rcnn_learning_rate": cfg.rcnn_learning_rate,
        "rcnn_weight_decay": cfg.rcnn_weight_decay,
        "tf32": cfg.tf32, "save_epoch_weights": cfg.save_epoch_weights,
        "use_negatives": bool(cfg.use_negatives),
        "p2_head": bool(cfg.p2_head),
        "color_mode": str(cfg.color_mode),
        "deterministic": bool(cfg.deterministic),
        "model_params": dict(cfg.model_params or {}),
    }
    if error:
        metrics["error"] = error
    metrics.setdefault("history", [])


def negative_fp_stats(predict_fn, val_samples, conf: float = 0.25) -> dict:
    """验证集负样本（无标注的 OK 图）上的误检统计；无负样本时返回 {}。

    neg_fp_per_img=平均每张 OK 图的误检框数；neg_fp_img_rate=出现误检的
    OK 图占比（过检率）。predict_fn(image_bgr) -> Prediction，conf 为计数阈值。
    """
    from ..io_utils import imread_unicode

    n_box = n_hit = seen = 0
    for s in val_samples:
        if s.shapes:
            continue
        img = imread_unicode(s.image_path)
        if img is None:
            continue
        pred = predict_fn(img)
        k = sum(1 for sc in (pred.scores or []) if float(sc) >= conf)
        n_box += k
        n_hit += 1 if k else 0
        seen += 1
    if not seen:
        return {}
    return {"neg_fp_per_img": round(n_box / seen, 3),
            "neg_fp_img_rate": round(n_hit / seen, 4),
            "neg_val_images": seen}


class BaseModel(ABC):
    """所有模型的统一接口。子类声明 family（数据家族）与 supported_tasks。"""

    name: str = ""
    family: str = ""                 # "yolo" | "coco" | "folder"
    supported_tasks: tuple = ()
    default_image_size: int = 640
    # 需求：对外暴露分数语义元数据，供测试平台、复盘面板与部署共用
    # 服务读此元数据渲染提示，新增范式接入即自带语义（杜绝隐式口径）。
    # key: conf=检出置信度(0~1)；z=OK 分布标定 z 分数（无上界）；prob=分类
    # softmax 概率(0~1)。range[1] 为 None 表示无上界（阈值轴按数据动态规划）。
    score_semantics: dict = {  # noqa: RUF012 - 类级默认值，实例按模型覆盖
        "key": "conf", "name": "置信度", "range": [0.0, 1.0],
        "higher": "分数越高越可信",
    }
    # 模型实例所属任务（复盘/测试链路按此路由统计口径；None=未声明）
    task: "TaskType | None" = None

    def __init__(self, num_classes: int, device: str = "auto"):
        self.num_classes = num_classes
        self.device = resolve_device(device)
        self.classes: list[str] | None = None

    # ---- 对界面暴露的主流程 ----
    @staticmethod
    def _apply_gpu_tuning(cfg: TrainConfig) -> None:
        """GPU 提速（仅 CUDA 环境生效，CPU 无影响）：

        - TF32：Ampere+ 显卡上 FP32 矩阵乘/卷积零成本加速；
        - cudnn.benchmark：固定输入尺寸训练时自动搜索最优卷积算法并缓存。
        """
        if not cfg.tf32 or not torch.cuda.is_available():
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def train(self, cfg: TrainConfig, reporter: TrainReporter | None = None) -> dict:
        """模板方法：数据准备 -> 训练 -> 保存指标。界面只调这一个。"""
        reporter = reporter or TrainReporter()
        started = datetime.now()
        self._apply_gpu_tuning(cfg)
        try:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            data = prepare(
                task=cfg.task,
                family=self.family,
                dataset_dir=cfg.dataset_dir,
                val_ratio=cfg.val_ratio,
                train_ratio=cfg.train_ratio or None,
                seed=cfg.seed,
                multiply_factor=cfg.multiply_factor,
                augment_ops=cfg.augment_ops,
                augment_probs=cfg.augment_probs,
                use_negatives=cfg.use_negatives,
                group_split=bool(cfg.group_split),
            )
            # 轮次权重存档：共用文件夹（output_dir 的上级 = 模型储存路径），
            # 数据准备成功后清空旧训练内容，本次训练逐轮覆盖写入
            self.epoch_store = None
            if cfg.save_epoch_weights:
                from ..epoch_weights import EpochWeightStore

                self.epoch_store = EpochWeightStore(Path(cfg.output_dir).parent)
                self.epoch_store.reset()
                logging.getLogger(__name__).info(
                    "轮次权重存档: %s（每轮保存，新训练自动覆盖）", self.epoch_store.dir)
            torch.manual_seed(cfg.seed)
            np.random.seed(cfg.seed)
            import random as _random

            _random.seed(cfg.seed)
            if cfg.deterministic:
                # 确定性训练：种子全集 + 确定性算法开关。
                # warn_only=True：个别算子不支持确定性实现时降级告警而非中断
                # （厂商 FAQ"个别算子不支持"口径）；性能有损失，默认关。
                import os as _os

                _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                torch.use_deterministic_algorithms(True, warn_only=True)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(cfg.seed)
            metrics = self.fit(data, cfg, reporter)
            _with_run_meta(metrics, cfg, started, datetime.now(),
                           status="interrupted" if reporter.stop_requested else "completed")
            save_json(cfg.output_dir / "metrics.json", metrics)
            # run_manifest.json（环境/数据指纹 + 完整参数快照）
            from .manifest import write_run_manifest

            write_run_manifest(cfg, metrics, cfg.output_dir)
            reporter.on_finish(True)
            return metrics
        except Exception as e:  # 训练失败要把原因带回界面，同时留档到历史记录
            try:
                failed: dict = {}
                _with_run_meta(failed, cfg, started, datetime.now(),
                               status="failed", error=f"{type(e).__name__}: {e}")
                save_json(cfg.output_dir / "metrics.json", failed)
            except Exception:  # 失败留档失败不二次打断：原异常照常上抛
                logging.getLogger(__name__).debug(
                    "failed-run metrics.json write failed", exc_info=True)
            reporter.on_finish(False, f"{type(e).__name__}: {e}")
            raise

    @abstractmethod
    def fit(self, data: PreparedData, cfg: TrainConfig, reporter: TrainReporter) -> dict:
        """在已导出的数据上训练，返回最终指标字典（含混淆矩阵与 history）。"""

    @abstractmethod
    def predict(self, image_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> Prediction:
        """对单张 BGR 图推理。"""

    @abstractmethod
    def load_weights(self, path: Path) -> None:
        """加载本模型保存的权重（测试平台用），同时恢复 classes。"""


