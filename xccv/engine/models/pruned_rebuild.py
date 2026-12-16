"""剪枝产物去 pickle：按 state_dict 形状重建剪后网络（形状移植）。

背景：剪枝产物此前内嵌整个 nn.Module（net_module pickle）——加载面存在
任意代码执行风险，且与 weights_only 安全加载互斥。结构化剪枝（torch-pruning）
不改变网络拓扑、只收缩各层通道——state_dict 的每层形状即为完整结构描述。

重建方式（形状移植）：按原始架构构建标准网络，再把与 state_dict 形状失配的
叶子层（Conv2d/BatchNorm2d/Linear）以目标形状重新实例化并复制权重/缓冲。
- 拓扑与前向连线完全保持（剪枝不增删模块，只收通道）；
- 各模块构造参数（stride/padding/groups/dilation/eps/affine 等）取自原模块；
- 覆盖 ResNet 系（含工业优化 CBAM 附加层）/ MobileNetV3 / R-CNN 全栈，
  与剪枝入口的忽略层策略无关。

ckpt 口径（pruned_v2）：{"pruned_v2": {"scheme": "shape-transplant", ...}} +
state_dict；旧格式（net_module 内嵌对象）文件加载被 ckpt_safe 拒绝并给
迁移指引（内存直传的 dict 兼容保留——对象已在内存，无 pickle 面）。
"""

import torch
from torch import nn


def _owner(net: nn.Module, name: str) -> tuple[nn.Module, str]:
    """name（如 layer1.0.conv1）的父模块与属性名。"""
    parts = name.split(".")
    parent = net
    for p in parts[:-1]:
        child = parent._modules.get(p)
        if child is None:
            raise KeyError(f"module not found: {name}")
        parent = child
    return parent, parts[-1]


def _rebuild_conv(module: nn.Conv2d, w) -> nn.Conv2d:
    ks, st, dl = module.kernel_size, module.stride, module.dilation
    pad = module.padding
    pad_arg = pad if isinstance(pad, str) else (int(pad[0]), int(pad[1]))
    return nn.Conv2d(
        int(w.shape[1]), int(w.shape[0]), (int(ks[0]), int(ks[1])),
        stride=(int(st[0]), int(st[1])), padding=pad_arg,
        dilation=(int(dl[0]), int(dl[1])), groups=module.groups,
        bias=module.bias is not None, padding_mode=module.padding_mode)


def _rebuild_bn(module: nn.BatchNorm2d, w) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(
        int(w.shape[0]), eps=module.eps, momentum=module.momentum,
        affine=module.affine, track_running_stats=module.track_running_stats)


def _rebuild_linear(module: nn.Linear, w) -> nn.Linear:
    return nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=module.bias is not None)


def transplant_state_dict(net: nn.Module, state_dict: dict) -> nn.Module:
    """把 state_dict 的形状移植到 net：失配层按目标形状重建并整体复制。

    形状一致的层不动（后续 load_state_dict 常规填充）；返回同一 net 实例。
    """
    matched = {}
    for name, module in net.named_modules():
        w = state_dict.get(f"{name}.weight")
        if w is None or not isinstance(w, torch.Tensor) or w.dim() == 0:
            continue
        new: nn.Module | None = None
        if isinstance(module, nn.Conv2d) and tuple(w.shape) != tuple(module.weight.shape):
            new = _rebuild_conv(module, w)
        elif isinstance(module, nn.BatchNorm2d) and tuple(w.shape) != tuple(module.weight.shape):
            new = _rebuild_bn(module, w)
        elif isinstance(module, nn.Linear) and tuple(w.shape) != tuple(module.weight.shape):
            new = _rebuild_linear(module, w)
        if new is None:
            continue
        # 全量复制参数与缓冲（weight/bias/running_* 等）
        for pname, pt in new.named_parameters(recurse=False):
            src = state_dict.get(f"{name}.{pname}")
            if src is not None and tuple(src.shape) == tuple(pt.shape):
                with torch.no_grad():
                    pt.copy_(src)
        for bname, bt in new.named_buffers(recurse=False):
            src = state_dict.get(f"{name}.{bname}")
            if src is not None and tuple(src.shape) == tuple(bt.shape):
                with torch.no_grad():
                    bt.copy_(src)
        parent, attr = _owner(net, name)
        setattr(parent, attr, new)
        matched[name] = tuple(w.shape)
    return net


def rebuild_pruned_net(build_fn, state_dict: dict) -> nn.Module:
    """按原架构构建标准网络 → 形状移植剪后权重。build_fn 无参（闭包带配置）。"""
    net = build_fn()
    return transplant_state_dict(net, state_dict)
