"""基础网络层：时间编码、FiLM 条件、多层感知机。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """正弦时间/位置编码 PE(t)。

    :param t: (bs,) 的归一化时间或任意标量
    :param dim: 输出维度
    :return: (bs, dim) 的编码向量
    """
    t = t.float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device) / half
    )
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)  # (bs, half)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class MLP(nn.Module):
    """简单多层感知机。"""

    def __init__(self, dims: list[int], activation: nn.Module = nn.SiLU(), dropout: float = 0.0):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation)
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FiLM(nn.Module):
    """特征级线性调制：用条件向量生成 scale/shift 并作用于输入。"""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.scale = nn.Linear(cond_dim, hidden_dim)
        self.shift = nn.Linear(cond_dim, hidden_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (..., hidden_dim), cond: (..., cond_dim)
        gamma = self.scale(cond) + 1.0
        beta = self.shift(cond)
        return x * gamma + beta


class PreNorm(nn.Module):
    """带残差的前置 LayerNorm 包装。"""

    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.fn(self.norm(x), *args, **kwargs) + x


class LoRALinear(nn.Linear):
    """Zero-initialized low-rank adapter subclassing nn.Linear so pretrained
    `weight` and `bias` state_dict keys stay 100% identical.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=dtype
        )
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.lora_rank = int(rank)
        self.lora_alpha = float(alpha)
        self.lora_scale = self.lora_alpha / float(self.lora_rank)
        self.lora_A = nn.Parameter(
            torch.empty((self.lora_rank, in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, self.lora_rank), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        lora_a = self.lora_A.to(dtype=x.dtype)
        lora_b = self.lora_B.to(dtype=x.dtype)
        delta = F.linear(F.linear(x, lora_a), lora_b) * self.lora_scale
        return base + delta.to(dtype=base.dtype)


def apply_lora_to_linear_layers(
    root: nn.Module,
    rank: int,
    alpha: float,
    target_suffixes: tuple[str, ...],
) -> int:
    """Replace matching nn.Linear layers in-place with zero-init LoRALinear."""
    if rank <= 0:
        return 0
    replaced = 0
    for full_name, module in list(root.named_modules()):
        if not isinstance(module, nn.Linear) or isinstance(module, LoRALinear):
            continue
        if not any(
            full_name == suffix or full_name.endswith("." + suffix)
            for suffix in target_suffixes
        ):
            continue
        parent_name, _, attr_name = full_name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        eff_rank = max(1, min(int(rank), int(module.in_features), int(module.out_features)))
        eff_alpha = float(alpha) * (float(eff_rank) / float(rank))
        wrapped = LoRALinear(
            module.in_features,
            module.out_features,
            rank=eff_rank,
            alpha=eff_alpha,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        with torch.no_grad():
            wrapped.weight.copy_(module.weight)
            if module.bias is not None and wrapped.bias is not None:
                wrapped.bias.copy_(module.bias)
        setattr(parent, attr_name, wrapped)
        replaced += 1
    return replaced


def set_lora_only_trainable(root: nn.Module) -> int:
    """Freeze all parameters in `root` except LoRA A/B weights."""
    root.requires_grad_(False)
    trainable = 0
    for name, param in root.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B") or name in ("lora_A", "lora_B"):
            param.requires_grad_(True)
            trainable += param.numel()
    return trainable


def merge_lora_layers_inplace(root: nn.Module) -> int:
    """Losslessly fold LoRALinear adapters into plain nn.Linear for fast eval/inference."""
    merged = 0
    for full_name, module in list(root.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent_name, _, attr_name = full_name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        linear = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        with torch.no_grad():
            delta = (module.lora_B.float() @ module.lora_A.float()) * float(module.lora_scale)
            linear.weight.copy_((module.weight.float() + delta).to(dtype=module.weight.dtype))
            if module.bias is not None and linear.bias is not None:
                linear.bias.copy_(module.bias)
        setattr(parent, attr_name, linear)
        merged += 1
    return merged
