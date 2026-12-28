"""离散扩散噪声调度与类别转移矩阵。

FEG-Diff 仅对化学键类别（边）做离散扩散，节点原子类型 X 全程固定。
本模块提供：
- 余弦噪声调度（预计算 beta / alpha_bar）
- 基于数据边缘分布 m 的类别转移矩阵 Q^t 与累积转移矩阵 Q̄^t
"""
from __future__ import annotations

import numpy as np
import torch


def cosine_beta_schedule_discrete(timesteps: int, s: float = 0.008) -> np.ndarray:
    """离散余弦调度（来自 https://openreview.net/forum?id=-NEXDKk8gZ）。

    返回长度为 `timesteps` 的 beta 数组。
    """
    steps = timesteps + 2
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(0.5 * np.pi * ((x / steps) + s) / (1 + s)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = 1 - alphas
    return betas.squeeze()


def custom_beta_schedule_discrete(
    timesteps: int, average_num_nodes: int = 50, s: float = 0.008
) -> np.ndarray:
    """面向图结构的自定义调度：保证早期步每图仅有少数边更新（DiGress 风格）。"""
    steps = timesteps + 2
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(0.5 * np.pi * ((x / steps) + s) / (1 + s)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = 1 - alphas
    assert timesteps >= 100
    p = 4 / 5  # 1 - 1 / num_edge_classes
    num_edges = average_num_nodes * (average_num_nodes - 1) / 2
    updates_per_graph = 1.2
    beta_first = updates_per_graph / (p * num_edges)
    betas[betas < beta_first] = beta_first
    return np.array(betas)


class PredefinedNoiseScheduleDiscrete(torch.nn.Module):
    """预定义离散噪声调度，提供 beta_t 与 alpha_bar_t 查询。"""

    def __init__(self, noise_schedule: str, timesteps: int):
        super().__init__()
        self.timesteps = timesteps
        if noise_schedule == "cosine":
            betas = cosine_beta_schedule_discrete(timesteps)
        elif noise_schedule == "custom":
            betas = custom_beta_schedule_discrete(timesteps)
        else:
            raise ValueError(f"未知噪声调度: {noise_schedule}")

        self.register_buffer("betas", torch.from_numpy(betas).float())
        self.alphas = 1.0 - torch.clamp(self.betas, min=0.0, max=0.9999)
        log_alpha = torch.log(self.alphas)
        log_alpha_bar = torch.cumsum(log_alpha, dim=0)
        self.alphas_bar = torch.exp(log_alpha_bar)
        # 前置 alpha_bar_0 = 1，使整数索引 t_int ∈ [0, T] 可直接查表
        self.register_buffer(
            "alphas_bar_ext", torch.cat([torch.ones(1), self.alphas_bar], dim=0)
        )

    def forward(self, t_normalized: torch.Tensor) -> torch.Tensor:
        """给定归一化时间 t_normalized ∈ [0, 1]，返回对应 beta_t。"""
        t_int = torch.round(t_normalized * self.timesteps).long().clamp(1, self.timesteps)
        return self.betas.to(t_int.device)[t_int - 1]

    def get_alpha_bar(self, t_normalized: torch.Tensor) -> torch.Tensor:
        t_int = torch.round(t_normalized * self.timesteps).long().clamp(0, self.timesteps)
        return self.alphas_bar_ext.to(t_normalized.device)[t_int]

    def get_beta_int(self, t_int: torch.Tensor) -> torch.Tensor:
        """整数时间步 t_int ∈ [1, T] 对应的 beta_t。"""
        t_int = t_int.long().clamp(1, self.timesteps)
        return self.betas.to(t_int.device)[t_int - 1]

    def get_alpha_bar_int(self, t_int: torch.Tensor) -> torch.Tensor:
        """整数时间步 t_int ∈ [0, T] 对应的 alpha_bar_t（t=0 时为 1）。"""
        t_int = t_int.long().clamp(0, self.timesteps)
        return self.alphas_bar_ext.to(t_int.device)[t_int]


class MarginalEdgeTransition:
    """基于数据边缘分布 m 的边类别转移矩阵。

    Q^t   = β_t · (1 m^T) + (1 - β_t) · I
    Q̄^t   = ᾱ_t · I + (1 - ᾱ_t) · (1 m^T)

    其中 m ∈ Δ^{d_e-1} 为训练集键类别经验边缘分布。
    """

    def __init__(self, e_marginals: torch.Tensor):
        """
        :param e_marginals: shape (d_e,) 的经验边缘分布向量 m。
        """
        self.E_classes = e_marginals.shape[0]
        self.e_marginals = e_marginals
        # 每行均为 m^T，即向边缘分布转移的随机矩阵
        self.u_e = e_marginals.unsqueeze(0).expand(self.E_classes, -1).unsqueeze(0)

    def get_Qt(self, beta_t: torch.Tensor) -> torch.Tensor:
        """返回单步转移矩阵 Q^t，shape (bs, d_e, d_e)。"""
        beta_t = beta_t.reshape(-1, 1, 1)
        u_e = self.u_e.to(beta_t.device)
        eye = torch.eye(self.E_classes, device=beta_t.device).unsqueeze(0)
        return beta_t * u_e + (1 - beta_t) * eye

    def get_Qt_bar(self, alpha_bar_t: torch.Tensor) -> torch.Tensor:
        """返回累积转移矩阵 Q̄^t，shape (bs, d_e, d_e)。"""
        alpha_bar_t = alpha_bar_t.reshape(-1, 1, 1)
        u_e = self.u_e.to(alpha_bar_t.device)
        eye = torch.eye(self.E_classes, device=alpha_bar_t.device).unsqueeze(0)
        return alpha_bar_t * eye + (1 - alpha_bar_t) * u_e


def build_edge_transition(
    noise_schedule: str, timesteps: int, e_marginals: torch.Tensor
):
    """便捷构造：返回 (schedule, transition) 二元组。"""
    schedule = PredefinedNoiseScheduleDiscrete(noise_schedule, timesteps)
    transition = MarginalEdgeTransition(e_marginals)
    return schedule, transition
