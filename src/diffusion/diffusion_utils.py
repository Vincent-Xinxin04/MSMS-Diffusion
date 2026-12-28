"""离散扩散前向加噪与反向采样工具（仅边类别）。

约定：
- E/A 的 One-hot 张量形状为 (bs, n, n, d_e)，无向对称，对角线为“无键”(类别 0)。
- 所有转移矩阵为 (bs, d_e, d_e)。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sum_except_batch(x: torch.Tensor) -> torch.Tensor:
    """对 batch 维度之外的所有维度求和。"""
    return x.reshape(x.size(0), -1).sum(dim=-1)


def assert_symmetric(E: torch.Tensor) -> None:
    """断言边张量无向对称。"""
    assert torch.equal(E, torch.transpose(E, 1, 2)), "边张量不满足无向对称性"


def apply_noise(
    E: torch.Tensor,
    alpha_bar_t: torch.Tensor,
    transition,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """前向加噪：E_t ~ Categorical(E_0 · Q̄^t)。

    :param E: 干净边 One-hot (bs, n, n, d_e)
    :param alpha_bar_t: shape (bs,)
    :param transition: MarginalEdgeTransition
    :param node_mask: shape (bs, n)
    :return: 加噪边 One-hot E_t (bs, n, n, d_e)
    """
    bs, n, _, de = E.shape
    Q_bar = transition.get_Qt_bar(alpha_bar_t)  # (bs, de, de)

    # 概率 = E_0 @ Q̄^t
    prob = torch.einsum("bnij,bjo->bnio", E.to(torch.float32), Q_bar)

    # 掩码与对称化处理
    diag_mask = torch.eye(n, device=E.device, dtype=torch.bool).unsqueeze(0).expand(bs, -1, -1)
    pair_mask = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)  # (bs,n,n)
    prob = prob * pair_mask.unsqueeze(-1)
    # 对角线强制为“无键”类别
    prob[diag_mask] = F.one_hot(
        torch.zeros(bs * n, device=E.device, dtype=torch.long), num_classes=de
    ).float()
    # 掩码外区域用均匀分布，保证可采样
    prob[~pair_mask] = 1.0 / de

    E_t = sample_categorical(prob)  # (bs, n, n)
    E_t = torch.triu(E_t, diagonal=1)
    E_t = E_t + torch.transpose(E_t, 1, 2)
    return F.one_hot(E_t, num_classes=de).float()


def sample_categorical(prob: torch.Tensor) -> torch.Tensor:
    """按最后一维概率采样离散类别。

    :param prob: (..., d) 的概率张量
    :return: (...,) 的类别索引张量
    """
    flat = prob.reshape(-1, prob.size(-1))
    sampled = flat.multinomial(1).squeeze(-1)
    return sampled.reshape(prob.shape[:-1])


def sample_from_marginal(
    e_marginals: torch.Tensor,
    n: int,
    bs: int,
    node_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """从边缘分布 m 采样完全噪声边 A^T。

    :return: 对称、对角线无键的 One-hot 边张量 (bs, n, n, d_e)
    """
    de = e_marginals.shape[0]
    prob = e_marginals.view(1, 1, 1, de).expand(bs, n, n, de).clone()

    pair_mask = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    diag_mask = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0).expand(bs, -1, -1)

    prob[~pair_mask] = 1.0 / de
    prob[diag_mask] = F.one_hot(
        torch.zeros(bs * n, device=device, dtype=torch.long), num_classes=de
    ).float()

    E = sample_categorical(prob)
    E = torch.triu(E, diagonal=1)
    E = E + torch.transpose(E, 1, 2)
    return F.one_hot(E, num_classes=de).float()


def compute_batched_over0_posterior_distribution(
    E_t: torch.Tensor,
    Qt: torch.Tensor,
    Qsb: torch.Tensor,
    Qtb: torch.Tensor,
) -> torch.Tensor:
    """计算闭式反向后验 H^t(u | v, w) = Q^t_{u,v} Q̄^{t-1}_{w,u} / Q̄^t_{w,v}。

    :param E_t: 当前加噪边 One-hot (bs, n, n, de)
    :param Qt: 单步转移矩阵 Q^t (bs, de, de)
    :param Qsb: 累积转移矩阵 Q̄^{t-1} (bs, de, de)
    :param Qtb: 累积转移矩阵 Q̄^t (bs, de, de)
    :return: (bs, n*n, d_e[w], d_e[u]) 的后验张量，索引 [.., w, u] = H(u|v,w)
    """
    bs, n, _, de = E_t.shape
    E_t = E_t.flatten(start_dim=1, end_dim=-2).to(torch.float32)  # (bs, N, de)

    Qt_T = Qt.transpose(-1, -2)  # (bs, de, de)
    left_term = E_t @ Qt_T  # (bs, N, de) -> [u] 分量
    left_term = left_term.unsqueeze(dim=2)  # (bs, N, 1, de)
    right_term = Qsb.unsqueeze(1)  # (bs, 1, de, de)
    numerator = left_term * right_term  # (bs, N, de[w], de[u])

    E_t_T = E_t.transpose(-1, -2)  # (bs, de, N)
    prod = Qtb @ E_t_T  # (bs, de[w], N)
    prod = prod.transpose(-1, -2)  # (bs, N, de[w])
    denominator = prod.unsqueeze(-1)  # (bs, N, de[w], 1)
    denominator = denominator.clamp(min=1e-6)

    return numerator / denominator


def reverse_posterior_given_clean(
    p_clean: torch.Tensor,
    E_t: torch.Tensor,
    Qt: torch.Tensor,
    Qsb: torch.Tensor,
    Qtb: torch.Tensor,
) -> torch.Tensor:
    """由干净图后验 p̂(A^0=w|A^t) 边际化得到单步反向采样分布。

    p(a^{t-1}=u | A^t) = Σ_w H^t(u | v, w) · p̂(A^0=w | A^t)

    :param p_clean: 干净图后验 (bs, n, n, d_e)，索引最后一维为 w
    :return: 反向采样分布 (bs, n, n, d_e)，索引最后一维为 u
    """
    bs, n, _, de = E_t.shape
    H = compute_batched_over0_posterior_distribution(E_t, Qt, Qsb, Qtb)  # (bs, n*n, de, de)
    H = H.reshape(bs, n, n, de, de)
    p_clean = p_clean.to(torch.float32)
    # Σ_w p_clean[..., w] * H[..., w, u] -> [..., u]
    p_prev = torch.einsum("bijw,bijwu->biju", p_clean, H)
    p_prev = p_prev / (p_prev.sum(dim=-1, keepdim=True) + 1e-12)
    return p_prev


def sample_edges_from_distribution(
    p_prev: torch.Tensor, node_mask: torch.Tensor
) -> torch.Tensor:
    """从反向采样分布抽样离散边类别，并恢复无向对称与无自环。

    :param p_prev: (bs, n, n, d_e) 分布
    :return: One-hot 边张量 (bs, n, n, d_e)
    """
    bs, n, _, de = p_prev.shape
    prob = p_prev.clone()
    pair_mask = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    diag_mask = torch.eye(n, device=p_prev.device, dtype=torch.bool).unsqueeze(0).expand(bs, -1, -1)

    prob[~pair_mask] = 1.0 / de
    prob[diag_mask] = F.one_hot(
        torch.zeros(bs * n, device=p_prev.device, dtype=torch.long), num_classes=de
    ).float()

    E = sample_categorical(prob)  # (bs, n, n)
    E = torch.triu(E, diagonal=1)
    E = E + torch.transpose(E, 1, 2)
    return F.one_hot(E, num_classes=de).float()


def mask_distributions(
    true_E: torch.Tensor, pred_E: torch.Tensor, node_mask: torch.Tensor
):
    """将无效位置（掩码外/对角线）的分布重置为合法分布，避免污染损失。"""
    bs, n, _, de = true_E.shape
    row = torch.zeros(de, device=true_E.device)
    row[0] = 1.0
    diag_mask = torch.eye(n, device=node_mask.device, dtype=torch.bool).unsqueeze(0)
    valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2) * (~diag_mask)

    true_E[~valid] = row
    pred_E[~valid] = row
    true_E = (true_E + 1e-7)
    pred_E = (pred_E + 1e-7)
    true_E = true_E / true_E.sum(dim=-1, keepdim=True)
    pred_E = pred_E / pred_E.sum(dim=-1, keepdim=True)
    return true_E, pred_E
