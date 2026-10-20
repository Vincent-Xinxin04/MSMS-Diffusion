"""FEG-Diff 端到端联合训练入口。

用法：
    python -m src.train --config configs/config.yaml

训练目标联合优化去噪骨干 θ 与证据估计器 φ：
    L_total = L_diff + α1·L_comem + α2·L_bond + α3·L_bound
"""
from __future__ import annotations

import argparse
import math
import os

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.abstract_dataset import compute_edge_marginals
from src.datasets.fegdif_dataset import FEGDiffDataset
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.utils import get_device, load_config, save_checkpoint, set_seed

EPS = 1e-8


def pair_mask(node_mask: torch.Tensor) -> torch.Tensor:
    """无序有效原子对掩码 (bs, n, n)（上三角）。"""
    bs, n = node_mask.shape
    valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    triu = torch.triu(torch.ones(n, n, device=node_mask.device), diagonal=1).bool()
    return valid * triu.unsqueeze(0)


def binary_cross_entropy(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * torch.log(pred + EPS) + (1 - target) * torch.log(1 - pred + EPS))


def random_permutation_matrix(bs: int, n: int, device) -> torch.Tensor:
    """生成批次随机置换矩阵 P (bs, n, n)。"""
    perm = torch.stack([torch.randperm(n, device=device) for _ in range(bs)])
    return F.one_hot(perm, num_classes=n).float()


def apply_permutation(batch: dict, P: torch.Tensor) -> dict:
    """对 X、A、node_mask、M*、B*、A^(F_k) 执行同步节点置换增强。"""
    X = torch.bmm(P, batch["X"])
    A = torch.einsum("bij,bjkd->bikd", P, batch["A"])
    A = torch.einsum("blk,bikd->bild", P, A)
    node_mask = torch.bmm(P, batch["node_mask"].float().unsqueeze(-1)).squeeze(-1).bool()

    M_co = torch.einsum("blj,bkij->bkil", P, batch["M_co"])
    M_co = torch.einsum("bpi,bkil->bkpl", P, M_co)
    B_cleave = torch.einsum("blj,bkij->bkil", P, batch["B_cleave"])
    B_cleave = torch.einsum("bpi,bkil->bkpl", P, B_cleave)
    A_frag = torch.einsum("blj,bkijd->bkild", P, batch["A_frag"])
    A_frag = torch.einsum("bpi,bkild->bkpld", P, A_frag)

    batch = dict(batch)
    batch.update(X=X, A=A, node_mask=node_mask, M_co=M_co, B_cleave=B_cleave, A_frag=A_frag)
    return batch


def compute_losses(out: dict, batch: dict, cfg) -> tuple[torch.Tensor, dict[str, float]]:
    """计算联合损失。"""
    bs, _, _ = batch["X"].shape
    p_mask = pair_mask(batch["node_mask"])  # (bs,n,n)
    A0 = batch["A"]
    M_valid = batch["M_valid"]  # (bs,K)

    ev = out["evidence"]
    m_hat, b_hat, c_hat = ev["m"], ev["b"], ev["c"]
    M_co = batch["M_co"]
    B_cleave = batch["B_cleave"]
    A_frag = batch["A_frag"]

    # 1) 引导扩散损失
    nll = -(A0 * torch.log(out["guided_probs"] + EPS)).sum(-1)  # (bs,n,n)
    L_diff = (nll * p_mask).sum() / p_mask.sum().clamp(min=1)

    # 2) 成对共属 BCE
    bce_m = binary_cross_entropy(m_hat, M_co)
    mask_m = M_valid.view(bs, -1, 1, 1) * p_mask.unsqueeze(1)
    L_comem = (bce_m * mask_m).sum() / mask_m.sum().clamp(min=1)

    # 3) 碎片内部键 CE（仅对 M*_{k,ij}=1 的原子对）
    ce_b = -(A_frag * torch.log(b_hat + EPS)).sum(-1)
    mask_b = M_valid.view(bs, -1, 1, 1) * M_co * p_mask.unsqueeze(1)
    L_bond = (ce_b * mask_b).sum() / mask_b.sum().clamp(min=1)

    # 4) 边界断裂 BCE
    bce_c = binary_cross_entropy(c_hat, B_cleave)
    mask_c = M_valid.view(bs, -1, 1, 1) * p_mask.unsqueeze(1)
    L_bound = (bce_c * mask_c).sum() / mask_c.sum().clamp(min=1)

    total = (
        L_diff
        + float(cfg.model.loss_alpha1) * L_comem
        + float(cfg.model.loss_alpha2) * L_bond
        + float(cfg.model.loss_alpha3) * L_bound
    )
    losses = {
        "L_diff": L_diff.item(),
        "L_comem": L_comem.item(),
        "L_bond": L_bond.item(),
        "L_bound": L_bound.item(),
        "L_total": total.item(),
    }
    return total, losses


def run_epoch(
    model,
    loader,
    schedule,
    transition,
    optimizer,
    device,
    cfg,
    training: bool,
):
    """执行一个 epoch，返回平均损失字典。"""
    model.train(training)
    agg = {}
    pbar = tqdm(loader, desc="train" if training else "val", leave=False)
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}

        if training:
            bs, n, _ = batch["X"].shape
            P = random_permutation_matrix(bs, n, device)
            batch = apply_permutation(batch, P)

        bs = batch["X"].shape[0]
        T = int(cfg.model.timesteps)
        t_int = torch.randint(1, T + 1, (bs,), device=device)  # 离散步 t ∈ [1, T]
        t = t_int.float() / T  # 归一化时间，供模型 PE/λ 使用
        alpha_bar_t = schedule.get_alpha_bar_int(t_int)
        E_t = apply_noise(batch["A"], alpha_bar_t, transition, batch["node_mask"])

        out = model(
            X=batch["X"],
            E=E_t,
            S=batch["S"],
            peak_mask=batch["peak_mask"],
            node_mask=batch["node_mask"],
            t=t,
            M_valid=batch["M_valid"],
        )

        loss, losses = compute_losses(out, batch, cfg)

        if training:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        for k, v in losses.items():
            agg[k] = agg.get(k, 0.0) + v
        pbar.set_postfix({"L_total": f"{loss.item():.3f}"})

    return {k: v / max(1, len(loader)) for k, v in agg.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data-path", type=str, default=None, help="覆盖数据集目录")
    parser.add_argument("--resume", type=str, default=None, help="检查点路径")
    args = parser.parse_args()

    config_dir = os.path.dirname(args.config) or "configs"
    config_name = os.path.basename(args.config)
    cfg = load_config(config_dir, config_name)

    if args.data_path:
        cfg.dataset.data_path = args.data_path
    if cfg.dataset.data_path is None:
        raise ValueError("请通过 --data-path 或 configs/dataset/fegdif.yaml 指定 data_path")

    set_seed(int(cfg.general.seed))
    device = get_device(str(cfg.general.device))

    # 数据
    train_ds = FEGDiffDataset.from_pickle(os.path.join(cfg.dataset.data_path, "train.pkl"))
    val_ds = FEGDiffDataset.from_pickle(os.path.join(cfg.dataset.data_path, "val.pkl"))
    train_loader = DataLoader(
        train_ds, batch_size=int(cfg.train.batch_size), shuffle=True,
        num_workers=int(cfg.train.num_workers), collate_fn=FEGDiffDataset.collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg.train.batch_size), shuffle=False,
        num_workers=int(cfg.train.num_workers), collate_fn=FEGDiffDataset.collate_fn,
    )

    # 经验边缘分布 m
    e_marginals = compute_edge_marginals(
        [s["A"] for s in train_ds.samples], int(cfg.dataset.num_bond_types)
    )
    print("键类别经验边缘分布 m:", e_marginals.tolist())

    # 扩散组件
    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), e_marginals
    )

    # 模型
    model = FEGDiffModel(cfg, e_marginals, device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.train.lr))

    start_epoch = 0
    if args.resume:
        from src.utils import load_checkpoint

        start_epoch = load_checkpoint(model, args.resume, optimizer) or 0

    os.makedirs(cfg.general.outdir, exist_ok=True)
    num_epochs = int(cfg.train.num_epochs)

    for epoch in range(start_epoch, num_epochs):
        train_losses = run_epoch(model, train_loader, schedule, transition, optimizer, device, cfg, training=True)
        val_losses = run_epoch(model, val_loader, schedule, transition, optimizer, device, cfg, training=False)

        log = {f"train/{k}": v for k, v in train_losses.items()}
        log.update({f"val/{k}": v for k, v in val_losses.items()})
        log_str = "  ".join(f"{k}={v:.4f}" for k, v in log.items())
        print(f"[epoch {epoch+1}/{num_epochs}] {log_str}")

        if (epoch + 1) % int(cfg.train.save_interval) == 0 or epoch == num_epochs - 1:
            ckpt = os.path.join(cfg.general.outdir, f"checkpoint_epoch{epoch+1}.pt")
            save_checkpoint(model, ckpt, optimizer, epoch + 1)
            print(f"已保存检查点: {ckpt}")


if __name__ == "__main__":
    main()
