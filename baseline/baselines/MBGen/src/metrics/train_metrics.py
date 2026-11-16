import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from torchmetrics import MeanSquaredError
import wandb
from src.metrics.abstract_metrics import CrossEntropyMetric 


def distributed_finite_batch_guard(
    module,
    loss,
    *,
    batch_idx,
    sample_ids,
    named_tensors,
    probability_targets=(),
):
    """Keep one non-finite DDP batch from crashing a CUDA BCE metric or hanging peers."""
    checks = {
        name: torch.isfinite(value.detach()).all()
        for name, value in named_tensors.items()
        if torch.is_tensor(value)
    }
    for name, value in probability_targets:
        target = value.detach()
        checks[name] = ((target >= 0) & (target <= 1)).all()
    if not checks:
        return loss, True

    local_flags = torch.stack(list(checks.values()))
    local_valid = local_flags.all().to(dtype=torch.int32)
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    world_size = torch.distributed.get_world_size() if distributed else 1
    valid_count = local_valid.clone()
    if distributed:
        torch.distributed.all_reduce(valid_count, op=torch.distributed.ReduceOp.SUM)
    valid_count_value = int(valid_count.item())
    if valid_count_value == world_size:
        return loss, True

    # Check parameters only on the exceptional path. Non-finite parameters are
    # not recoverable by skipping a data batch, so fail together on all ranks.
    bad_parameters = [
        name for name, parameter in module.named_parameters()
        if parameter.requires_grad
        and not bool(torch.isfinite(parameter.detach()).all().item())
    ]
    parameter_flag = torch.tensor(
        0 if bad_parameters else 1, dtype=torch.int32, device=loss.device
    )
    if distributed:
        torch.distributed.all_reduce(parameter_flag, op=torch.distributed.ReduceOp.MIN)
    if int(parameter_flag.item()) == 0:
        rank = torch.distributed.get_rank() if distributed else 0
        raise FloatingPointError(
            "MBGen 检测到模型参数包含 NaN/Inf，已在 DDP 梯度同步前终止；"
            f"rank={rank}, epoch={getattr(module, 'current_epoch', '?')}, "
            f"batch={batch_idx}, 非有限参数={bad_parameters[:8]}。"
        )

    local_valid_value = bool(local_valid.item())
    rank = torch.distributed.get_rank() if distributed else 0
    if not local_valid_value:
        bad_checks = [
            name for name, flag in zip(checks, local_flags)
            if not bool(flag.item())
        ]
        if torch.is_tensor(sample_ids):
            sample_ids = sample_ids.detach().cpu().reshape(-1).tolist()
        logging.warning(
            "跳过含非有限值/越界标签的 MBGen batch：rank=%s epoch=%s batch=%s "
            "sample_idx=%r bad_fields=%s；有效 rank=%d/%d",
            rank,
            getattr(module, "current_epoch", "?"),
            batch_idx,
            sample_ids,
            bad_checks,
            valid_count_value,
            world_size,
        )

    if valid_count_value == 0:
        # Every rank takes the same branch, so Lightning can skip backward and
        # the optimizer step entirely for this globally invalid batch.
        return None, False

    if not local_valid_value:
        zero_terms = [
            parameter.reshape(-1)[0] * 0.0
            for parameter in module.parameters()
            if parameter.requires_grad and parameter.numel()
        ]
        if not zero_terms:
            raise RuntimeError("MBGen 无可训练参数，无法为无效 DDP batch 构造零损失")
        return torch.stack(zero_terms).sum(), False

    # DDP averages gradients across ranks. Reweight valid ranks so their
    # effective gradient remains the mean over valid samples only.
    return loss * (world_size / valid_count_value), True

class TrainLossDiscrete(nn.Module):
    """ Train with Cross entropy"""
    def __init__(self, lambda_train):
        super().__init__()
        self.node_loss = CrossEntropyMetric()
        self.edge_loss = CrossEntropyMetric()
        self.y_loss = CrossEntropyMetric()
        self.lambda_train = lambda_train

    def forward(self, masked_pred_X, masked_pred_E, pred_y, true_X, true_E, true_y,
                log: bool, update_metrics: bool = True):
        """ Compute train metrics
        masked_pred_X : tensor -- (bs, n, dx)
        masked_pred_E : tensor -- (bs, n, n, de)
        pred_y : tensor -- (bs, )
        true_X : tensor -- (bs, n, dx)
        true_E : tensor -- (bs, n, n, de)
        true_y : tensor -- (bs, )
        log : boolean. """
        true_X = torch.reshape(true_X, (-1, true_X.size(-1)))  # (bs * n, dx)
        true_E = torch.reshape(true_E, (-1, true_E.size(-1)))  # (bs * n * n, de)
        masked_pred_X = torch.reshape(masked_pred_X, (-1, masked_pred_X.size(-1)))  # (bs * n, dx)
        masked_pred_E = torch.reshape(masked_pred_E, (-1, masked_pred_E.size(-1)))   # (bs * n * n, de)

        # Remove masked rows
        mask_X = (true_X != 0.).any(dim=-1)
        mask_E = (true_E != 0.).any(dim=-1)

        flat_true_X = true_X[mask_X, :]
        flat_pred_X = masked_pred_X[mask_X, :]

        flat_true_E = true_E[mask_E, :]
        flat_pred_E = masked_pred_E[mask_E, :]

        loss_X = F.cross_entropy(flat_pred_X, flat_true_X.argmax(dim=-1)) if flat_true_X.numel() > 0 else flat_pred_X.sum() * 0.0
        loss_E = F.cross_entropy(flat_pred_E, flat_true_E.argmax(dim=-1)) if flat_true_E.numel() > 0 else flat_pred_E.sum() * 0.0
        loss_y = F.cross_entropy(pred_y, true_y.argmax(dim=-1)) if true_y.numel() > 0 else pred_y.sum() * 0.0

        if update_metrics:
            self.update_metrics(masked_pred_X, masked_pred_E, pred_y, true_X, true_E, true_y)

        if log:
            to_log = {"train_loss/batch_CE": (loss_X + loss_E + loss_y).detach(),
                      "train_loss/X_CE": self.node_loss.compute() if true_X.numel() > 0 else -1,
                      "train_loss/E_CE": self.edge_loss.compute() if true_E.numel() > 0 else -1,
                      "train_loss/y_CE": self.y_loss.compute() if true_y.numel() > 0 else -1}
            if wandb.run:
                wandb.log(to_log, commit=True)

            self.reset()
            
        return self.lambda_train[0] * loss_X + self.lambda_train[1] * loss_E + self.lambda_train[2] * loss_y

    def update_metrics(self, masked_pred_X, masked_pred_E, pred_y, true_X, true_E, true_y):
        true_X = torch.reshape(true_X, (-1, true_X.size(-1)))
        true_E = torch.reshape(true_E, (-1, true_E.size(-1)))
        masked_pred_X = torch.reshape(masked_pred_X, (-1, masked_pred_X.size(-1)))
        masked_pred_E = torch.reshape(masked_pred_E, (-1, masked_pred_E.size(-1)))
        mask_X = (true_X != 0.).any(dim=-1)
        mask_E = (true_E != 0.).any(dim=-1)
        flat_true_X = true_X[mask_X, :]
        flat_pred_X = masked_pred_X[mask_X, :]
        flat_true_E = true_E[mask_E, :]
        flat_pred_E = masked_pred_E[mask_E, :]
        if flat_true_X.numel() > 0:
            self.node_loss.update(flat_pred_X, flat_true_X)
        if flat_true_E.numel() > 0:
            self.edge_loss.update(flat_pred_E, flat_true_E)
        if true_y.numel() > 0:
            self.y_loss.update(pred_y, true_y)

    def reset(self):
        for metric in [self.node_loss, self.edge_loss, self.y_loss]:
            metric.reset()

    def log_epoch_metrics(self):
        epoch_node_loss = self.node_loss.compute() if self.node_loss.total_samples > 0 else -1
        epoch_edge_loss = self.edge_loss.compute() if self.edge_loss.total_samples > 0 else -1
        epoch_y_loss = self.y_loss.compute() if self.y_loss.total_samples > 0 else -1

        to_log = {"train_epoch/x_CE": epoch_node_loss,
                  "train_epoch/E_CE": epoch_edge_loss,
                  "train_epoch/y_CE": epoch_y_loss}
        if wandb.run:
            wandb.log(to_log, commit=False)

        return to_log


