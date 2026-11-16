"""OneCycleLR helpers for resuming MBGen with the current dataloader size."""

from __future__ import annotations

import logging
import math

import torch


def estimate_one_cycle_total_steps(trainer) -> int:
    """Use the larger of Lightning's estimate and the configured epoch count."""
    candidates = []

    estimated = float(trainer.estimated_stepping_batches)
    if math.isfinite(estimated) and estimated > 0:
        candidates.append(math.ceil(estimated))

    batches_per_epoch = float(trainer.num_training_batches)
    max_epochs = int(trainer.max_epochs)
    accumulation = max(1, int(trainer.accumulate_grad_batches))
    if math.isfinite(batches_per_epoch) and batches_per_epoch > 0 and max_epochs > 0:
        steps_per_epoch = math.ceil(batches_per_epoch / accumulation)
        candidates.append(steps_per_epoch * max_epochs)

    if not candidates:
        raise ValueError("无法从 MBGen Trainer 配置计算 OneCycleLR 总步数")

    total_steps = max(candidates)
    max_steps = int(trainer.max_steps)
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    return max(1, total_steps)


class ResumableOneCycleLR(torch.optim.lr_scheduler.OneCycleLR):
    """Preserve progress while updating stale checkpoint step limits on resume."""

    def __init__(self, optimizer, *, total_steps: int, pct_start: float, max_lr: float):
        self._configured_total_steps = int(total_steps)
        self._configured_pct_start = float(pct_start)
        super().__init__(
            optimizer,
            max_lr=max_lr,
            total_steps=self._configured_total_steps,
            pct_start=self._configured_pct_start,
        )

    def load_state_dict(self, state_dict) -> None:
        configured_total_steps = self._configured_total_steps
        configured_pct_start = self._configured_pct_start
        checkpoint_total_steps = int(state_dict.get("total_steps", configured_total_steps))

        super().load_state_dict(state_dict)

        # Keep the checkpoint's last_epoch and current optimizer LR, while
        # extending a stale cycle to cover the current dataloader and max_epochs.
        self.total_steps = max(configured_total_steps, int(self.last_epoch) + 1)
        self._configured_total_steps = self.total_steps
        self._configured_pct_start = configured_pct_start
        if len(self._schedule_phases) == 2:
            self._schedule_phases[0]["end_step"] = float(
                configured_pct_start * self.total_steps
            ) - 1
            self._schedule_phases[1]["end_step"] = self.total_steps - 1

        if checkpoint_total_steps != self.total_steps:
            distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
            if not distributed or torch.distributed.get_rank() == 0:
                logging.getLogger(__name__).warning(
                    "MBGen 恢复 OneCycleLR：checkpoint total_steps=%d，当前训练计划=%d；"
                    "保留 last_epoch=%d 并更新调度终点。",
                    checkpoint_total_steps,
                    self.total_steps,
                    self.last_epoch,
                )
