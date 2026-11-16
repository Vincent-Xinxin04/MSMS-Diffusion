"""Keep a rolling copy of the previous completed Lightning epoch checkpoint."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from pytorch_lightning.callbacks import ModelCheckpoint


class RollingLastCheckpoint(ModelCheckpoint):
    """Save the newest checkpoint normally and retain one epoch behind it."""

    def _copy_previous_epoch(self, trainer) -> None:
        if not trainer.is_global_zero:
            return

        checkpoint_root = Path.cwd() / "checkpoints"
        backup_path = checkpoint_root / "previous_epoch.ckpt"
        selected_resume = os.environ.get("MBGEN_SELECTED_RESUME_CHECKPOINT")
        if selected_resume and not getattr(self, "_initial_resume_snapshotted", False):
            source = Path(selected_resume)
            self._initial_resume_snapshotted = True
        else:
            candidates = [
                path for path in checkpoint_root.glob("*/last*.ckpt")
                if path.is_file() and path.stat().st_size > 0
            ]
            source = max(candidates, key=lambda path: path.stat().st_mtime_ns) if candidates else None

        if source is None or not source.is_file() or source.resolve() == backup_path.resolve():
            return

        backup_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = backup_path.with_name(f".{backup_path.name}.{os.getpid()}.tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, backup_path)

    def _save_checkpoint(self, trainer, filepath: str) -> None:
        # ModelCheckpoint calls this at the end of the epoch, immediately before
        # updating its current last checkpoint. The old file is therefore the
        # last fully completed epoch and can be selected for an intentional replay.
        self._copy_previous_epoch(trainer)
        super()._save_checkpoint(trainer, filepath)
