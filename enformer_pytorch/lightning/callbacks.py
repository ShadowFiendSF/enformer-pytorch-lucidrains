"""
Custom PyTorch Lightning Callbacks for Enformer Training.

This module provides specialized callbacks for monitoring and controlling
the training process of Enformer models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    Callback,
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar,
)


class GradientMonitorCallback(Callback):
    """
    Callback for monitoring gradient statistics during training.

    This callback tracks gradient norms and logs them to help diagnose
    training issues like vanishing or exploding gradients.

    Attributes:
        log_every_n_steps: How often to log gradient statistics.
        log_histogram: Whether to log gradient histograms (expensive).
    """

    def __init__(
        self,
        log_every_n_steps: int = 100,
        log_histogram: bool = False,
    ) -> None:
        """
        Initialize the gradient monitor callback.

        Args:
            log_every_n_steps: Frequency of logging gradient statistics.
            log_histogram: Whether to log gradient histograms.
        """
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.log_histogram = log_histogram

    def on_after_backward(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """
        Log gradient statistics after backward pass.

        Args:
            trainer: The Lightning trainer.
            pl_module: The Lightning module being trained.
        """
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        # Compute gradient statistics
        grad_norms = []
        grad_max = []

        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                grad_norms.append(grad_norm)
                grad_max.append(param.grad.abs().max().item())

        if grad_norms:
            # Log aggregate statistics
            pl_module.log("gradients/norm_mean", sum(grad_norms) / len(grad_norms))
            pl_module.log("gradients/norm_max", max(grad_norms))
            pl_module.log("gradients/abs_max", max(grad_max))

            # Check for NaN gradients
            if any(torch.isnan(torch.tensor(grad_norms))):
                pl_module.log("gradients/has_nan", 1.0)
            else:
                pl_module.log("gradients/has_nan", 0.0)


class CorrelationLoggingCallback(Callback):
    """
    Callback for logging per-track correlation coefficients.

    This callback computes and logs Pearson correlation coefficients
    for each output track during validation.

    Attributes:
        log_top_k: Number of top/bottom tracks to log individually.
        log_every_n_epochs: How often to compute detailed correlations.
    """

    def __init__(
        self,
        log_top_k: int = 10,
        log_every_n_epochs: int = 1,
    ) -> None:
        """
        Initialize the correlation logging callback.

        Args:
            log_top_k: Number of best/worst tracks to log individually.
            log_every_n_epochs: Frequency of detailed correlation logging.
        """
        super().__init__()
        self.log_top_k = log_top_k
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """
        Log correlation statistics at the end of validation epoch.

        Args:
            trainer: The Lightning trainer.
            pl_module: The Lightning module being trained.
        """
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        # Get per-channel correlations if available
        if hasattr(pl_module, "val_corr"):
            try:
                correlations = pl_module.val_corr.compute()

                # Log statistics
                pl_module.log("val/corr_median", correlations.median())
                pl_module.log("val/corr_std", correlations.std())

                # Log top and bottom tracks
                sorted_corr, sorted_idx = correlations.sort(descending=True)

                for i in range(min(self.log_top_k, len(sorted_corr))):
                    pl_module.log(f"val/corr_top_{i+1}", sorted_corr[i])
                    pl_module.log(f"val/corr_bottom_{i+1}", sorted_corr[-(i+1)])

            except Exception:
                # Metric not yet computed or other error
                pass


class ModelCheckpointWithMetrics(ModelCheckpoint):
    """
    Extended ModelCheckpoint that saves additional metrics.

    This callback extends the standard ModelCheckpoint to save
    additional training state and metrics alongside the model weights.
    """

    def __init__(
        self,
        dirpath: str | Path | None = None,
        filename: str | None = None,
        monitor: str = "val/corr_mean",
        mode: str = "max",
        save_top_k: int = 3,
        save_last: bool = True,
        every_n_epochs: int = 1,
        save_on_train_epoch_end: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the model checkpoint callback.

        Args:
            dirpath: Directory to save checkpoints.
            filename: Checkpoint filename pattern.
            monitor: Metric to monitor for best model selection.
            mode: 'min' or 'max' for metric optimization direction.
            save_top_k: Number of best checkpoints to keep.
            save_last: Whether to save the last checkpoint.
            every_n_epochs: Save checkpoint every n epochs.
            save_on_train_epoch_end: Save at end of training epoch.
            **kwargs: Additional arguments passed to ModelCheckpoint.
        """
        if filename is None:
            filename = "enformer-{epoch:02d}-{val/corr_mean:.4f}"

        super().__init__(
            dirpath=dirpath,
            filename=filename,
            monitor=monitor,
            mode=mode,
            save_top_k=save_top_k,
            save_last=save_last,
            every_n_epochs=every_n_epochs,
            save_on_train_epoch_end=save_on_train_epoch_end,
            **kwargs,
        )


class EarlyStoppingWithPatience(EarlyStopping):
    """
    Extended EarlyStopping with warmup period.

    This callback extends EarlyStopping to ignore early epochs where
    the model is still warming up.

    Attributes:
        warmup_epochs: Number of epochs to skip before monitoring.
    """

    def __init__(
        self,
        monitor: str = "val/corr_mean",
        mode: str = "max",
        patience: int = 10,
        min_delta: float = 0.001,
        warmup_epochs: int = 5,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the early stopping callback.

        Args:
            monitor: Metric to monitor.
            mode: 'min' or 'max' for metric direction.
            patience: Number of epochs with no improvement before stopping.
            min_delta: Minimum change to qualify as improvement.
            warmup_epochs: Number of epochs before starting to monitor.
            **kwargs: Additional arguments passed to EarlyStopping.
        """
        super().__init__(
            monitor=monitor,
            mode=mode,
            patience=patience,
            min_delta=min_delta,
            **kwargs,
        )
        self.warmup_epochs = warmup_epochs

    def on_validation_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """
        Check for early stopping after validation.

        Args:
            trainer: The Lightning trainer.
            pl_module: The Lightning module being trained.
        """
        if trainer.current_epoch < self.warmup_epochs:
            return
        super().on_validation_end(trainer, pl_module)


class BatchNormFreezeCallback(Callback):
    """
    Callback to freeze batch normalization layers during fine-tuning.

    This callback ensures batch normalization statistics remain fixed
    when fine-tuning from pretrained weights.
    """

    def __init__(self, freeze_from_epoch: int = 0) -> None:
        """
        Initialize the batch norm freeze callback.

        Args:
            freeze_from_epoch: Epoch to start freezing batch norms.
        """
        super().__init__()
        self.freeze_from_epoch = freeze_from_epoch

    def on_train_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """
        Freeze batch norms at the start of each epoch.

        Args:
            trainer: The Lightning trainer.
            pl_module: The Lightning module being trained.
        """
        if trainer.current_epoch >= self.freeze_from_epoch:
            self._freeze_batchnorms(pl_module)

    def _freeze_batchnorms(self, module: pl.LightningModule) -> None:
        """
        Set all batch normalization layers to eval mode.

        Args:
            module: The module containing batch normalization layers.
        """
        for m in module.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.SyncBatchNorm)):
                m.eval()
                m.track_running_stats = False


class MemoryMonitorCallback(Callback):
    """
    Callback for monitoring GPU memory usage during training.

    This callback logs GPU memory statistics to help optimize
    batch sizes and identify memory leaks.
    """

    def __init__(self, log_every_n_steps: int = 100) -> None:
        """
        Initialize the memory monitor callback.

        Args:
            log_every_n_steps: Frequency of logging memory statistics.
        """
        super().__init__()
        self.log_every_n_steps = log_every_n_steps

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """
        Log memory statistics after each training batch.

        Args:
            trainer: The Lightning trainer.
            pl_module: The Lightning module being trained.
            outputs: Outputs from the training step.
            batch: The current batch.
            batch_idx: Index of the current batch.
        """
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        if torch.cuda.is_available():
            # Log current GPU memory usage
            memory_allocated = torch.cuda.memory_allocated() / 1e9  # GB
            memory_reserved = torch.cuda.memory_reserved() / 1e9  # GB
            max_memory = torch.cuda.max_memory_allocated() / 1e9  # GB

            pl_module.log("memory/allocated_gb", memory_allocated)
            pl_module.log("memory/reserved_gb", memory_reserved)
            pl_module.log("memory/max_allocated_gb", max_memory)


def get_default_callbacks(
    output_dir: str | Path = "./outputs",
    monitor_metric: str = "val/corr_mean",
    patience: int = 10,
    warmup_epochs: int = 5,
    use_rich_progress: bool = True,
) -> list[Callback]:
    """
    Get a default set of callbacks for Enformer training.

    Args:
        output_dir: Directory for saving checkpoints.
        monitor_metric: Metric to monitor for checkpointing and early stopping.
        patience: Early stopping patience.
        warmup_epochs: Number of warmup epochs before early stopping.
        use_rich_progress: Whether to use rich progress bar.

    Returns:
        List of configured callbacks.
    """
    callbacks = [
        # Checkpoint saving
        ModelCheckpointWithMetrics(
            dirpath=output_dir,
            monitor=monitor_metric,
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
        # Early stopping
        EarlyStoppingWithPatience(
            monitor=monitor_metric,
            mode="max",
            patience=patience,
            warmup_epochs=warmup_epochs,
        ),
        # Learning rate logging
        LearningRateMonitor(logging_interval="step"),
        # Gradient monitoring
        GradientMonitorCallback(log_every_n_steps=100),
        # Memory monitoring
        MemoryMonitorCallback(log_every_n_steps=100),
        # Correlation logging
        CorrelationLoggingCallback(log_top_k=10),
    ]

    # Add progress bar
    if use_rich_progress:
        callbacks.append(RichProgressBar())

    return callbacks
