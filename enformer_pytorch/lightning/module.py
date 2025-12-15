"""
PyTorch Lightning Module for Enformer.

This module provides LightningModule wrappers for training the Enformer model
with proper training loops, optimization, and logging.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import nn, Tensor
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
    OneCycleLR,
)

import pytorch_lightning as pl
from torchmetrics import MeanMetric

from enformer_pytorch.modeling_enformer import Enformer, poisson_loss, pearson_corr_coef
from enformer_pytorch.config_enformer import EnformerConfig, TrainingConfig
from enformer_pytorch.metrics import MeanPearsonCorrCoefPerChannel


class EnformerLightningModule(pl.LightningModule):
    """
    PyTorch Lightning Module for training the Enformer model.

    This class wraps the Enformer model and provides:
    - Automatic optimization with configurable optimizers and schedulers
    - Training, validation, and test step implementations
    - Metric logging and tracking
    - Support for gradient checkpointing and mixed precision

    Attributes:
        model: The underlying Enformer model.
        config: Model configuration.
        training_config: Training hyperparameters.
        head: Which output head to use for training.
    """

    def __init__(
        self,
        config: EnformerConfig | None = None,
        training_config: TrainingConfig | None = None,
        pretrained_name: str | None = None,
        head: str = "human",
    ) -> None:
        """
        Initialize the Enformer Lightning Module.

        Args:
            config: Model configuration. If None, uses default configuration.
            training_config: Training hyperparameters. If None, uses defaults.
            pretrained_name: HuggingFace model name to load pretrained weights.
            head: Which output head to use ('human' or 'mouse').
        """
        super().__init__()

        # Initialize configurations
        self.config = config if config is not None else EnformerConfig()
        self.training_config = (
            training_config if training_config is not None else TrainingConfig()
        )
        self.head = head

        # Save hyperparameters for checkpointing
        self.save_hyperparameters(ignore=["config", "training_config"])

        # Initialize model
        if pretrained_name is not None:
            from enformer_pytorch import from_pretrained
            self.model = from_pretrained(pretrained_name)
        else:
            self.model = Enformer(self.config)

        # Initialize metrics
        self._setup_metrics()

    def _setup_metrics(self) -> None:
        """Set up training and validation metrics."""
        # Loss metrics
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # Correlation metrics
        n_channels = self.config.output_heads.get(self.head, 5313)
        self.train_corr = MeanMetric()
        self.val_corr = MeanPearsonCorrCoefPerChannel(n_channels=n_channels)
        self.test_corr = MeanPearsonCorrCoefPerChannel(n_channels=n_channels)

    def forward(
        self,
        x: Tensor,
        target: Tensor | None = None,
        return_embeddings: bool = False,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """
        Forward pass through the model.

        Args:
            x: Input sequences of shape (batch, seq_len) or (batch, seq_len, 4).
            target: Optional target values for loss computation.
            return_embeddings: Whether to return embeddings alongside predictions.
            **kwargs: Additional arguments passed to the model.

        Returns:
            Model predictions or (predictions, embeddings) if return_embeddings=True.
        """
        return self.model(
            x,
            target=target,
            head=self.head,
            return_embeddings=return_embeddings,
            **kwargs,
        )

    def _compute_loss_and_metrics(
        self,
        batch: tuple[Tensor, Tensor] | Tensor,
        stage: Literal["train", "val", "test"],
    ) -> Tensor:
        """
        Compute loss and update metrics for a batch.

        Args:
            batch: Input batch containing (sequence, target) or just sequence.
            stage: Current stage ('train', 'val', or 'test').

        Returns:
            Computed loss value.
        """
        # Unpack batch
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            x, target = batch
        else:
            x = batch
            target = None

        # Forward pass to get predictions
        predictions = self.model(x, head=self.head)

        # Compute loss if target is provided
        if target is not None:
            loss = poisson_loss(predictions, target)
            corr = pearson_corr_coef(predictions, target)
        else:
            # If no target, return zero loss (inference mode)
            loss = torch.tensor(0.0, device=self.device)
            corr = torch.tensor(0.0, device=self.device)

        # Update metrics based on stage
        if stage == "train":
            self.train_loss.update(loss)
            self.train_corr.update(corr)
        elif stage == "val":
            self.val_loss.update(loss)
            if target is not None:
                self.val_corr.update(predictions.detach(), target)
        else:  # test
            self.test_loss.update(loss)
            if target is not None:
                self.test_corr.update(predictions.detach(), target)

        return loss

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """
        Execute a single training step.

        Args:
            batch: Input batch containing (sequence, target).
            batch_idx: Index of the current batch.

        Returns:
            Computed loss for backward pass.
        """
        loss = self._compute_loss_and_metrics(batch, "train")

        # Log metrics
        self.log(
            "train/loss",
            self.train_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "train/corr",
            self.train_corr,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        """
        Execute a single validation step.

        Args:
            batch: Input batch containing (sequence, target).
            batch_idx: Index of the current batch.
        """
        self._compute_loss_and_metrics(batch, "val")

    def on_validation_epoch_end(self) -> None:
        """Log validation metrics at the end of each epoch."""
        self.log("val/loss", self.val_loss, prog_bar=True, sync_dist=True)

        # Compute and log per-channel correlation
        val_corr = self.val_corr.compute()
        self.log("val/corr_mean", val_corr.mean(), prog_bar=True, sync_dist=True)

        # Reset metrics
        self.val_corr.reset()

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        """
        Execute a single test step.

        Args:
            batch: Input batch containing (sequence, target).
            batch_idx: Index of the current batch.
        """
        self._compute_loss_and_metrics(batch, "test")

    def on_test_epoch_end(self) -> None:
        """Log test metrics at the end of testing."""
        self.log("test/loss", self.test_loss, sync_dist=True)

        test_corr = self.test_corr.compute()
        self.log("test/corr_mean", test_corr.mean(), sync_dist=True)

        self.test_corr.reset()

    def configure_optimizers(self) -> dict[str, Any]:
        """
        Configure optimizers and learning rate schedulers.

        Returns:
            Dictionary containing optimizer and scheduler configuration.
        """
        # Select optimizer
        optimizer_cls = {
            "adam": Adam,
            "adamw": AdamW,
            "sgd": SGD,
        }.get(self.training_config.optimizer.lower(), AdamW)

        optimizer = optimizer_cls(
            self.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
        )

        # Configure scheduler
        scheduler_config = self._get_scheduler(optimizer)

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_config,
        }

    def _get_scheduler(self, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        """
        Get learning rate scheduler based on configuration.

        Args:
            optimizer: The optimizer to attach the scheduler to.

        Returns:
            Scheduler configuration dictionary.
        """
        scheduler_name = self.training_config.scheduler.lower()
        warmup_steps = self.training_config.warmup_steps
        max_steps = self.training_config.max_steps

        if scheduler_name == "linear_warmup_cosine":
            # Linear warmup followed by cosine annealing
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=max_steps - warmup_steps,
                eta_min=self.training_config.learning_rate * 0.01,
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps],
            )
        elif scheduler_name == "one_cycle":
            scheduler = OneCycleLR(
                optimizer,
                max_lr=self.training_config.learning_rate,
                total_steps=max_steps,
                pct_start=warmup_steps / max_steps,
            )
        elif scheduler_name == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=max_steps,
                eta_min=self.training_config.learning_rate * 0.01,
            )
        else:
            # Default to linear warmup + cosine
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=max_steps - warmup_steps,
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps],
            )

        return {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
        }

    def get_embeddings(self, x: Tensor) -> Tensor:
        """
        Extract embeddings from the model.

        Args:
            x: Input sequences.

        Returns:
            Embedding tensor of shape (batch, target_length, dim * 2).
        """
        return self.model(x, return_only_embeddings=True)


class EnformerFinetuneLightningModule(EnformerLightningModule):
    """
    Lightning Module for fine-tuning Enformer on new tasks.

    This module extends EnformerLightningModule with support for:
    - Freezing the base model (partially or fully)
    - Adding custom output heads
    - Different learning rates for different parts of the model

    Attributes:
        freeze_backbone: Whether to freeze the Enformer backbone.
        unfreeze_last_n_layers: Number of transformer layers to unfreeze.
        num_new_tracks: Number of new output tracks for fine-tuning.
    """

    def __init__(
        self,
        config: EnformerConfig | None = None,
        training_config: TrainingConfig | None = None,
        pretrained_name: str | None = None,
        head: str = "human",
        freeze_backbone: bool = True,
        unfreeze_last_n_layers: int = 0,
        num_new_tracks: int | None = None,
        backbone_lr_multiplier: float = 0.1,
    ) -> None:
        """
        Initialize the fine-tuning Lightning Module.

        Args:
            config: Model configuration.
            training_config: Training hyperparameters.
            pretrained_name: HuggingFace model name for pretrained weights.
            head: Which output head to use for base predictions.
            freeze_backbone: Whether to freeze the Enformer backbone.
            unfreeze_last_n_layers: Number of transformer layers to keep trainable.
            num_new_tracks: Number of new output tracks (creates new head if provided).
            backbone_lr_multiplier: Learning rate multiplier for backbone parameters.
        """
        super().__init__(config, training_config, pretrained_name, head)

        self.freeze_backbone = freeze_backbone
        self.unfreeze_last_n_layers = unfreeze_last_n_layers
        self.backbone_lr_multiplier = backbone_lr_multiplier

        # Add new output head if specified
        if num_new_tracks is not None:
            self.new_head = nn.Sequential(
                nn.Linear(self.config.dim * 2, num_new_tracks),
                nn.Softplus(),
            )
            self.num_new_tracks = num_new_tracks
        else:
            self.new_head = None
            self.num_new_tracks = None

        # Apply freezing
        self._apply_freezing()

    def _apply_freezing(self) -> None:
        """Apply freezing strategy to model parameters."""
        if self.freeze_backbone:
            # Freeze all backbone parameters
            for param in self.model.parameters():
                param.requires_grad = False

            # Unfreeze last n transformer layers if specified
            if self.unfreeze_last_n_layers > 0:
                transformer_blocks = self.model.transformer
                for block in transformer_blocks[-self.unfreeze_last_n_layers:]:
                    for param in block.parameters():
                        param.requires_grad = True

            # Always unfreeze the output heads
            for param in self.model._heads.parameters():
                param.requires_grad = True

        # Freeze batch norms to eval mode
        self._freeze_batchnorms()

    def _freeze_batchnorms(self) -> None:
        """Set all batch normalization layers to eval mode."""
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.eval()
                module.track_running_stats = False
                for param in module.parameters():
                    param.requires_grad = False

    def forward(
        self,
        x: Tensor,
        target: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Forward pass through the model with optional new head.

        Args:
            x: Input sequences.
            target: Optional target values.
            **kwargs: Additional arguments.

        Returns:
            Model predictions from the new head or original head.
        """
        if self.new_head is not None:
            # Get embeddings and apply new head
            embeddings = self.model(x, return_only_embeddings=True)
            return self.new_head(embeddings)
        else:
            return self.model(x, head=self.head, **kwargs)

    def configure_optimizers(self) -> dict[str, Any]:
        """
        Configure optimizers with different learning rates for backbone and head.

        Returns:
            Dictionary containing optimizer and scheduler configuration.
        """
        # Separate parameters into backbone and head groups
        backbone_params = []
        head_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "new_head" in name or "_heads" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        # Create parameter groups with different learning rates
        param_groups = []

        if head_params:
            param_groups.append({
                "params": head_params,
                "lr": self.training_config.learning_rate,
                "name": "head",
            })

        if backbone_params:
            param_groups.append({
                "params": backbone_params,
                "lr": self.training_config.learning_rate * self.backbone_lr_multiplier,
                "name": "backbone",
            })

        # Select optimizer
        optimizer_cls = {
            "adam": Adam,
            "adamw": AdamW,
            "sgd": SGD,
        }.get(self.training_config.optimizer.lower(), AdamW)

        optimizer = optimizer_cls(
            param_groups,
            weight_decay=self.training_config.weight_decay,
        )

        scheduler_config = self._get_scheduler(optimizer)

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_config,
        }

    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        """Ensure batch norms stay in eval mode during training."""
        self._freeze_batchnorms()
