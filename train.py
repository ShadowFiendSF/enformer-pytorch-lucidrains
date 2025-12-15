#!/usr/bin/env python3
"""
Enformer Training Script with PyTorch Lightning.

This script provides a command-line interface for training and fine-tuning
Enformer models using PyTorch Lightning.

Usage:
    python train.py --config config.yaml
    python train.py --bed_file data/train.bed --fasta_file data/genome.fa
    python train.py --pretrained EleutherAI/enformer-official-rough --finetune
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Enformer model with PyTorch Lightning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--bed_file",
        type=str,
        default=None,
        help="Path to BED file with genomic intervals",
    )
    data_group.add_argument(
        "--fasta_file",
        type=str,
        default=None,
        help="Path to FASTA file with genomic sequences",
    )
    data_group.add_argument(
        "--val_bed_file",
        type=str,
        default=None,
        help="Optional separate BED file for validation",
    )
    data_group.add_argument(
        "--test_bed_file",
        type=str,
        default=None,
        help="Optional separate BED file for testing",
    )
    data_group.add_argument(
        "--context_length",
        type=int,
        default=196_608,
        help="Input sequence context length",
    )
    data_group.add_argument(
        "--no_shift_aug",
        action="store_true",
        help="Disable shift augmentation",
    )
    data_group.add_argument(
        "--no_rc_aug",
        action="store_true",
        help="Disable reverse complement augmentation",
    )
    data_group.add_argument(
        "--train_val_split",
        type=float,
        default=0.9,
        help="Train/validation split ratio",
    )

    # Model arguments
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="HuggingFace model name for pretrained weights",
    )
    model_group.add_argument(
        "--dim",
        type=int,
        default=1536,
        help="Hidden dimension size",
    )
    model_group.add_argument(
        "--depth",
        type=int,
        default=11,
        help="Number of transformer blocks",
    )
    model_group.add_argument(
        "--heads",
        type=int,
        default=8,
        help="Number of attention heads",
    )
    model_group.add_argument(
        "--target_length",
        type=int,
        default=896,
        help="Output target sequence length",
    )
    model_group.add_argument(
        "--head",
        type=str,
        default="human",
        choices=["human", "mouse"],
        help="Which output head to use",
    )
    model_group.add_argument(
        "--use_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for memory efficiency",
    )

    # Training arguments
    train_group = parser.add_argument_group("Training")
    train_group.add_argument(
        "--learning_rate",
        type=float,
        default=5e-4,
        help="Learning rate",
    )
    train_group.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay",
    )
    train_group.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size per device",
    )
    train_group.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="Number of batches to accumulate gradients",
    )
    train_group.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs",
    )
    train_group.add_argument(
        "--max_steps",
        type=int,
        default=-1,
        help="Maximum number of training steps (-1 for no limit)",
    )
    train_group.add_argument(
        "--warmup_steps",
        type=int,
        default=5000,
        help="Number of warmup steps for learning rate scheduler",
    )
    train_group.add_argument(
        "--gradient_clip_val",
        type=float,
        default=0.2,
        help="Gradient clipping value",
    )
    train_group.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adam", "adamw", "sgd"],
        help="Optimizer type",
    )
    train_group.add_argument(
        "--scheduler",
        type=str,
        default="linear_warmup_cosine",
        choices=["linear_warmup_cosine", "cosine", "one_cycle"],
        help="Learning rate scheduler",
    )
    train_group.add_argument(
        "--precision",
        type=str,
        default="32",
        choices=["32", "16-mixed", "bf16-mixed"],
        help="Training precision",
    )

    # Fine-tuning arguments
    finetune_group = parser.add_argument_group("Fine-tuning")
    finetune_group.add_argument(
        "--finetune",
        action="store_true",
        help="Enable fine-tuning mode",
    )
    finetune_group.add_argument(
        "--freeze_backbone",
        action="store_true",
        help="Freeze the Enformer backbone during fine-tuning",
    )
    finetune_group.add_argument(
        "--unfreeze_last_n_layers",
        type=int,
        default=0,
        help="Number of transformer layers to unfreeze",
    )
    finetune_group.add_argument(
        "--backbone_lr_multiplier",
        type=float,
        default=0.1,
        help="Learning rate multiplier for backbone parameters",
    )
    finetune_group.add_argument(
        "--num_new_tracks",
        type=int,
        default=None,
        help="Number of new output tracks (creates new head)",
    )

    # Hardware arguments
    hw_group = parser.add_argument_group("Hardware")
    hw_group.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Number of GPUs to use",
    )
    hw_group.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    hw_group.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu", "tpu"],
        help="Accelerator type",
    )

    # Logging arguments
    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Output directory for checkpoints and logs",
    )
    log_group.add_argument(
        "--experiment_name",
        type=str,
        default="enformer",
        help="Experiment name for logging",
    )
    log_group.add_argument(
        "--use_wandb",
        action="store_true",
        help="Use Weights & Biases for logging",
    )
    log_group.add_argument(
        "--wandb_project",
        type=str,
        default="enformer",
        help="W&B project name",
    )
    log_group.add_argument(
        "--log_every_n_steps",
        type=int,
        default=50,
        help="Logging frequency",
    )

    # Other arguments
    other_group = parser.add_argument_group("Other")
    other_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    other_group.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    other_group.add_argument(
        "--val_check_interval",
        type=float,
        default=1.0,
        help="Validation check interval (float for fraction of epoch, int for steps)",
    )
    other_group.add_argument(
        "--early_stopping_patience",
        type=int,
        default=10,
        help="Early stopping patience (epochs)",
    )
    other_group.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    other_group.add_argument(
        "--test_only",
        action="store_true",
        help="Run testing only (no training)",
    )
    other_group.add_argument(
        "--dummy_data",
        action="store_true",
        help="Use dummy data for testing the pipeline",
    )

    return parser.parse_args()


def load_config_file(config_path: str) -> dict[str, Any]:
    """Load configuration from YAML file."""
    import yaml

    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    pl.seed_everything(seed, workers=True)


def create_data_module(args: argparse.Namespace) -> pl.LightningDataModule:
    """Create the data module based on arguments."""
    from enformer_pytorch.lightning.data_module import EnformerDataModule

    shift_augs = None if args.no_shift_aug else (-2, 2)

    return EnformerDataModule(
        bed_file=args.bed_file,
        fasta_file=args.fasta_file,
        val_bed_file=args.val_bed_file,
        test_bed_file=args.test_bed_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        context_length=args.context_length,
        shift_augs=shift_augs,
        rc_aug=not args.no_rc_aug,
        train_val_split=args.train_val_split,
        seed=args.seed,
    )


def create_model(args: argparse.Namespace) -> pl.LightningModule:
    """Create the model based on arguments."""
    from enformer_pytorch.config_enformer import EnformerConfig, TrainingConfig
    from enformer_pytorch.lightning.module import (
        EnformerLightningModule,
        EnformerFinetuneLightningModule,
    )

    # Create model configuration
    model_config = EnformerConfig(
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        target_length=args.target_length,
        use_checkpointing=args.use_checkpointing,
    )

    # Create training configuration
    max_steps = args.max_steps if args.max_steps > 0 else 100000
    training_config = TrainingConfig(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_steps=max_steps,
        batch_size=args.batch_size,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        precision=args.precision,
        head=args.head,
    )

    # Create model
    if args.finetune:
        model = EnformerFinetuneLightningModule(
            config=model_config,
            training_config=training_config,
            pretrained_name=args.pretrained,
            head=args.head,
            freeze_backbone=args.freeze_backbone,
            unfreeze_last_n_layers=args.unfreeze_last_n_layers,
            num_new_tracks=args.num_new_tracks,
            backbone_lr_multiplier=args.backbone_lr_multiplier,
        )
    else:
        model = EnformerLightningModule(
            config=model_config,
            training_config=training_config,
            pretrained_name=args.pretrained,
            head=args.head,
        )

    return model


def create_callbacks(args: argparse.Namespace) -> list[pl.Callback]:
    """Create training callbacks."""
    from enformer_pytorch.lightning.callbacks import (
        get_default_callbacks,
        BatchNormFreezeCallback,
    )

    callbacks = get_default_callbacks(
        output_dir=args.output_dir,
        monitor_metric="val/corr_mean",
        patience=args.early_stopping_patience,
        warmup_epochs=5,
        use_rich_progress=True,
    )

    # Add batch norm freeze callback for fine-tuning
    if args.finetune:
        callbacks.append(BatchNormFreezeCallback(freeze_from_epoch=0))

    return callbacks


def create_loggers(args: argparse.Namespace) -> list[pl.loggers.Logger]:
    """Create logging instances."""
    loggers = []

    # TensorBoard logger (always enabled)
    tb_logger = TensorBoardLogger(
        save_dir=args.output_dir,
        name=args.experiment_name,
    )
    loggers.append(tb_logger)

    # Weights & Biases logger (optional)
    if args.use_wandb:
        try:
            wandb_logger = WandbLogger(
                project=args.wandb_project,
                name=args.experiment_name,
                save_dir=args.output_dir,
            )
            loggers.append(wandb_logger)
        except ImportError:
            logger.warning("wandb not installed, skipping W&B logging")

    return loggers


def create_trainer(
    args: argparse.Namespace,
    callbacks: list[pl.Callback],
    loggers: list[pl.loggers.Logger],
) -> pl.Trainer:
    """Create the PyTorch Lightning trainer."""
    # Determine strategy
    if args.devices > 1:
        strategy = DDPStrategy(find_unused_parameters=False)
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        strategy=strategy,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        precision=args.precision,
        callbacks=callbacks,
        logger=loggers,
        log_every_n_steps=args.log_every_n_steps,
        val_check_interval=args.val_check_interval,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        deterministic=False,  # Set to True for full reproducibility (slower)
        default_root_dir=args.output_dir,
    )

    return trainer


def main() -> int:
    """Main training function."""
    args = parse_args()

    # Load config file if provided
    if args.config is not None:
        config = load_config_file(args.config)
        # Override args with config values
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)

    # Setup
    setup_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Enformer Training with PyTorch Lightning")
    logger.info("=" * 60)

    # Log configuration
    logger.info("Configuration:")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")

    # Create components
    logger.info("Creating data module...")
    data_module = create_data_module(args)

    logger.info("Creating model...")
    model = create_model(args)

    logger.info("Creating callbacks...")
    callbacks = create_callbacks(args)

    logger.info("Creating loggers...")
    loggers = create_loggers(args)

    logger.info("Creating trainer...")
    trainer = create_trainer(args, callbacks, loggers)

    # Training or testing
    if args.test_only:
        logger.info("Running testing only...")
        if args.resume is None:
            raise ValueError("--resume must be specified for test_only mode")
        trainer.test(model, datamodule=data_module, ckpt_path=args.resume)
    else:
        logger.info("Starting training...")
        trainer.fit(
            model,
            datamodule=data_module,
            ckpt_path=args.resume,
        )

        # Run testing after training
        logger.info("Running final testing...")
        trainer.test(model, datamodule=data_module)

    logger.info("Training completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
