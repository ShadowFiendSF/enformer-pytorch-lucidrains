"""
Enformer Configuration Module.

This module provides configuration classes for the Enformer model and training,
following PyTorch Lightning and HuggingFace best practices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from transformers import PretrainedConfig


class EnformerConfig(PretrainedConfig):
    """
    Configuration class for the Enformer model.

    This configuration class stores all hyperparameters needed to instantiate
    an Enformer model. It inherits from HuggingFace's PretrainedConfig for
    compatibility with the HuggingFace ecosystem.

    Attributes:
        dim: Hidden dimension size of the model.
        depth: Number of transformer blocks.
        heads: Number of attention heads.
        output_heads: Dictionary mapping head names to output dimensions.
        target_length: Length of the output target sequence.
        attn_dim_key: Dimension of attention key vectors.
        dropout_rate: Dropout rate for most layers.
        attn_dropout: Dropout rate for attention weights.
        pos_dropout: Dropout rate for positional embeddings.
        use_checkpointing: Whether to use gradient checkpointing for memory efficiency.
        num_downsamples: Number of downsampling stages (sequence is downsampled 2^n times).
        dim_divisible_by: Ensures intermediate dimensions are divisible by this value.
        use_tf_gamma: Whether to use TensorFlow-compatible gamma positional features.
    """

    model_type = "enformer"

    def __init__(
        self,
        dim: int = 1536,
        depth: int = 11,
        heads: int = 8,
        output_heads: dict[str, int] | None = None,
        target_length: int = 896,
        attn_dim_key: int = 64,
        dropout_rate: float = 0.4,
        attn_dropout: float = 0.05,
        pos_dropout: float = 0.01,
        use_checkpointing: bool = False,
        num_downsamples: int = 7,
        dim_divisible_by: int = 128,
        use_tf_gamma: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the Enformer configuration.

        Args:
            dim: Hidden dimension size of the model.
            depth: Number of transformer blocks.
            heads: Number of attention heads.
            output_heads: Dictionary mapping head names to output dimensions.
                Defaults to human (5313) and mouse (1643) tracks.
            target_length: Length of the output target sequence.
            attn_dim_key: Dimension of attention key vectors.
            dropout_rate: Dropout rate for most layers.
            attn_dropout: Dropout rate for attention weights.
            pos_dropout: Dropout rate for positional embeddings.
            use_checkpointing: Whether to use gradient checkpointing.
            num_downsamples: Number of downsampling stages.
            dim_divisible_by: Divisibility constraint for dimensions.
            use_tf_gamma: Whether to use TensorFlow-compatible gamma features.
            **kwargs: Additional arguments passed to PretrainedConfig.
        """
        # Set default output heads if not provided
        if output_heads is None:
            output_heads = {"human": 5313, "mouse": 1643}

        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.output_heads = output_heads
        self.target_length = target_length
        self.attn_dim_key = attn_dim_key
        self.dropout_rate = dropout_rate
        self.attn_dropout = attn_dropout
        self.pos_dropout = pos_dropout
        self.use_checkpointing = use_checkpointing
        self.num_downsamples = num_downsamples
        self.dim_divisible_by = dim_divisible_by
        self.use_tf_gamma = use_tf_gamma

        super().__init__(**kwargs)

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {self.dim}")
        if self.depth <= 0:
            raise ValueError(f"depth must be positive, got {self.depth}")
        if self.heads <= 0:
            raise ValueError(f"heads must be positive, got {self.heads}")
        if self.dim % self.heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by heads ({self.heads})"
            )
        if not 0 <= self.dropout_rate <= 1:
            raise ValueError(f"dropout_rate must be in [0, 1], got {self.dropout_rate}")
        if not 0 <= self.attn_dropout <= 1:
            raise ValueError(f"attn_dropout must be in [0, 1], got {self.attn_dropout}")
        if not 0 <= self.pos_dropout <= 1:
            raise ValueError(f"pos_dropout must be in [0, 1], got {self.pos_dropout}")


@dataclass
class TrainingConfig:
    """
    Configuration for training the Enformer model with PyTorch Lightning.

    This dataclass contains all hyperparameters related to the training process,
    separate from the model architecture configuration.

    Attributes:
        learning_rate: Initial learning rate for the optimizer.
        weight_decay: Weight decay (L2 regularization) coefficient.
        warmup_steps: Number of warmup steps for learning rate scheduler.
        max_steps: Maximum number of training steps.
        batch_size: Training batch size per device.
        accumulate_grad_batches: Number of batches to accumulate gradients over.
        gradient_clip_val: Maximum gradient norm for clipping.
        optimizer: Optimizer type ('adam', 'adamw', 'sgd').
        scheduler: Learning rate scheduler type.
        precision: Training precision ('32', '16-mixed', 'bf16-mixed').
        head: Which output head to train ('human', 'mouse', or None for all).
    """

    learning_rate: float = 5e-4
    weight_decay: float = 0.0
    warmup_steps: int = 5000
    max_steps: int = 100000
    batch_size: int = 1
    accumulate_grad_batches: int = 1
    gradient_clip_val: float = 0.2
    optimizer: str = "adamw"
    scheduler: str = "linear_warmup_cosine"
    precision: str = "32"
    head: str | None = "human"

    def __post_init__(self) -> None:
        """Validate training configuration after initialization."""
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if self.weight_decay < 0:
            raise ValueError(
                f"weight_decay must be non-negative, got {self.weight_decay}"
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.optimizer not in ("adam", "adamw", "sgd"):
            raise ValueError(
                f"optimizer must be one of ('adam', 'adamw', 'sgd'), got {self.optimizer}"
            )


@dataclass
class DataConfig:
    """
    Configuration for data loading and preprocessing.

    This dataclass contains parameters for the GenomeIntervalDataset
    and data augmentation settings.

    Attributes:
        bed_file: Path to the BED file containing genomic intervals.
        fasta_file: Path to the FASTA file containing genomic sequences.
        context_length: Context length for sequence extraction.
        shift_augs: Tuple of (min_shift, max_shift) for shift augmentation.
        rc_aug: Whether to apply reverse complement augmentation.
        return_seq_indices: Whether to return sequence indices instead of one-hot.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory for faster GPU transfer.
        prefetch_factor: Number of batches to prefetch per worker.
    """

    bed_file: str | None = None
    fasta_file: str | None = None
    context_length: int = 196_608
    shift_augs: tuple[int, int] | None = (-2, 2)
    rc_aug: bool = True
    return_seq_indices: bool = False
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    train_val_split: float = 0.9
    seed: int = 42


@dataclass
class ExperimentConfig:
    """
    Complete experiment configuration combining model, training, and data configs.

    This is the top-level configuration class that aggregates all configuration
    components for a complete training run.

    Attributes:
        model: Enformer model configuration.
        training: Training hyperparameters.
        data: Data loading configuration.
        experiment_name: Name of the experiment for logging.
        output_dir: Directory for saving checkpoints and logs.
        seed: Random seed for reproducibility.
        resume_from_checkpoint: Path to checkpoint for resuming training.
    """

    model: EnformerConfig = field(default_factory=EnformerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    experiment_name: str = "enformer_experiment"
    output_dir: str = "./outputs"
    seed: int = 42
    resume_from_checkpoint: str | None = None
