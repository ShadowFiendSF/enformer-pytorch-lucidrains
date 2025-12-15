"""
Enformer PyTorch Implementation with Lightning Support.

This package provides a PyTorch implementation of the Enformer model
for genomic sequence-to-function prediction, with full PyTorch Lightning
integration for training and evaluation.

Main Components:
    - Enformer: The core model architecture
    - EnformerConfig: Model configuration class
    - EnformerLightningModule: Lightning wrapper for training
    - EnformerDataModule: Lightning data module for genomic data
    - Fine-tuning utilities and adapters

Example Usage:
    >>> from enformer_pytorch import Enformer, EnformerConfig
    >>> config = EnformerConfig(dim=1536, depth=11)
    >>> model = Enformer(config)

    >>> # Or load pretrained
    >>> from enformer_pytorch import from_pretrained
    >>> model = from_pretrained('EleutherAI/enformer-official-rough')

    >>> # For Lightning training
    >>> from enformer_pytorch.lightning import EnformerLightningModule, EnformerDataModule
    >>> lightning_model = EnformerLightningModule(config)
"""

from enformer_pytorch.config_enformer import (
    EnformerConfig,
    TrainingConfig,
    DataConfig,
    ExperimentConfig,
)

from enformer_pytorch.modeling_enformer import (
    Enformer,
    from_pretrained,
    SEQUENCE_LENGTH,
    TARGET_LENGTH,
    AttentionPool,
    Attention,
    poisson_loss,
    pearson_corr_coef,
)

from enformer_pytorch.data import (
    seq_indices_to_one_hot,
    str_to_one_hot,
    str_to_seq_indices,
    GenomeIntervalDataset,
    FastaInterval,
    one_hot_reverse_complement,
    seq_indices_reverse_complement,
)

from enformer_pytorch.finetune import (
    HeadAdapterWrapper,
    ContextAdapterWrapper,
    ContextAttentionAdapterWrapper,
    freeze_all_layers_,
    unfreeze_all_layers_,
    freeze_batchnorms_,
    freeze_all_but_layernorms_,
    freeze_all_but_last_n_layers_,
    get_enformer_embeddings,
)

from enformer_pytorch.metrics import (
    MeanPearsonCorrCoefPerChannel,
    PoissonLoss,
    R2Score,
    SpearmanCorrCoef,
)

__version__ = "0.9.0"

__all__ = [
    # Configuration
    "EnformerConfig",
    "TrainingConfig",
    "DataConfig",
    "ExperimentConfig",
    # Model
    "Enformer",
    "from_pretrained",
    "SEQUENCE_LENGTH",
    "TARGET_LENGTH",
    "AttentionPool",
    "Attention",
    "poisson_loss",
    "pearson_corr_coef",
    # Data utilities
    "seq_indices_to_one_hot",
    "str_to_one_hot",
    "str_to_seq_indices",
    "GenomeIntervalDataset",
    "FastaInterval",
    "one_hot_reverse_complement",
    "seq_indices_reverse_complement",
    # Fine-tuning
    "HeadAdapterWrapper",
    "ContextAdapterWrapper",
    "ContextAttentionAdapterWrapper",
    "freeze_all_layers_",
    "unfreeze_all_layers_",
    "freeze_batchnorms_",
    "freeze_all_but_layernorms_",
    "freeze_all_but_last_n_layers_",
    "get_enformer_embeddings",
    # Metrics
    "MeanPearsonCorrCoefPerChannel",
    "PoissonLoss",
    "R2Score",
    "SpearmanCorrCoef",
]
