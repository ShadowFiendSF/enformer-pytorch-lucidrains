"""
PyTorch Lightning integration for Enformer.

This subpackage provides Lightning-compatible modules for training and inference:
- EnformerLightningModule: LightningModule wrapper for the Enformer model
- EnformerDataModule: LightningDataModule for genomic data loading
- Custom callbacks for training monitoring
"""

from enformer_pytorch.lightning.module import (
    EnformerLightningModule,
    EnformerFinetuneLightningModule,
)
from enformer_pytorch.lightning.data_module import EnformerDataModule
from enformer_pytorch.lightning.callbacks import (
    GradientMonitorCallback,
    CorrelationLoggingCallback,
    ModelCheckpointWithMetrics,
)

__all__ = [
    "EnformerLightningModule",
    "EnformerFinetuneLightningModule",
    "EnformerDataModule",
    "GradientMonitorCallback",
    "CorrelationLoggingCallback",
    "ModelCheckpointWithMetrics",
]
