"""
PyTorch Lightning DataModule for Enformer.

This module provides a LightningDataModule for loading and preprocessing
genomic sequence data for training the Enformer model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, random_split

import pytorch_lightning as pl

from enformer_pytorch.data import GenomeIntervalDataset, FastaInterval
from enformer_pytorch.config_enformer import DataConfig


class EnformerDataModule(pl.LightningDataModule):
    """
    Lightning DataModule for Enformer genomic data.

    This class handles data loading, preprocessing, and batching for training
    the Enformer model on genomic sequences.

    Attributes:
        config: Data configuration parameters.
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        test_dataset: Test dataset.
    """

    def __init__(
        self,
        config: DataConfig | None = None,
        bed_file: str | None = None,
        fasta_file: str | None = None,
        val_bed_file: str | None = None,
        test_bed_file: str | None = None,
        target_file: str | None = None,
        batch_size: int = 1,
        num_workers: int = 4,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        context_length: int = 196_608,
        shift_augs: tuple[int, int] | None = (-2, 2),
        rc_aug: bool = True,
        return_seq_indices: bool = False,
        filter_df_fn: Callable | None = None,
        chr_bed_to_fasta_map: dict[str, str] | None = None,
        train_val_split: float = 0.9,
        seed: int = 42,
    ) -> None:
        """
        Initialize the Enformer DataModule.

        Args:
            config: Data configuration object. If provided, other args are ignored.
            bed_file: Path to BED file containing genomic intervals.
            fasta_file: Path to FASTA file containing genomic sequences.
            val_bed_file: Optional separate BED file for validation.
            test_bed_file: Optional separate BED file for testing.
            target_file: Optional path to target values file (.pt or .npy).
            batch_size: Batch size for data loaders.
            num_workers: Number of data loading workers.
            pin_memory: Whether to pin memory for faster GPU transfer.
            prefetch_factor: Number of batches to prefetch per worker.
            context_length: Context length for sequence extraction (default: 196,608).
            shift_augs: Tuple of (min_shift, max_shift) for shift augmentation.
            rc_aug: Whether to apply reverse complement augmentation.
            return_seq_indices: Whether to return sequence indices instead of one-hot.
            filter_df_fn: Optional function to filter the BED dataframe.
            chr_bed_to_fasta_map: Optional mapping of chromosome names.
            train_val_split: Fraction of data to use for training.
            seed: Random seed for reproducibility.
        """
        super().__init__()

        # Use config if provided, otherwise use individual parameters
        if config is not None:
            self.bed_file = config.bed_file
            self.fasta_file = config.fasta_file
            self.context_length = config.context_length
            self.shift_augs = config.shift_augs
            self.rc_aug = config.rc_aug
            self.return_seq_indices = config.return_seq_indices
            self.num_workers = config.num_workers
            self.pin_memory = config.pin_memory
            self.prefetch_factor = config.prefetch_factor
            self.train_val_split = config.train_val_split
            self.seed = config.seed
            self.batch_size = batch_size  # batch_size not in DataConfig
        else:
            self.bed_file = bed_file
            self.fasta_file = fasta_file
            self.context_length = context_length
            self.shift_augs = shift_augs
            self.rc_aug = rc_aug
            self.return_seq_indices = return_seq_indices
            self.num_workers = num_workers
            self.pin_memory = pin_memory
            self.prefetch_factor = prefetch_factor
            self.train_val_split = train_val_split
            self.seed = seed
            self.batch_size = batch_size

        self.val_bed_file = val_bed_file
        self.test_bed_file = test_bed_file
        self.target_file = target_file
        self.filter_df_fn = filter_df_fn
        self.chr_bed_to_fasta_map = chr_bed_to_fasta_map or {}

        # Dataset placeholders
        self.train_dataset: Dataset | None = None
        self.val_dataset: Dataset | None = None
        self.test_dataset: Dataset | None = None

        # Save hyperparameters for reproducibility
        self.save_hyperparameters(ignore=["config", "filter_df_fn"])

    def prepare_data(self) -> None:
        """
        Prepare data (download, preprocess, etc.).

        This method is called only on a single process in distributed settings.
        Use this for tasks like downloading or preprocessing data.
        """
        # Verify files exist
        if self.bed_file is not None:
            bed_path = Path(self.bed_file)
            if not bed_path.exists():
                raise FileNotFoundError(f"BED file not found: {self.bed_file}")

        if self.fasta_file is not None:
            fasta_path = Path(self.fasta_file)
            if not fasta_path.exists():
                raise FileNotFoundError(f"FASTA file not found: {self.fasta_file}")

    def setup(self, stage: str | None = None) -> None:
        """
        Set up datasets for each stage (fit, validate, test, predict).

        Args:
            stage: Current stage ('fit', 'validate', 'test', or 'predict').
        """
        if stage == "fit" or stage is None:
            self._setup_train_val_datasets()

        if stage == "test" or stage is None:
            self._setup_test_dataset()

        if stage == "predict" or stage is None:
            # For prediction, use test dataset if available, otherwise validation
            if self.test_dataset is None:
                self._setup_test_dataset()

    def _setup_train_val_datasets(self) -> None:
        """Set up training and validation datasets."""
        if self.bed_file is None or self.fasta_file is None:
            # Create dummy datasets for testing without actual genomic data
            self.train_dataset = DummyGenomicDataset(size=100)
            self.val_dataset = DummyGenomicDataset(size=20)
            return

        # Create full dataset with augmentations for training
        full_dataset = GenomeIntervalDataset(
            bed_file=self.bed_file,
            fasta_file=self.fasta_file,
            filter_df_fn=self.filter_df_fn if self.filter_df_fn else lambda x: x,
            chr_bed_to_fasta_map=self.chr_bed_to_fasta_map,
            context_length=self.context_length,
            return_seq_indices=self.return_seq_indices,
            shift_augs=self.shift_augs,
            rc_aug=self.rc_aug,
        )

        # Check if separate validation file is provided
        if self.val_bed_file is not None:
            self.train_dataset = full_dataset
            self.val_dataset = GenomeIntervalDataset(
                bed_file=self.val_bed_file,
                fasta_file=self.fasta_file,
                filter_df_fn=self.filter_df_fn if self.filter_df_fn else lambda x: x,
                chr_bed_to_fasta_map=self.chr_bed_to_fasta_map,
                context_length=self.context_length,
                return_seq_indices=self.return_seq_indices,
                shift_augs=None,  # No augmentation for validation
                rc_aug=False,
            )
        else:
            # Split dataset into train and validation
            dataset_size = len(full_dataset)
            train_size = int(dataset_size * self.train_val_split)
            val_size = dataset_size - train_size

            generator = torch.Generator().manual_seed(self.seed)
            self.train_dataset, self.val_dataset = random_split(
                full_dataset,
                [train_size, val_size],
                generator=generator,
            )

    def _setup_test_dataset(self) -> None:
        """Set up test dataset."""
        if self.test_bed_file is not None and self.fasta_file is not None:
            self.test_dataset = GenomeIntervalDataset(
                bed_file=self.test_bed_file,
                fasta_file=self.fasta_file,
                filter_df_fn=self.filter_df_fn if self.filter_df_fn else lambda x: x,
                chr_bed_to_fasta_map=self.chr_bed_to_fasta_map,
                context_length=self.context_length,
                return_seq_indices=self.return_seq_indices,
                shift_augs=None,  # No augmentation for testing
                rc_aug=False,
            )
        elif self.val_dataset is not None:
            # Use validation dataset as test if no separate test set
            self.test_dataset = self.val_dataset
        else:
            # Create dummy test dataset
            self.test_dataset = DummyGenomicDataset(size=20)

    def train_dataloader(self) -> DataLoader:
        """
        Create training data loader.

        Returns:
            DataLoader for training data.
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """
        Create validation data loader.

        Returns:
            DataLoader for validation data.
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        """
        Create test data loader.

        Returns:
            DataLoader for test data.
        """
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=False,
        )

    def predict_dataloader(self) -> DataLoader:
        """
        Create prediction data loader.

        Returns:
            DataLoader for prediction data.
        """
        return self.test_dataloader()


class DummyGenomicDataset(Dataset):
    """
    Dummy dataset for testing without actual genomic data.

    This dataset generates random one-hot encoded sequences and targets
    for testing the training pipeline.
    """

    def __init__(
        self,
        size: int = 100,
        seq_length: int = 196_608,
        target_length: int = 896,
        num_tracks: int = 5313,
    ) -> None:
        """
        Initialize the dummy dataset.

        Args:
            size: Number of samples in the dataset.
            seq_length: Length of input sequences.
            target_length: Length of output targets.
            num_tracks: Number of output tracks.
        """
        self.size = size
        self.seq_length = seq_length
        self.target_length = target_length
        self.num_tracks = num_tracks

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """
        Get a random sample.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (sequence, target) tensors.
        """
        # Generate random one-hot sequence
        seq = torch.zeros(self.seq_length, 4)
        indices = torch.randint(0, 4, (self.seq_length,))
        seq.scatter_(1, indices.unsqueeze(1), 1.0)

        # Generate random positive targets (Poisson-like)
        target = torch.abs(torch.randn(self.target_length, self.num_tracks)) + 0.1

        return seq, target


class GenomeIntervalDatasetWithTargets(GenomeIntervalDataset):
    """
    Extended GenomeIntervalDataset that also loads target values.

    This class extends the base dataset to load corresponding target
    values from a separate file.
    """

    def __init__(
        self,
        bed_file: str,
        fasta_file: str,
        targets_file: str,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the dataset with targets.

        Args:
            bed_file: Path to BED file.
            fasta_file: Path to FASTA file.
            targets_file: Path to targets file (.pt or .npy).
            **kwargs: Additional arguments passed to GenomeIntervalDataset.
        """
        super().__init__(bed_file=bed_file, fasta_file=fasta_file, **kwargs)

        # Load targets
        targets_path = Path(targets_file)
        if targets_path.suffix == ".pt":
            self.targets = torch.load(str(targets_path), weights_only=True)
        elif targets_path.suffix == ".npy":
            import numpy as np
            self.targets = torch.from_numpy(np.load(str(targets_path)))
        else:
            raise ValueError(f"Unsupported targets file format: {targets_path.suffix}")

        if len(self.targets) != len(self):
            raise ValueError(
                f"Number of targets ({len(self.targets)}) does not match "
                f"number of intervals ({len(self)})"
            )

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """
        Get a sample with its target.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (sequence, target) tensors.
        """
        sequence = super().__getitem__(idx)
        target = self.targets[idx]

        return sequence, target
