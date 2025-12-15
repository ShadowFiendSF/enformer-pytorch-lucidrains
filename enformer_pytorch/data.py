"""
Data loading and preprocessing utilities for Enformer.

This module provides utilities for loading genomic sequences from FASTA files
and genomic intervals from BED files, with support for data augmentation.
"""

from __future__ import annotations

from pathlib import Path
from random import randrange, random
from typing import Callable, Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

from pyfaidx import Fasta


# =============================================================================
# Helper Functions
# =============================================================================

def exists(val: Any) -> bool:
    """Check if a value exists (is not None)."""
    return val is not None


def identity(t: Any) -> Any:
    """Identity function that returns its input unchanged."""
    return t


def cast_list(t: Any) -> list:
    """Cast a value to a list if it isn't already."""
    return t if isinstance(t, list) else [t]


def coin_flip() -> bool:
    """Return True with 50% probability."""
    return random() > 0.5


# =============================================================================
# Sequence Encoding
# =============================================================================

# Lookup table for converting ASCII characters to sequence indices
# A=0, C=1, G=2, T=3, N=4, .=-1 (padding)
seq_indices_embed = torch.zeros(256, dtype=torch.long)
seq_indices_embed[ord('a')] = 0
seq_indices_embed[ord('c')] = 1
seq_indices_embed[ord('g')] = 2
seq_indices_embed[ord('t')] = 3
seq_indices_embed[ord('n')] = 4
seq_indices_embed[ord('A')] = 0
seq_indices_embed[ord('C')] = 1
seq_indices_embed[ord('G')] = 2
seq_indices_embed[ord('T')] = 3
seq_indices_embed[ord('N')] = 4
seq_indices_embed[ord('.')] = -1  # Padding

# Lookup table for converting ASCII characters to one-hot encoding
one_hot_embed = torch.zeros(256, 4)
one_hot_embed[ord('a')] = torch.tensor([1., 0., 0., 0.])
one_hot_embed[ord('c')] = torch.tensor([0., 1., 0., 0.])
one_hot_embed[ord('g')] = torch.tensor([0., 0., 1., 0.])
one_hot_embed[ord('t')] = torch.tensor([0., 0., 0., 1.])
one_hot_embed[ord('n')] = torch.tensor([0., 0., 0., 0.])  # Unknown base
one_hot_embed[ord('A')] = torch.tensor([1., 0., 0., 0.])
one_hot_embed[ord('C')] = torch.tensor([0., 1., 0., 0.])
one_hot_embed[ord('G')] = torch.tensor([0., 0., 1., 0.])
one_hot_embed[ord('T')] = torch.tensor([0., 0., 0., 1.])
one_hot_embed[ord('N')] = torch.tensor([0., 0., 0., 0.])
one_hot_embed[ord('.')] = torch.tensor([0.25, 0.25, 0.25, 0.25])  # Padding

# Reverse complement mapping: A<->T, C<->G, N<->N
reverse_complement_map = torch.tensor([3, 2, 1, 0, 4], dtype=torch.long)


def torch_fromstring(seq_strs: str | list[str]) -> Tensor:
    """
    Convert DNA sequence string(s) to a tensor of ASCII codes.

    This is an efficient method for converting sequences by treating
    the string as a numpy buffer.

    Args:
        seq_strs: A single sequence string or list of sequences.

    Returns:
        Tensor of ASCII character codes, shape (seq_len,) or (batch, seq_len).
    """
    batched = not isinstance(seq_strs, str)
    seq_strs = cast_list(seq_strs)

    # Convert strings to numpy arrays via buffer protocol
    np_seq_chrs = [
        np.frombuffer(s.encode(), dtype=np.uint8).copy()
        for s in seq_strs
    ]
    seq_chrs = [torch.from_numpy(arr) for arr in np_seq_chrs]

    return torch.stack(seq_chrs) if batched else seq_chrs[0]


def str_to_seq_indices(seq_strs: str | list[str]) -> Tensor:
    """
    Convert DNA sequence string(s) to sequence indices.

    Args:
        seq_strs: A single sequence string or list of sequences.

    Returns:
        Tensor of sequence indices (0-4 for ACGTN), shape (seq_len,) or (batch, seq_len).
    """
    seq_chrs = torch_fromstring(seq_strs)
    return seq_indices_embed[seq_chrs.long()]


def str_to_one_hot(seq_strs: str | list[str]) -> Tensor:
    """
    Convert DNA sequence string(s) to one-hot encoding.

    Args:
        seq_strs: A single sequence string or list of sequences.

    Returns:
        One-hot encoded tensor, shape (seq_len, 4) or (batch, seq_len, 4).
    """
    seq_chrs = torch_fromstring(seq_strs)
    return one_hot_embed[seq_chrs.long()]


def seq_indices_to_one_hot(t: Tensor, padding: int = -1) -> Tensor:
    """
    Convert sequence indices tensor to one-hot encoding.

    Args:
        t: Tensor of sequence indices (0-4 for ACGTN, -1 for padding).
        padding: Value used for padding positions.

    Returns:
        One-hot encoded tensor with shape (..., 4).
        Padding positions are encoded as [0.25, 0.25, 0.25, 0.25].
    """
    is_padding = t == padding
    t = t.clamp(min=0)
    one_hot = F.one_hot(t, num_classes=5)
    out = one_hot[..., :4].float()
    out = out.masked_fill(is_padding[..., None], 0.25)
    return out


# =============================================================================
# Reverse Complement Augmentation
# =============================================================================

def seq_indices_reverse_complement(seq_indices: Tensor) -> Tensor:
    """
    Apply reverse complement to sequence indices.

    The reverse complement of a DNA sequence is obtained by:
    1. Reversing the sequence
    2. Replacing each base with its complement (A<->T, C<->G)

    Args:
        seq_indices: Tensor of sequence indices.

    Returns:
        Reverse complemented sequence indices.
    """
    complement = reverse_complement_map[seq_indices.long()]
    return torch.flip(complement, dims=(-1,))


def one_hot_reverse_complement(one_hot: Tensor) -> Tensor:
    """
    Apply reverse complement to one-hot encoded sequence.

    For one-hot encoding [A, C, G, T], reverse complement flips both:
    1. The sequence order (last dimension)
    2. The nucleotide order (to swap A<->T and C<->G)

    Args:
        one_hot: One-hot encoded sequence tensor with shape (..., seq_len, 4).

    Returns:
        Reverse complemented one-hot tensor.

    Raises:
        AssertionError: If last dimension is not 4.
    """
    *_, n, d = one_hot.shape
    assert d == 4, "One-hot encoding must have last dimension equal to 4"
    return torch.flip(one_hot, dims=(-1, -2))


# =============================================================================
# FASTA Interval Reader
# =============================================================================

class FastaInterval:
    """
    Class for extracting genomic sequences from FASTA files.

    This class provides efficient access to genomic intervals with support
    for padding at chromosome boundaries and data augmentation.

    Attributes:
        seqs: Fasta object for sequence access.
        context_length: Length to extend intervals to.
        return_seq_indices: Whether to return indices or one-hot encoding.
        shift_augs: Range for random shift augmentation.
        rc_aug: Whether to apply reverse complement augmentation.
    """

    def __init__(
        self,
        fasta_file: str | Path,
        context_length: int | None = None,
        return_seq_indices: bool = False,
        shift_augs: tuple[int, int] | None = None,
        rc_aug: bool = False,
    ) -> None:
        """
        Initialize the FASTA interval reader.

        Args:
            fasta_file: Path to the FASTA file.
            context_length: Length to extend intervals to (centered).
            return_seq_indices: If True, return sequence indices instead of one-hot.
            shift_augs: Tuple of (min_shift, max_shift) for random shifting.
            rc_aug: If True, randomly apply reverse complement.

        Raises:
            AssertionError: If FASTA file doesn't exist.
        """
        fasta_file = Path(fasta_file)
        assert fasta_file.exists(), f"FASTA file not found: {fasta_file}"

        self.seqs = Fasta(str(fasta_file))
        self.return_seq_indices = return_seq_indices
        self.context_length = context_length
        self.shift_augs = shift_augs
        self.rc_aug = rc_aug

    def __call__(
        self,
        chr_name: str,
        start: int,
        end: int,
        return_augs: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """
        Extract a genomic sequence interval.

        Args:
            chr_name: Chromosome name.
            start: Start position (0-based).
            end: End position (exclusive).
            return_augs: If True, also return augmentation information.

        Returns:
            Sequence tensor (one-hot or indices), or tuple of
            (sequence, shift, rc_applied) if return_augs=True.
        """
        interval_length = end - start
        chromosome = self.seqs[chr_name]
        chromosome_length = len(chromosome)

        # Apply shift augmentation
        rand_shift = 0
        if exists(self.shift_augs):
            min_shift, max_shift = self.shift_augs
            max_shift += 1

            # Clamp shifts to chromosome boundaries
            min_shift = min(max(start + min_shift, 0) - start, 0)
            max_shift = max(min(end + max_shift, chromosome_length) - end, 1)

            rand_shift = randrange(min_shift, max_shift)
            start += rand_shift
            end += rand_shift

        # Extend to context length if specified
        left_padding = right_padding = 0
        if exists(self.context_length) and interval_length < self.context_length:
            extra_seq = self.context_length - interval_length
            extra_left_seq = extra_seq // 2
            extra_right_seq = extra_seq - extra_left_seq

            start -= extra_left_seq
            end += extra_right_seq

        # Handle chromosome boundary padding
        if start < 0:
            left_padding = -start
            start = 0

        if end > chromosome_length:
            right_padding = end - chromosome_length
            end = chromosome_length

        # Extract and pad sequence
        seq = ('.' * left_padding) + str(chromosome[start:end]) + ('.' * right_padding)

        # Apply reverse complement augmentation
        should_rc_aug = self.rc_aug and coin_flip()

        if self.return_seq_indices:
            seq = str_to_seq_indices(seq)
            if should_rc_aug:
                seq = seq_indices_reverse_complement(seq)
            output = seq
        else:
            one_hot = str_to_one_hot(seq)
            if should_rc_aug:
                one_hot = one_hot_reverse_complement(one_hot)
            output = one_hot

        if not return_augs:
            return output

        # Return augmentation information
        rand_shift_tensor = torch.tensor([rand_shift])
        rand_aug_bool_tensor = torch.tensor([should_rc_aug])

        return output, rand_shift_tensor, rand_aug_bool_tensor


# =============================================================================
# Genome Interval Dataset
# =============================================================================

class GenomeIntervalDataset(Dataset):
    """
    PyTorch Dataset for loading genomic intervals from BED files.

    This dataset reads genomic intervals from a BED file and extracts
    the corresponding sequences from a FASTA file.

    Attributes:
        df: Polars DataFrame containing interval information.
        fasta: FastaInterval for sequence extraction.
        return_augs: Whether to return augmentation information.
    """

    def __init__(
        self,
        bed_file: str | Path,
        fasta_file: str | Path,
        filter_df_fn: Callable[[pl.DataFrame], pl.DataFrame] = identity,
        chr_bed_to_fasta_map: dict[str, str] | None = None,
        context_length: int | None = None,
        return_seq_indices: bool = False,
        shift_augs: tuple[int, int] | None = None,
        rc_aug: bool = False,
        return_augs: bool = False,
    ) -> None:
        """
        Initialize the genome interval dataset.

        Args:
            bed_file: Path to BED file with genomic intervals.
            fasta_file: Path to FASTA file with genomic sequences.
            filter_df_fn: Optional function to filter the BED dataframe.
            chr_bed_to_fasta_map: Optional mapping of chromosome names
                from BED to FASTA naming conventions.
            context_length: Length to extend intervals to.
            return_seq_indices: If True, return sequence indices.
            shift_augs: Tuple of (min_shift, max_shift) for random shifting.
            rc_aug: If True, randomly apply reverse complement.
            return_augs: If True, return augmentation information.

        Raises:
            AssertionError: If BED file doesn't exist.
        """
        super().__init__()

        bed_path = Path(bed_file)
        assert bed_path.exists(), f"BED file not found: {bed_path}"

        # Load and filter BED file
        df = pl.read_csv(str(bed_path), separator='\t', has_header=False)
        df = filter_df_fn(df)
        self.df = df

        # Chromosome name mapping
        self.chr_bed_to_fasta_map = chr_bed_to_fasta_map or {}

        # Initialize FASTA reader
        self.fasta = FastaInterval(
            fasta_file=fasta_file,
            context_length=context_length,
            return_seq_indices=return_seq_indices,
            shift_augs=shift_augs,
            rc_aug=rc_aug,
        )

        self.return_augs = return_augs

    def __len__(self) -> int:
        """Return the number of intervals in the dataset."""
        return len(self.df)

    def __getitem__(
        self,
        idx: int,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """
        Get a sequence for the specified interval.

        Args:
            idx: Index of the interval.

        Returns:
            Sequence tensor, or tuple with augmentation info if return_augs=True.
        """
        interval = self.df.row(idx)
        chr_name, start, end = interval[0], interval[1], interval[2]

        # Apply chromosome name mapping
        chr_name = self.chr_bed_to_fasta_map.get(chr_name, chr_name)

        return self.fasta(chr_name, start, end, return_augs=self.return_augs)
