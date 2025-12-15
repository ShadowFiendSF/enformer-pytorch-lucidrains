"""
Enformer Model Architecture.

This module implements the Enformer model for predicting gene expression
from DNA sequences, as described in:
"Effective gene expression prediction from sequence by integrating long-range
interactions" (Avsec et al., 2021)

The model consists of:
1. Stem: Initial convolution and attention pooling
2. Convolutional tower: Exponential downsampling with attention pooling
3. Transformer: Self-attention with relative positional encodings
4. Output heads: Separate heads for different prediction tasks
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn, einsum, Tensor
from torch.utils.checkpoint import checkpoint_sequential

from einops import rearrange, reduce
from einops.layers.torch import Rearrange

from transformers import PreTrainedModel

from enformer_pytorch.data import str_to_one_hot, seq_indices_to_one_hot
from enformer_pytorch.config_enformer import EnformerConfig


# =============================================================================
# Constants
# =============================================================================

SEQUENCE_LENGTH = 196_608  # Input sequence length (196K basepairs)
TARGET_LENGTH = 896  # Default output target length

# Precomputed gamma positions from TensorFlow for numerical compatibility
DIR = Path(__file__).parents[0]
TF_GAMMAS = torch.load(str(DIR / "precomputed" / "tf_gammas.pt"), weights_only=True)


# =============================================================================
# Helper Functions
# =============================================================================

def exists(val: Any) -> bool:
    """Check if a value exists (is not None)."""
    return val is not None


def default(val: Any, d: Any) -> Any:
    """Return value if it exists, otherwise return default."""
    return val if exists(val) else d


def always(val: Any):
    """Return a function that always returns the given value."""
    def inner(*args, **kwargs):
        return val
    return inner


def map_values(fn, d: dict) -> dict:
    """Apply a function to all values in a dictionary."""
    return {key: fn(values) for key, values in d.items()}


def exponential_linspace_int(
    start: int,
    end: int,
    num: int,
    divisible_by: int = 1,
) -> list[int]:
    """
    Generate exponentially spaced integers.

    Args:
        start: Starting value.
        end: Ending value.
        num: Number of values to generate.
        divisible_by: Ensure all values are divisible by this number.

    Returns:
        List of exponentially spaced integers.
    """
    def _round(x):
        return int(round(x / divisible_by) * divisible_by)

    base = math.exp(math.log(end / start) / (num - 1))
    return [_round(start * base**i) for i in range(num)]


def log(t: Tensor, eps: float = 1e-20) -> Tensor:
    """Compute log with numerical stability."""
    return torch.log(t.clamp(min=eps))


# =============================================================================
# Loss Functions and Metrics
# =============================================================================

def poisson_loss(pred: Tensor, target: Tensor) -> Tensor:
    """
    Compute Poisson negative log-likelihood loss.

    This is the standard loss for count-based genomics data.

    Args:
        pred: Predicted values (positive).
        target: Target count values (non-negative).

    Returns:
        Mean Poisson loss.
    """
    return (pred - target * log(pred)).mean()


def pearson_corr_coef(
    x: Tensor,
    y: Tensor,
    dim: int = 1,
    reduce_dims: tuple[int, ...] = (-1,),
) -> Tensor:
    """
    Compute Pearson correlation coefficient.

    Args:
        x: First tensor.
        y: Second tensor.
        dim: Dimension along which to compute correlation.
        reduce_dims: Dimensions to reduce (average) over.

    Returns:
        Pearson correlation coefficient.
    """
    x_centered = x - x.mean(dim=dim, keepdim=True)
    y_centered = y - y.mean(dim=dim, keepdim=True)
    return F.cosine_similarity(x_centered, y_centered, dim=dim).mean(dim=reduce_dims)


# =============================================================================
# Batch Normalization
# =============================================================================

def MaybeSyncBatchnorm(is_distributed: bool | None = None):
    """
    Return appropriate BatchNorm class based on distributed setting.

    Args:
        is_distributed: Whether distributed training is enabled.
            If None, auto-detect from torch.distributed.

    Returns:
        SyncBatchNorm for distributed, BatchNorm1d otherwise.
    """
    is_distributed = default(
        is_distributed,
        dist.is_initialized() and dist.get_world_size() > 1,
    )
    return nn.SyncBatchNorm if is_distributed else nn.BatchNorm1d


# =============================================================================
# Positional Encoding Functions
# =============================================================================

def get_positional_features_exponential(
    positions: Tensor,
    features: int,
    seq_len: int,
    min_half_life: float = 3.0,
    dtype: torch.dtype = torch.float,
) -> Tensor:
    """
    Generate exponential decay positional features.

    Args:
        positions: Position indices tensor.
        features: Number of features to generate.
        seq_len: Sequence length for computing max range.
        min_half_life: Minimum half-life for exponential decay.
        dtype: Output dtype.

    Returns:
        Exponential positional features.
    """
    max_range = math.log(seq_len) / math.log(2.0)
    half_life = 2 ** torch.linspace(
        min_half_life, max_range, features, device=positions.device
    )
    half_life = half_life[None, ...]
    positions = positions.abs()[..., None]
    return torch.exp(-math.log(2.0) / half_life * positions)


def get_positional_features_central_mask(
    positions: Tensor,
    features: int,
    seq_len: int,
    dtype: torch.dtype = torch.float,
) -> Tensor:
    """
    Generate central mask positional features.

    Binary features that indicate whether positions are within
    certain distance from center.

    Args:
        positions: Position indices tensor.
        features: Number of features to generate.
        seq_len: Sequence length (unused, for API consistency).
        dtype: Output dtype.

    Returns:
        Central mask positional features.
    """
    center_widths = 2 ** torch.arange(
        1, features + 1, device=positions.device
    ).to(dtype)
    center_widths = center_widths - 1
    return (center_widths[None, ...] > positions.abs()[..., None]).to(dtype)


def gamma_pdf(
    x: Tensor,
    concentration: Tensor,
    rate: Tensor,
) -> Tensor:
    """
    Compute gamma probability density function.

    Args:
        x: Input values.
        concentration: Gamma concentration (shape) parameter.
        rate: Gamma rate parameter.

    Returns:
        Gamma PDF values.
    """
    log_unnormalized_prob = torch.xlogy(concentration - 1.0, x) - rate * x
    log_normalization = (
        torch.lgamma(concentration) - concentration * torch.log(rate)
    )
    return torch.exp(log_unnormalized_prob - log_normalization)


def get_positional_features_gamma(
    positions: Tensor,
    features: int,
    seq_len: int,
    stddev: float | None = None,
    start_mean: float | None = None,
    eps: float = 1e-8,
    dtype: torch.dtype = torch.float,
) -> Tensor:
    """
    Generate gamma distribution positional features.

    Args:
        positions: Position indices tensor.
        features: Number of features to generate.
        seq_len: Sequence length for computing parameters.
        stddev: Standard deviation (default: seq_len / (2 * features)).
        start_mean: Starting mean (default: seq_len / features).
        eps: Small value for numerical stability.
        dtype: Output dtype.

    Returns:
        Gamma positional features.
    """
    if not exists(stddev):
        stddev = seq_len / (2 * features)

    if not exists(start_mean):
        start_mean = seq_len / features

    mean = torch.linspace(start_mean, seq_len, features, device=positions.device)
    mean = mean[None, ...]

    concentration = (mean / stddev) ** 2
    rate = mean / stddev ** 2

    probabilities = gamma_pdf(
        positions.to(dtype).abs()[..., None],
        concentration,
        rate,
    )
    probabilities = probabilities + eps
    outputs = probabilities / torch.amax(probabilities, dim=-1, keepdim=True)
    return outputs


def get_positional_embed(
    seq_len: int,
    feature_size: int,
    device: torch.device,
    use_tf_gamma: bool,
    dtype: torch.dtype = torch.float,
) -> Tensor:
    """
    Generate complete positional embeddings.

    Combines exponential, central mask, and gamma features.

    Args:
        seq_len: Sequence length.
        feature_size: Total feature size (must be divisible by 6).
        device: Device for tensor creation.
        use_tf_gamma: Whether to use precomputed TensorFlow gamma values.
        dtype: Output dtype.

    Returns:
        Positional embeddings of shape (2*seq_len - 1, feature_size).

    Raises:
        ValueError: If feature_size is not divisible by 6.
        AssertionError: If use_tf_gamma is True but seq_len is not 1536.
    """
    distances = torch.arange(-seq_len + 1, seq_len, device=device)

    assert not use_tf_gamma or seq_len == 1536, (
        "If using tf_gamma, only sequence length of 1536 allowed for now"
    )

    feature_functions = [
        get_positional_features_exponential,
        get_positional_features_central_mask,
        get_positional_features_gamma if not use_tf_gamma else always(TF_GAMMAS.to(device)),
    ]

    num_components = len(feature_functions) * 2

    if (feature_size % num_components) != 0:
        raise ValueError(
            f"Feature size ({feature_size}) is not divisible by "
            f"number of components ({num_components})"
        )

    num_basis_per_class = feature_size // num_components

    embeddings = []
    for fn in feature_functions:
        embeddings.append(fn(distances, num_basis_per_class, seq_len, dtype=dtype))

    embeddings = torch.cat(embeddings, dim=-1)
    embeddings = torch.cat(
        (embeddings, torch.sign(distances)[..., None] * embeddings),
        dim=-1,
    )
    return embeddings.to(dtype)


def relative_shift(x: Tensor) -> Tensor:
    """
    Apply relative shift for computing relative attention scores.

    Args:
        x: Input tensor of shape (batch, heads, seq, 2*seq-1).

    Returns:
        Shifted tensor of shape (batch, heads, seq, seq).
    """
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat((to_pad, x), dim=-1)
    _, h, t1, t2 = x.shape
    x = x.reshape(-1, h, t2, t1)
    x = x[:, :, 1:, :]
    x = x.reshape(-1, h, t1, t2 - 1)
    return x[..., :((t2 + 1) // 2)]


# =============================================================================
# Model Components
# =============================================================================

class Residual(nn.Module):
    """
    Residual connection wrapper.

    Wraps a module with a residual connection: output = fn(x) + x
    """

    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return self.fn(x, **kwargs) + x


class GELU(nn.Module):
    """
    Gaussian Error Linear Unit activation.

    Uses the sigmoid approximation: x * sigmoid(1.702 * x)
    """

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(1.702 * x) * x


class AttentionPool(nn.Module):
    """
    Attention-based pooling layer.

    Learns to weight positions within each pool window using
    soft attention.

    Attributes:
        pool_size: Size of each pooling window.
        to_attn_logits: Convolution for computing attention logits.
    """

    def __init__(self, dim: int, pool_size: int = 2) -> None:
        """
        Initialize attention pooling.

        Args:
            dim: Input channel dimension.
            pool_size: Size of pooling windows.
        """
        super().__init__()
        self.pool_size = pool_size
        self.pool_fn = Rearrange('b d (n p) -> b d n p', p=pool_size)

        self.to_attn_logits = nn.Conv2d(dim, dim, 1, bias=False)

        # Initialize with identity-like weights scaled by 2
        nn.init.dirac_(self.to_attn_logits.weight)
        with torch.no_grad():
            self.to_attn_logits.weight.mul_(2)

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply attention pooling.

        Args:
            x: Input tensor of shape (batch, dim, seq_len).

        Returns:
            Pooled tensor of shape (batch, dim, seq_len // pool_size).
        """
        b, _, n = x.shape
        remainder = n % self.pool_size
        needs_padding = remainder > 0

        if needs_padding:
            x = F.pad(x, (0, remainder), value=0)
            mask = torch.zeros((b, 1, n), dtype=torch.bool, device=x.device)
            mask = F.pad(mask, (0, remainder), value=True)

        x = self.pool_fn(x)
        logits = self.to_attn_logits(x)

        if needs_padding:
            mask_value = -torch.finfo(logits.dtype).max
            logits = logits.masked_fill(self.pool_fn(mask), mask_value)

        attn = logits.softmax(dim=-1)
        return (x * attn).sum(dim=-1)


class TargetLengthCrop(nn.Module):
    """
    Center crop to target length.

    Crops sequences to a specified target length by removing
    equal amounts from both ends.

    Attributes:
        target_length: Desired output length (-1 for no cropping).
    """

    def __init__(self, target_length: int) -> None:
        super().__init__()
        self.target_length = target_length

    def forward(self, x: Tensor) -> Tensor:
        """
        Crop to target length.

        Args:
            x: Input tensor with sequence in second-to-last dimension.

        Returns:
            Cropped tensor.

        Raises:
            ValueError: If sequence is shorter than target length.
        """
        seq_len = x.shape[-2]
        target_len = self.target_length

        if target_len == -1:
            return x

        if seq_len < target_len:
            raise ValueError(
                f"Sequence length {seq_len} is less than target length {target_len}"
            )

        trim = (target_len - seq_len) // 2

        if trim == 0:
            return x

        return x[:, -trim:trim]


def ConvBlock(
    dim: int,
    dim_out: int | None = None,
    kernel_size: int = 1,
    is_distributed: bool | None = None,
) -> nn.Sequential:
    """
    Create a convolutional block: BatchNorm -> GELU -> Conv1d.

    Args:
        dim: Input channel dimension.
        dim_out: Output channel dimension (default: same as input).
        kernel_size: Convolution kernel size.
        is_distributed: Whether distributed training is enabled.

    Returns:
        Sequential module for the conv block.
    """
    batchnorm_klass = MaybeSyncBatchnorm(is_distributed=is_distributed)

    return nn.Sequential(
        batchnorm_klass(dim),
        GELU(),
        nn.Conv1d(dim, default(dim_out, dim), kernel_size, padding=kernel_size // 2),
    )


# =============================================================================
# Attention
# =============================================================================

class Attention(nn.Module):
    """
    Multi-head attention with relative positional encoding.

    This attention mechanism uses content-based and position-based
    attention scores combined, as described in the Transformer-XL paper.

    Attributes:
        heads: Number of attention heads.
        scale: Scaling factor for attention scores.
        to_q, to_k, to_v: Query, key, value projections.
        to_out: Output projection.
        to_rel_k: Relative position key projection.
        rel_content_bias, rel_pos_bias: Learned attention biases.
    """

    def __init__(
        self,
        dim: int,
        *,
        num_rel_pos_features: int,
        heads: int = 8,
        dim_key: int = 64,
        dim_value: int = 64,
        dropout: float = 0.0,
        pos_dropout: float = 0.0,
        use_tf_gamma: bool = False,
    ) -> None:
        """
        Initialize attention module.

        Args:
            dim: Input/output dimension.
            num_rel_pos_features: Number of relative position features.
            heads: Number of attention heads.
            dim_key: Dimension per head for keys and queries.
            dim_value: Dimension per head for values.
            dropout: Dropout rate for attention weights.
            pos_dropout: Dropout rate for positional embeddings.
            use_tf_gamma: Whether to use TensorFlow gamma positions.
        """
        super().__init__()
        self.scale = dim_key ** -0.5
        self.heads = heads

        # Linear projections
        self.to_q = nn.Linear(dim, dim_key * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_key * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_value * heads, bias=False)

        self.to_out = nn.Linear(dim_value * heads, dim)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

        # Relative positional encoding
        self.num_rel_pos_features = num_rel_pos_features
        self.to_rel_k = nn.Linear(num_rel_pos_features, dim_key * heads, bias=False)
        self.rel_content_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))
        self.rel_pos_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))

        # Dropouts
        self.pos_dropout = nn.Dropout(pos_dropout)
        self.attn_dropout = nn.Dropout(dropout)

        self.use_tf_gamma = use_tf_gamma

    def forward(self, x: Tensor) -> Tensor:
        """
        Compute attention output.

        Args:
            x: Input tensor of shape (batch, seq_len, dim).

        Returns:
            Output tensor of shape (batch, seq_len, dim).
        """
        n, h, device = x.shape[-2], self.heads, x.device

        # Compute queries, keys, values
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h),
            (q, k, v),
        )

        q = q * self.scale

        # Content-based attention
        content_logits = einsum(
            'b h i d, b h j d -> b h i j',
            q + self.rel_content_bias,
            k,
        )

        # Position-based attention
        positions = get_positional_embed(
            n,
            self.num_rel_pos_features,
            device,
            use_tf_gamma=self.use_tf_gamma,
            dtype=self.to_rel_k.weight.dtype,
        )
        positions = self.pos_dropout(positions)
        rel_k = self.to_rel_k(positions)

        rel_k = rearrange(rel_k, 'n (h d) -> h n d', h=h)
        rel_logits = einsum('b h i d, h j d -> b h i j', q + self.rel_pos_bias, rel_k)
        rel_logits = relative_shift(rel_logits)

        # Combine and apply softmax
        logits = content_logits + rel_logits
        attn = logits.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        # Aggregate values
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        return self.to_out(out)


# =============================================================================
# Main Model
# =============================================================================

class Enformer(PreTrainedModel):
    """
    Enformer model for gene expression prediction from DNA sequences.

    The model architecture consists of:
    1. Stem: Conv1d + residual conv block + attention pooling
    2. Convolutional tower: Multiple stages of conv blocks with attention pooling
    3. Transformer: Self-attention blocks with relative positional encoding
    4. Target cropping: Center crop to target length
    5. Final pointwise: Expand dimension with conv block
    6. Output heads: Linear projections for different prediction tasks

    Attributes:
        dim: Hidden dimension.
        stem: Initial convolution and pooling.
        conv_tower: Convolutional downsampling tower.
        transformer: Transformer blocks.
        crop_final: Target length cropping.
        final_pointwise: Final convolutional expansion.
        _heads: Output prediction heads.
    """

    config_class = EnformerConfig
    base_model_prefix = "enformer"

    @staticmethod
    def from_hparams(**kwargs) -> "Enformer":
        """Create Enformer from hyperparameters."""
        return Enformer(EnformerConfig(**kwargs))

    def __init__(self, config: EnformerConfig) -> None:
        """
        Initialize the Enformer model.

        Args:
            config: Model configuration.
        """
        super().__init__(config)
        self.dim = config.dim
        half_dim = config.dim // 2
        twice_dim = config.dim * 2

        # Stem: Initial convolution and pooling
        self.stem = nn.Sequential(
            nn.Conv1d(4, half_dim, 15, padding=7),
            Residual(ConvBlock(half_dim)),
            AttentionPool(half_dim, pool_size=2),
        )

        # Convolutional tower: Exponential downsampling
        filter_list = exponential_linspace_int(
            half_dim,
            config.dim,
            num=(config.num_downsamples - 1),
            divisible_by=config.dim_divisible_by,
        )
        filter_list = [half_dim, *filter_list]

        conv_layers = []
        for dim_in, dim_out in zip(filter_list[:-1], filter_list[1:]):
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size=5),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                AttentionPool(dim_out, pool_size=2),
            ))

        self.conv_tower = nn.Sequential(*conv_layers)

        # TensorFlow gamma positions flag
        use_tf_gamma = config.use_tf_gamma
        self.use_tf_gamma = use_tf_gamma

        # Transformer blocks
        transformer = []
        for _ in range(config.depth):
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(config.dim),
                    Attention(
                        config.dim,
                        heads=config.heads,
                        dim_key=config.attn_dim_key,
                        dim_value=config.dim // config.heads,
                        dropout=config.attn_dropout,
                        pos_dropout=config.pos_dropout,
                        num_rel_pos_features=config.dim // config.heads,
                        use_tf_gamma=use_tf_gamma,
                    ),
                    nn.Dropout(config.dropout_rate),
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(config.dim),
                    nn.Linear(config.dim, config.dim * 2),
                    nn.Dropout(config.dropout_rate),
                    nn.ReLU(),
                    nn.Linear(config.dim * 2, config.dim),
                    nn.Dropout(config.dropout_rate),
                )),
            ))

        self.transformer = nn.Sequential(*transformer)

        # Target cropping
        self.target_length = config.target_length
        self.crop_final = TargetLengthCrop(config.target_length)

        # Final pointwise expansion
        self.final_pointwise = nn.Sequential(
            Rearrange('b n d -> b d n'),
            ConvBlock(filter_list[-1], twice_dim, 1),
            Rearrange('b d n -> b n d'),
            nn.Dropout(config.dropout_rate / 8),
            GELU(),
        )

        # Create trunk sequential module
        self._trunk = nn.Sequential(
            Rearrange('b n d -> b d n'),
            self.stem,
            self.conv_tower,
            Rearrange('b d n -> b n d'),
            self.transformer,
            self.crop_final,
            self.final_pointwise,
        )

        # Create final heads for human and mouse
        self.add_heads(**config.output_heads)

        # Gradient checkpointing flag
        self.use_checkpointing = config.use_checkpointing

    def add_heads(self, **kwargs: int) -> None:
        """
        Add output prediction heads.

        Args:
            **kwargs: Mapping of head names to number of output tracks.
        """
        self.output_heads = kwargs

        self._heads = nn.ModuleDict(map_values(
            lambda features: nn.Sequential(
                nn.Linear(self.dim * 2, features),
                nn.Softplus(),
            ),
            kwargs,
        ))

    def set_target_length(self, target_length: int) -> None:
        """
        Set the target output length.

        Args:
            target_length: New target length for cropping.
        """
        crop_module = self._trunk[-2]
        crop_module.target_length = target_length

    @property
    def trunk(self) -> nn.Sequential:
        """Get the trunk (everything except output heads)."""
        return self._trunk

    @property
    def heads(self) -> nn.ModuleDict:
        """Get the output heads."""
        return self._heads

    def trunk_checkpointed(self, x: Tensor) -> Tensor:
        """
        Forward through trunk with gradient checkpointing.

        Args:
            x: Input tensor.

        Returns:
            Trunk output tensor.
        """
        x = rearrange(x, 'b n d -> b d n')
        x = self.stem(x)
        x = self.conv_tower(x)
        x = rearrange(x, 'b d n -> b n d')
        x = checkpoint_sequential(self.transformer, len(self.transformer), x)
        x = self.crop_final(x)
        x = self.final_pointwise(x)
        return x

    def forward(
        self,
        x: Tensor | list[str],
        target: Tensor | None = None,
        return_corr_coef: bool = False,
        return_embeddings: bool = False,
        return_only_embeddings: bool = False,
        head: str | None = None,
        target_length: int | None = None,
    ) -> Tensor | dict[str, Tensor] | tuple[Tensor | dict[str, Tensor], Tensor]:
        """
        Forward pass through the Enformer model.

        Args:
            x: Input sequences. Can be:
                - List of DNA strings
                - Tensor of sequence indices (long)
                - Tensor of one-hot encodings (float)
            target: Optional target tensor for loss computation.
            return_corr_coef: If True and target provided, return correlation.
            return_embeddings: If True, also return embeddings.
            return_only_embeddings: If True, return only embeddings.
            head: Which output head to use ('human', 'mouse', etc.).
            target_length: Override target length for cropping.

        Returns:
            Depending on arguments:
                - Dictionary of predictions from all heads
                - Predictions from single head (if head specified)
                - Embeddings (if return_only_embeddings)
                - Tuple of (predictions, embeddings) (if return_embeddings)
                - Loss value (if target provided)
                - Correlation coefficient (if target and return_corr_coef)
        """
        # Handle different input types
        if isinstance(x, list):
            x = str_to_one_hot(x)
        elif isinstance(x, Tensor) and x.dtype == torch.long:
            x = seq_indices_to_one_hot(x)

        x = x.to(self.device)

        # Handle unbatched input
        no_batch = x.ndim == 2
        if no_batch:
            x = rearrange(x, '... -> () ...')

        # Set target length if specified
        if exists(target_length):
            self.set_target_length(target_length)

        # Forward through trunk
        trunk_fn = self.trunk_checkpointed if self.use_checkpointing else self._trunk
        x = trunk_fn(x)

        # Remove batch dimension if input was unbatched
        if no_batch:
            x = rearrange(x, '() ... -> ...')

        # Return embeddings only if requested
        if return_only_embeddings:
            return x

        # Apply output heads
        out = map_values(lambda fn: fn(x), self._heads)

        # Select specific head if requested
        if exists(head):
            assert head in self._heads, f"Head '{head}' not found in {list(self._heads.keys())}"
            out = out[head]

        # Compute loss if target provided
        if exists(target):
            assert exists(head), "Head must be specified when computing loss with targets"

            if return_corr_coef:
                return pearson_corr_coef(out, target)

            return poisson_loss(out, target)

        # Return embeddings alongside predictions if requested
        if return_embeddings:
            return out, x

        return out


# =============================================================================
# Pretrained Loading
# =============================================================================

def from_pretrained(
    name: str,
    use_tf_gamma: bool | None = None,
    **kwargs,
) -> Enformer:
    """
    Load a pretrained Enformer model.

    Args:
        name: HuggingFace model name (e.g., 'EleutherAI/enformer-official-rough').
        use_tf_gamma: Whether to use TensorFlow gamma positions.
            Defaults to True for the official model.
        **kwargs: Additional arguments passed to from_pretrained.

    Returns:
        Pretrained Enformer model.
    """
    enformer = Enformer.from_pretrained(name, **kwargs)

    if name == 'EleutherAI/enformer-official-rough':
        use_tf_gamma = default(use_tf_gamma, True)

        for module in enformer.modules():
            if isinstance(module, Attention):
                module.use_tf_gamma = use_tf_gamma

    return enformer
