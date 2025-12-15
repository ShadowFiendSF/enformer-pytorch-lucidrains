"""
Fine-tuning utilities for Enformer.

This module provides wrapper classes and utilities for fine-tuning
the Enformer model on downstream tasks, with both standalone PyTorch
and PyTorch Lightning compatible implementations.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn, einsum, Tensor

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from enformer_pytorch.modeling_enformer import Enformer, poisson_loss

try:
    from discrete_key_value_bottleneck_pytorch import DiscreteKeyValueBottleneck
    HAS_BOTTLENECK = True
except ImportError:
    HAS_BOTTLENECK = False


# =============================================================================
# Helper Functions
# =============================================================================

def exists(val: Any) -> bool:
    """Check if a value exists (is not None)."""
    return val is not None


def default(val: Any, d: Any) -> Any:
    """Return value if it exists, otherwise return default."""
    return val if exists(val) else d


@contextmanager
def null_context():
    """Context manager that does nothing."""
    yield


def Sequential(*modules: nn.Module | None) -> nn.Sequential:
    """Create Sequential from modules, filtering out None values."""
    return nn.Sequential(*filter(exists, modules))


# =============================================================================
# Layer Freezing Utilities
# =============================================================================

def set_module_requires_grad_(module: nn.Module, requires_grad: bool) -> None:
    """
    Set requires_grad for all parameters in a module.

    Args:
        module: The module to modify.
        requires_grad: Whether parameters should require gradients.
    """
    for param in module.parameters():
        param.requires_grad = requires_grad


def freeze_all_layers_(module: nn.Module) -> None:
    """
    Freeze all layers in a module (disable gradients).

    Args:
        module: The module to freeze.
    """
    set_module_requires_grad_(module, False)


def unfreeze_all_layers_(module: nn.Module) -> None:
    """
    Unfreeze all layers in a module (enable gradients).

    Args:
        module: The module to unfreeze.
    """
    set_module_requires_grad_(module, True)


def freeze_batchnorms_(model: nn.Module) -> None:
    """
    Freeze all batch normalization layers in a model.

    Sets batch norm layers to eval mode and disables gradient computation
    for their parameters.

    Args:
        model: The model containing batch normalization layers.
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.SyncBatchNorm)):
            module.eval()
            module.track_running_stats = False
            set_module_requires_grad_(module, False)


def freeze_all_but_layernorms_(model: nn.Module) -> None:
    """
    Freeze all layers except layer normalization layers.

    This is useful for fine-tuning where only the normalization
    statistics should be adapted.

    Args:
        model: The model to partially freeze.
    """
    for module in model.modules():
        is_layernorm = isinstance(module, nn.LayerNorm)
        set_module_requires_grad_(module, is_layernorm)


def freeze_all_but_last_n_layers_(enformer: Enformer, n: int) -> None:
    """
    Freeze all layers except the last n transformer blocks.

    This is useful for gradual unfreezing during fine-tuning.

    Args:
        enformer: The Enformer model to partially freeze.
        n: Number of transformer blocks to keep trainable.

    Raises:
        AssertionError: If model is not an Enformer instance.
    """
    assert isinstance(enformer, Enformer), "Model must be an Enformer instance"

    freeze_all_layers_(enformer)

    transformer_blocks = enformer.transformer
    for module in transformer_blocks[-n:]:
        set_module_requires_grad_(module, True)


# =============================================================================
# Embedding Extraction
# =============================================================================

def get_enformer_embeddings(
    model: Enformer,
    seq: Tensor,
    freeze: bool = False,
    train_layernorms_only: bool = False,
    train_last_n_layers_only: int | None = None,
    enformer_kwargs: dict[str, Any] | None = None,
) -> Tensor:
    """
    Extract embeddings from Enformer with optional freezing strategies.

    This function provides flexible control over which parts of the model
    are trained during fine-tuning.

    Args:
        model: The Enformer model to extract embeddings from.
        seq: Input sequence tensor.
        freeze: If True, completely freeze the model and detach embeddings.
        train_layernorms_only: If True, only train layer normalization layers.
        train_last_n_layers_only: If set, only train the last n transformer blocks.
        enformer_kwargs: Additional keyword arguments for the forward pass.

    Returns:
        Embedding tensor of shape (batch, target_length, dim * 2).

    Raises:
        AssertionError: If conflicting freeze options are specified.
    """
    enformer_kwargs = enformer_kwargs or {}

    # Apply freezing strategy
    freeze_batchnorms_(model)

    if train_layernorms_only:
        assert not freeze, (
            "Cannot train layernorms while also freezing the entire model"
        )
        freeze_all_but_layernorms_(model)

    if exists(train_last_n_layers_only):
        assert not freeze, (
            "Cannot train last N layers while also freezing the entire model"
        )
        freeze_all_but_last_n_layers_(model, train_last_n_layers_only)

    # Select context manager based on freeze setting
    context_manager = torch.no_grad() if freeze else null_context()

    with context_manager:
        embeddings = model(seq, return_only_embeddings=True, **enformer_kwargs)

        if freeze:
            embeddings = embeddings.detach()

    return embeddings


# =============================================================================
# Fine-tuning Wrapper Classes
# =============================================================================

class HeadAdapterWrapper(nn.Module):
    """
    Wrapper that adds a new prediction head on top of Enformer embeddings.

    This class freezes the Enformer backbone and trains a new linear head
    for downstream prediction tasks.

    Attributes:
        enformer: The underlying Enformer model.
        to_tracks: The new prediction head.
        post_transformer_embed: Whether to use pre-pointwise embeddings.
        auto_set_target_length: Whether to automatically set target length.
    """

    def __init__(
        self,
        enformer: Enformer,
        num_tracks: int,
        post_transformer_embed: bool = False,
        discrete_key_value_bottleneck: bool = False,
        bottleneck_num_memories: int = 256,
        bottleneck_num_codebooks: int = 4,
        bottleneck_decay: float = 0.9,
        transformer_embed_fn: nn.Module | None = None,
        output_activation: nn.Module | None = None,
        auto_set_target_length: bool = True,
    ) -> None:
        """
        Initialize the head adapter wrapper.

        Args:
            enformer: The Enformer model to wrap.
            num_tracks: Number of output tracks for the new head.
            post_transformer_embed: If True, take embeddings after transformer
                instead of after final pointwise convolution.
            discrete_key_value_bottleneck: If True, add a discrete bottleneck layer.
            bottleneck_num_memories: Number of memory slots for bottleneck.
            bottleneck_num_codebooks: Number of codebooks for bottleneck.
            bottleneck_decay: EMA decay for bottleneck.
            transformer_embed_fn: Optional transform to apply to embeddings.
            output_activation: Activation for output (default: Softplus).
            auto_set_target_length: Whether to auto-adjust target length.

        Raises:
            AssertionError: If enformer is not an Enformer instance.
        """
        super().__init__()
        assert isinstance(enformer, Enformer), "Must provide an Enformer model"

        enformer_hidden_dim = enformer.dim * (1 if post_transformer_embed else 2)

        self.discrete_key_value_bottleneck = discrete_key_value_bottleneck

        if discrete_key_value_bottleneck:
            if not HAS_BOTTLENECK:
                raise ImportError(
                    "discrete-key-value-bottleneck-pytorch is required for bottleneck"
                )
            enformer = DiscreteKeyValueBottleneck(
                encoder=enformer,
                dim=enformer_hidden_dim,
                num_memory_codebooks=bottleneck_num_codebooks,
                num_memories=bottleneck_num_memories,
                dim_memory=enformer_hidden_dim // bottleneck_num_codebooks,
                decay=bottleneck_decay,
            )

        self.post_transformer_embed = post_transformer_embed
        self.enformer = enformer
        self.auto_set_target_length = auto_set_target_length

        if post_transformer_embed:
            self.enformer = deepcopy(enformer)
            self.enformer._trunk[-1] = nn.Identity()
            self.enformer.final_pointwise = nn.Identity()

        # Build embedding transform pipeline
        if transformer_embed_fn is None:
            transformer_embed_fn = nn.Identity()

        self.post_embed_transform = Sequential(
            transformer_embed_fn,
            nn.LayerNorm(enformer_hidden_dim) if post_transformer_embed else None,
        )

        # Build output head
        if output_activation is None:
            output_activation = nn.Softplus()

        self.to_tracks = Sequential(
            nn.Linear(enformer_hidden_dim, num_tracks),
            output_activation,
        )

    def forward(
        self,
        seq: Tensor,
        target: Tensor | None = None,
        freeze_enformer: bool = False,
        finetune_enformer_ln_only: bool = False,
        finetune_last_n_layers_only: int | None = None,
    ) -> Tensor:
        """
        Forward pass through the model.

        Args:
            seq: Input sequence tensor.
            target: Optional target tensor for loss computation.
            freeze_enformer: Whether to freeze Enformer during this pass.
            finetune_enformer_ln_only: Whether to only train layer norms.
            finetune_last_n_layers_only: Number of transformer blocks to train.

        Returns:
            Predictions tensor or loss value if target is provided.
        """
        enformer_kwargs = {}

        if exists(target) and self.auto_set_target_length:
            enformer_kwargs["target_length"] = target.shape[-2]

        if self.discrete_key_value_bottleneck:
            embeddings = self.enformer(
                seq, return_only_embeddings=True, **enformer_kwargs
            )
        else:
            embeddings = get_enformer_embeddings(
                self.enformer,
                seq,
                freeze=freeze_enformer,
                train_layernorms_only=finetune_enformer_ln_only,
                train_last_n_layers_only=finetune_last_n_layers_only,
                enformer_kwargs=enformer_kwargs,
            )

        embeddings = self.post_embed_transform(embeddings)
        predictions = self.to_tracks(embeddings)

        if not exists(target):
            return predictions

        return poisson_loss(predictions, target)


class ContextAdapterWrapper(nn.Module):
    """
    Wrapper that conditions predictions on context embeddings via hypernetwork.

    This class projects context embeddings into the weights and biases of
    the final prediction layer, allowing context-dependent predictions.

    Attributes:
        enformer: The underlying Enformer model.
        to_context_weights: Projection for context to weights.
        to_context_bias: Projection for context to bias.
    """

    def __init__(
        self,
        enformer: Enformer,
        context_dim: int,
        discrete_key_value_bottleneck: bool = False,
        bottleneck_num_memories: int = 256,
        bottleneck_num_codebooks: int = 4,
        bottleneck_decay: float = 0.9,
        auto_set_target_length: bool = True,
        output_activation: nn.Module | None = None,
    ) -> None:
        """
        Initialize the context adapter wrapper.

        Args:
            enformer: The Enformer model to wrap.
            context_dim: Dimension of context embeddings.
            discrete_key_value_bottleneck: Whether to use discrete bottleneck.
            bottleneck_num_memories: Number of memory slots.
            bottleneck_num_codebooks: Number of codebooks.
            bottleneck_decay: EMA decay for bottleneck.
            auto_set_target_length: Whether to auto-adjust target length.
            output_activation: Output activation (default: Softplus).

        Raises:
            AssertionError: If enformer is not an Enformer instance.
        """
        super().__init__()
        assert isinstance(enformer, Enformer), "Must provide an Enformer model"

        enformer_hidden_dim = enformer.dim * 2

        self.discrete_key_value_bottleneck = discrete_key_value_bottleneck

        if discrete_key_value_bottleneck:
            if not HAS_BOTTLENECK:
                raise ImportError(
                    "discrete-key-value-bottleneck-pytorch is required for bottleneck"
                )
            enformer = DiscreteKeyValueBottleneck(
                encoder=enformer,
                dim=enformer_hidden_dim,
                num_memory_codebooks=bottleneck_num_codebooks,
                num_memories=bottleneck_num_memories,
                dim_memory=enformer_hidden_dim // bottleneck_num_codebooks,
                decay=bottleneck_decay,
            )

        self.enformer = enformer
        self.auto_set_target_length = auto_set_target_length

        # Hypernetwork projections
        self.to_context_weights = nn.Parameter(
            torch.randn(context_dim, enformer_hidden_dim)
        )
        self.to_context_bias = nn.Parameter(torch.randn(context_dim))

        self.activation = default(output_activation, nn.Softplus())

    def forward(
        self,
        seq: Tensor,
        context: Tensor,
        target: Tensor | None = None,
        freeze_enformer: bool = False,
        finetune_enformer_ln_only: bool = False,
        finetune_last_n_layers_only: int | None = None,
    ) -> Tensor:
        """
        Forward pass with context conditioning.

        Args:
            seq: Input sequence tensor.
            context: Context tensor of shape (num_tracks, context_dim).
            target: Optional target tensor for loss computation.
            freeze_enformer: Whether to freeze Enformer during this pass.
            finetune_enformer_ln_only: Whether to only train layer norms.
            finetune_last_n_layers_only: Number of transformer blocks to train.

        Returns:
            Predictions tensor or loss value if target is provided.
        """
        enformer_kwargs = {}

        if exists(target) and self.auto_set_target_length:
            enformer_kwargs["target_length"] = target.shape[-2]

        if self.discrete_key_value_bottleneck:
            embeddings = self.enformer(
                seq, return_only_embeddings=True, **enformer_kwargs
            )
        else:
            embeddings = get_enformer_embeddings(
                self.enformer,
                seq,
                freeze=freeze_enformer,
                train_layernorms_only=finetune_enformer_ln_only,
                train_last_n_layers_only=finetune_last_n_layers_only,
                enformer_kwargs=enformer_kwargs,
            )

        # Generate weights and bias from context
        weights = einsum("t d, d e -> t e", context, self.to_context_weights)
        bias = einsum("t d, d -> t", context, self.to_context_bias)

        # Apply hypernetwork-generated linear layer
        predictions = einsum("b n d, t d -> b n t", embeddings, weights) + bias
        predictions = self.activation(predictions)

        if not exists(target):
            return predictions

        return poisson_loss(predictions, target)


class ContextAttentionAdapterWrapper(nn.Module):
    """
    Wrapper that aggregates context via cross-attention for conditioning.

    This class uses cross-attention to aggregate information from context
    tokens, enabling more sophisticated context-dependent predictions.

    Attributes:
        enformer: The underlying Enformer model.
        query_norm: Layer normalization for queries.
        key_values_norm: Layer normalization for key/values.
        to_queries: Linear projection for queries.
        to_key_values: Linear projection for keys and values.
        to_out: Output projection.
        to_pred: Final prediction head.
    """

    def __init__(
        self,
        enformer: Enformer,
        context_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        discrete_key_value_bottleneck: bool = False,
        bottleneck_num_memories: int = 256,
        bottleneck_num_codebooks: int = 4,
        bottleneck_decay: float = 0.9,
        auto_set_target_length: bool = True,
        output_activation: nn.Module | None = None,
    ) -> None:
        """
        Initialize the context attention adapter wrapper.

        Args:
            enformer: The Enformer model to wrap.
            context_dim: Dimension of context embeddings.
            heads: Number of attention heads.
            dim_head: Dimension per attention head.
            discrete_key_value_bottleneck: Whether to use discrete bottleneck.
            bottleneck_num_memories: Number of memory slots.
            bottleneck_num_codebooks: Number of codebooks.
            bottleneck_decay: EMA decay for bottleneck.
            auto_set_target_length: Whether to auto-adjust target length.
            output_activation: Output activation (default: Softplus).

        Raises:
            AssertionError: If enformer is not an Enformer instance.
        """
        super().__init__()
        assert isinstance(enformer, Enformer), "Must provide an Enformer model"

        enformer_hidden_dim = enformer.dim * 2

        self.discrete_key_value_bottleneck = discrete_key_value_bottleneck

        if discrete_key_value_bottleneck:
            if not HAS_BOTTLENECK:
                raise ImportError(
                    "discrete-key-value-bottleneck-pytorch is required for bottleneck"
                )
            enformer = DiscreteKeyValueBottleneck(
                encoder=enformer,
                dim=enformer_hidden_dim,
                num_memory_codebooks=bottleneck_num_codebooks,
                num_memories=bottleneck_num_memories,
                dim_memory=enformer_hidden_dim // bottleneck_num_codebooks,
                decay=bottleneck_decay,
            )

        self.enformer = enformer
        self.auto_set_target_length = auto_set_target_length

        # Cross-attention components
        self.query_norm = nn.LayerNorm(enformer_hidden_dim)
        self.key_values_norm = nn.LayerNorm(context_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads
        inner_dim = heads * dim_head

        self.to_queries = nn.Linear(enformer_hidden_dim, inner_dim, bias=False)

        # Null key/value for positions without context
        self.null_key = nn.Parameter(torch.randn(inner_dim))
        self.null_value = nn.Parameter(torch.randn(inner_dim))

        self.to_key_values = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, enformer_hidden_dim)

        # Prediction head
        if output_activation is None:
            output_activation = nn.Softplus()

        self.to_pred = Sequential(
            nn.Linear(enformer_hidden_dim, 1),
            Rearrange("b c ... 1 -> b ... c"),
            output_activation,
        )

    def forward(
        self,
        seq: Tensor,
        context: Tensor,
        context_mask: Tensor | None = None,
        target: Tensor | None = None,
        freeze_enformer: bool = False,
        finetune_enformer_ln_only: bool = False,
        finetune_last_n_layers_only: int | None = None,
    ) -> Tensor:
        """
        Forward pass with context attention.

        Dimension notation:
            b - batch size
            n - sequence length (Enformer output)
            c - number of contexts (tracks)
            d - hidden dimension
            i - query sequence length
            j - key/value sequence length
            h - attention heads

        Args:
            seq: Input sequence tensor.
            context: Context tensor of shape (batch, seq, context_dim) or
                (batch, context_dim).
            context_mask: Optional boolean mask for context tokens.
            target: Optional target tensor for loss computation.
            freeze_enformer: Whether to freeze Enformer during this pass.
            finetune_enformer_ln_only: Whether to only train layer norms.
            finetune_last_n_layers_only: Number of transformer blocks to train.

        Returns:
            Predictions tensor or loss value if target is provided.
        """
        h = self.heads

        enformer_kwargs = {}

        if exists(target) and self.auto_set_target_length:
            enformer_kwargs["target_length"] = target.shape[-2]

        if self.discrete_key_value_bottleneck:
            embeddings = self.enformer(
                seq, return_only_embeddings=True, **enformer_kwargs
            )
        else:
            embeddings = get_enformer_embeddings(
                self.enformer,
                seq,
                freeze=freeze_enformer,
                train_layernorms_only=finetune_enformer_ln_only,
                train_last_n_layers_only=finetune_last_n_layers_only,
                enformer_kwargs=enformer_kwargs,
            )

        # Ensure context has sequence dimension
        if context.ndim == 2:
            context = rearrange(context, "b d -> b 1 d")

        # Compute queries, keys, and values
        q = self.to_queries(self.query_norm(embeddings))
        k, v = self.to_key_values(self.key_values_norm(context)).chunk(2, dim=-1)

        # Prepend null key/value
        batch_size = context.shape[0]
        null_k = repeat(self.null_key, "d -> b 1 d", b=batch_size)
        null_v = repeat(self.null_value, "d -> b 1 d", b=batch_size)

        k = torch.cat((null_k, k), dim=1)
        v = torch.cat((null_v, v), dim=1)

        # Split heads
        q, k, v = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=h),
            (q, k, v),
        )

        # Compute attention scores
        sim = einsum("b h i d, c h j d -> b c h i j", q, k) * self.scale

        # Apply masking if provided
        if exists(context_mask):
            context_mask = F.pad(context_mask, (1, 0), value=True)
            context_mask = rearrange(context_mask, "b j -> b 1 1 1 j")
            sim = sim.masked_fill(~context_mask, -torch.finfo(sim.dtype).max)

        # Attention weights
        attn = sim.softmax(dim=-1)

        # Aggregate values
        out = einsum("b c h i j, c h j d -> b c h i d", attn, v)
        out = rearrange(out, "b c h n d -> b c n (h d)", h=h)

        # Project output
        branch_out = self.to_out(out)

        # Residual connection
        embeddings = embeddings + branch_out

        # Final prediction
        predictions = self.to_pred(embeddings)

        if not exists(target):
            return predictions

        return poisson_loss(predictions, target)
