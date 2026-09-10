"""Mask-aware graph encoder for padded static graph batches.

Source project: TopSHD.
Source path: audited GraphAE encoder and padded adjacency handling documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: canonical GraphBatch masks, normalized dense message summaries,
masked mean pooling, and optional dataset-level conditioning.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from topogenfound.data.graph_batch import GraphBatch


class MaskedGraphEncoder(nn.Module):
    """Encode padded graphs while making padding numerically unobservable."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dataset_embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        for name, value in {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "latent_dim": latent_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(dataset_embedding_dim, int)
            or isinstance(dataset_embedding_dim, bool)
            or dataset_embedding_dim < 0
        ):
            raise ValueError("dataset_embedding_dim must be a nonnegative integer")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dataset_embedding_dim = dataset_embedding_dim
        self.feature_projection = nn.Linear(input_dim, hidden_dim)
        self.message_update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        graph_dim = hidden_dim + dataset_embedding_dim
        self.mu_head = nn.Linear(graph_dim, latent_dim)
        self.logvar_head = nn.Linear(graph_dim, latent_dim)

    def forward(
        self, batch: GraphBatch, dataset_embedding: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return Gaussian mean/log-variance for each graph in ``batch``."""

        if batch.node_features.shape[-1] != self.input_dim:
            raise ValueError(
                f"node feature width must be {self.input_dim}, got {batch.node_features.shape[-1]}"
            )
        node_mask = batch.node_mask
        edge_mask = batch.edge_mask
        features = batch.node_features.masked_fill(~node_mask.unsqueeze(-1), 0.0)
        adjacency = batch.adjacency.masked_fill(~edge_mask, 0.0)
        hidden = self.feature_projection(features)
        hidden = hidden.masked_fill(~node_mask.unsqueeze(-1), 0.0)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        messages = torch.matmul(adjacency, hidden) / degree
        node_states = self.message_update(torch.cat((hidden, messages), dim=-1))
        node_states = node_states.masked_fill(~node_mask.unsqueeze(-1), 0.0)
        counts = node_mask.sum(dim=1, keepdim=True).clamp_min(1).to(node_states.dtype)
        pooled = node_states.sum(dim=1) / counts

        if self.dataset_embedding_dim:
            if dataset_embedding is None or dataset_embedding.shape != (
                batch.adjacency.shape[0],
                self.dataset_embedding_dim,
            ):
                raise ValueError(
                    f"dataset_embedding must have shape [B,{self.dataset_embedding_dim}]"
                )
            pooled = torch.cat((pooled, dataset_embedding.to(pooled.device)), dim=-1)
        elif dataset_embedding is not None:
            raise ValueError(
                "dataset_embedding was provided but encoder context dimension is zero"
            )
        return self.mu_head(pooled), self.logvar_head(pooled)



def _masked_moment_pool(
    node_states: Tensor,
    node_mask: Tensor,
) -> Tensor:
    """Graph readout retaining location and dispersion.

    Returns concatenated masked mean, standard deviation,
    and maximum. Padding is strictly unobservable.
    """

    if node_states.ndim != 3:
        raise ValueError(
            "node_states must have shape [B,N,H]"
        )

    if (
        node_mask.ndim != 2
        or node_mask.shape
        != node_states.shape[:2]
        or node_mask.dtype
        != torch.bool
    ):
        raise ValueError(
            "node_mask must be boolean [B,N]"
        )

    mask = node_mask.unsqueeze(
        -1
    )

    counts = (
        node_mask.sum(
            dim=1,
            keepdim=True,
        )
        .clamp_min(1)
        .to(
            dtype=node_states.dtype
        )
    )

    safe = node_states.masked_fill(
        ~mask,
        0.0,
    )

    mean = (
        safe.sum(
            dim=1
        )
        / counts
    )

    centered = (
        node_states
        - mean.unsqueeze(1)
    ).masked_fill(
        ~mask,
        0.0,
    )

    variance = (
        centered.square().sum(
            dim=1
        )
        / counts
    )

    std = torch.sqrt(
        variance.clamp_min(
            1e-8
        )
    )

    negative_inf = torch.finfo(
        node_states.dtype
    ).min

    maximum = (
        node_states
        .masked_fill(
            ~mask,
            negative_inf,
        )
        .max(
            dim=1
        )
        .values
    )

    pooled = torch.cat(
        (
            mean,
            std,
            maximum,
        ),
        dim=-1,
    )

    if not torch.isfinite(
        pooled
    ).all():
        raise ValueError(
            "moment pooling produced nonfinite values"
        )

    return pooled


class MomentGraphEncoder(nn.Module):
    """Structure-preserving graph encoder with moment readout.

    The message-passing body intentionally matches
    MaskedGraphEncoder.  R5.8 changes only the graph-level
    readout from masked mean to mean/std/max so the experiment
    isolates the readout bottleneck.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dataset_embedding_dim: int = 0,
    ) -> None:
        super().__init__()

        for name, value in {
            "input_dim":
            input_dim,

            "hidden_dim":
            hidden_dim,

            "latent_dim":
            latent_dim,
        }.items():
            if (
                not isinstance(
                    value,
                    int,
                )
                or isinstance(
                    value,
                    bool,
                )
                or value < 1
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if (
            not isinstance(
                dataset_embedding_dim,
                int,
            )
            or isinstance(
                dataset_embedding_dim,
                bool,
            )
            or dataset_embedding_dim
            < 0
        ):
            raise ValueError(
                "dataset_embedding_dim must be "
                "a nonnegative integer"
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.dataset_embedding_dim = (
            dataset_embedding_dim
        )

        self.feature_projection = nn.Linear(
            input_dim,
            hidden_dim,
        )

        # Keep the legacy message body unchanged.
        self.message_update = nn.Sequential(
            nn.Linear(
                2 * hidden_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.SiLU(),
        )

        graph_dim = (
            3 * hidden_dim
            + dataset_embedding_dim
        )

        self.mu_head = nn.Linear(
            graph_dim,
            latent_dim,
        )

        self.logvar_head = nn.Linear(
            graph_dim,
            latent_dim,
        )

    def forward(
        self,
        batch: GraphBatch,
        dataset_embedding: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:

        if (
            batch.node_features.shape[-1]
            != self.input_dim
        ):
            raise ValueError(
                "unexpected node feature width"
            )

        node_mask = batch.node_mask
        edge_mask = batch.edge_mask

        features = (
            batch.node_features
            .masked_fill(
                ~node_mask.unsqueeze(-1),
                0.0,
            )
        )

        adjacency = (
            batch.adjacency
            .masked_fill(
                ~edge_mask,
                0.0,
            )
        )

        hidden = self.feature_projection(
            features
        )

        hidden = hidden.masked_fill(
            ~node_mask.unsqueeze(-1),
            0.0,
        )

        degree = (
            adjacency.sum(
                dim=-1,
                keepdim=True,
            )
            .clamp_min(1.0)
        )

        messages = (
            torch.matmul(
                adjacency,
                hidden,
            )
            / degree
        )

        node_states = (
            self.message_update(
                torch.cat(
                    (
                        hidden,
                        messages,
                    ),
                    dim=-1,
                )
            )
        )

        node_states = (
            node_states
            .masked_fill(
                ~node_mask.unsqueeze(-1),
                0.0,
            )
        )

        pooled = _masked_moment_pool(
            node_states,
            node_mask,
        )

        if self.dataset_embedding_dim:
            expected = (
                batch.adjacency.shape[0],
                self.dataset_embedding_dim,
            )

            if (
                dataset_embedding is None
                or dataset_embedding.shape
                != expected
            ):
                raise ValueError(
                    "invalid dataset embedding"
                )

            pooled = torch.cat(
                (
                    pooled,
                    dataset_embedding.to(
                        pooled.device
                    ),
                ),
                dim=-1,
            )

        elif dataset_embedding is not None:
            raise ValueError(
                "dataset embedding was supplied "
                "to an unconditional encoder"
            )

        return (
            self.mu_head(
                pooled
            ),
            self.logvar_head(
                pooled
            ),
        )
