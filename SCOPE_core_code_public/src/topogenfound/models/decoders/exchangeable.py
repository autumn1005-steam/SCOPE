"""Permutation-exchangeable graph decoder for TopoRouter R8.

No persistent node identity or fixed node query exists.
Node roles are instantiated from IID noise, while training supervision
is permutation-invariant structural topology.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


MASK_LOGIT = -20.0
SIGNATURE_DIM = 22


@dataclass(frozen=True)
class ExchangeableDecoderConfig:

    latent_dim: int
    max_nodes: int

    node_noise_dim: int = 16
    context_dim: int = 48
    node_hidden_dim: int = 32
    pair_hidden_dim: int = 64

    def __post_init__(
        self,
    ) -> None:

        for name in (
            "latent_dim",
            "max_nodes",
            "node_noise_dim",
            "context_dim",
            "node_hidden_dim",
            "pair_hidden_dim",
        ):
            value = getattr(
                self,
                name,
            )

            if (
                isinstance(
                    value,
                    bool,
                )
                or not isinstance(
                    value,
                    int,
                )
                or value < 1
            ):
                raise ValueError(
                    f"{name} must be "
                    "a positive integer"
                )

        if self.max_nodes < 2:
            raise ValueError(
                "max_nodes must be >= 2"
            )


class ExchangeableTopologyDecoder(nn.Module):

    def __init__(
        self,
        config:
        ExchangeableDecoderConfig,
    ) -> None:

        super().__init__()

        self.config = config

        # Explicit node-count context; no learned node identity.
        self.context = nn.Sequential(
            nn.Linear(
                config.latent_dim + 2,
                config.context_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(
                config.context_dim
            ),
            nn.Linear(
                config.context_dim,
                config.context_dim,
            ),
            nn.SiLU(),
        )

        self.noise_encoder = nn.Sequential(
            nn.Linear(
                config.node_noise_dim,
                config.node_hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                config.node_hidden_dim,
                config.node_hidden_dim,
            ),
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(
                config.node_hidden_dim
                + config.context_dim,
                config.node_hidden_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(
                config.node_hidden_dim
            ),
            nn.Linear(
                config.node_hidden_dim,
                config.node_hidden_dim,
            ),
            nn.SiLU(),
        )

        pair_dim = (
            3
            * config.node_hidden_dim
            + config.context_dim
        )

        self.pair_mlp = nn.Sequential(
            nn.Linear(
                pair_dim,
                config.pair_hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                config.pair_hidden_dim,
                config.pair_hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                config.pair_hidden_dim,
                1,
            ),
        )

        self.density_head = nn.Sequential(
            nn.Linear(
                config.context_dim,
                config.pair_hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                config.pair_hidden_dim,
                1,
            ),
        )

    def forward(
        self,
        latent: Tensor,
        requested_num_nodes: Tensor,
        node_mask: Tensor,
        node_noise: Tensor,
    ) -> Tensor:

        cfg = self.config

        if (
            latent.ndim != 2
            or latent.shape[1]
            != cfg.latent_dim
        ):
            raise ValueError(
                "latent shape mismatch"
            )

        batch_size = len(
            latent
        )

        if (
            requested_num_nodes.shape
            != (
                batch_size,
            )
        ):
            raise ValueError(
                "requested_num_nodes "
                "must be [B]"
            )

        if (
            node_mask.shape
            != (
                batch_size,
                cfg.max_nodes,
            )
            or node_mask.dtype
            != torch.bool
        ):
            raise ValueError(
                "node_mask shape mismatch"
            )

        if (
            node_noise.shape
            != (
                batch_size,
                cfg.max_nodes,
                cfg.node_noise_dim,
            )
        ):
            raise ValueError(
                "node_noise shape mismatch"
            )

        counts = requested_num_nodes.to(
            device=latent.device,
            dtype=torch.long,
        )

        if (
            torch.any(
                counts < 2
            )
            or torch.any(
                counts > cfg.max_nodes
            )
        ):
            raise ValueError(
                "invalid node counts"
            )

        expected_mask = (
            torch.arange(
                cfg.max_nodes,
                device=latent.device,
            )
            .unsqueeze(0)
            <
            counts.unsqueeze(1)
        )

        if not torch.equal(
            node_mask.to(
                latent.device
            ),
            expected_mask,
        ):
            raise ValueError(
                "node mask must exactly "
                "match counts"
            )

        node_noise = node_noise.to(
            device=latent.device,
            dtype=latent.dtype,
        )

        count_float = counts.to(
            latent.dtype
        )

        size_features = torch.stack(
            (
                count_float
                / float(
                    cfg.max_nodes
                ),

                torch.log1p(
                    count_float
                )
                / math.log1p(
                    cfg.max_nodes
                ),
            ),
            dim=-1,
        )

        context = self.context(
            torch.cat(
                (
                    latent,
                    size_features,
                ),
                dim=-1,
            )
        )

        # Compute only the largest active block in this batch.
        active_max = int(
            counts.max().item()
        )

        active_noise = (
            node_noise[
                :,
                :active_max,
            ]
        )

        active_mask = (
            expected_mask[
                :,
                :active_max,
            ]
        )

        seed_state = (
            self.noise_encoder(
                active_noise
            )
        )

        expanded_context = (
            context[
                :,
                None,
                :,
            ]
            .expand(
                -1,
                active_max,
                -1,
            )
        )

        node_state = self.node_mlp(
            torch.cat(
                (
                    seed_state,
                    expanded_context,
                ),
                dim=-1,
            )
        )

        node_state = (
            node_state
            .masked_fill(
                ~active_mask[
                    :,
                    :,
                    None,
                ],
                0.0,
            )
        )

        left = node_state[
            :,
            :,
            None,
            :,
        ]

        right = node_state[
            :,
            None,
            :,
            :,
        ]

        pair_context = (
            context[
                :,
                None,
                None,
                :,
            ]
            .expand(
                -1,
                active_max,
                active_max,
                -1,
            )
        )

        pair_features = torch.cat(
            (
                left + right,
                torch.abs(
                    left - right
                ),
                left * right,
                pair_context,
            ),
            dim=-1,
        )

        logits = (
            self.pair_mlp(
                pair_features
            ).squeeze(
                -1
            )
            + self.density_head(
                context
            )[
                :,
                None,
            ]
        )

        logits = (
            0.5
            * (
                logits
                + logits.transpose(
                    1,
                    2,
                )
            )
        )

        valid = (
            active_mask[
                :,
                :,
                None,
            ]
            & active_mask[
                :,
                None,
                :,
            ]
        )

        diagonal = torch.eye(
            active_max,
            dtype=torch.bool,
            device=latent.device,
        )[
            None,
        ]

        valid = (
            valid
            & ~diagonal
        )

        logits = logits.masked_fill(
            ~valid,
            MASK_LOGIT,
        )

        output = latent.new_full(
            (
                batch_size,
                cfg.max_nodes,
                cfg.max_nodes,
            ),
            MASK_LOGIT,
        )

        output[
            :,
            :active_max,
            :active_max,
        ] = logits

        if not torch.isfinite(
            output
        ).all():
            raise FloatingPointError(
                "decoder produced "
                "nonfinite logits"
            )

        return output


def soft_topology_signature(
    probabilities: Tensor,
    node_mask: Tensor,
    num_nodes: Tensor,
) -> Tensor:
    """22-D differentiable permutation-invariant graph signature.

    Components:
      8 soft degree histogram bins
      degree mean/std/max
      edge density
      mean clustering
      triangle density
      wedge density
      transitivity
      first 6 normalized-Laplacian eigenvalues
    """

    if (
        probabilities.ndim != 3
        or probabilities.shape[1]
        != probabilities.shape[2]
    ):
        raise ValueError(
            "probabilities must be [B,N,N]"
        )

    batch_size, max_nodes, _ = (
        probabilities.shape
    )

    if (
        node_mask.shape
        != (
            batch_size,
            max_nodes,
        )
    ):
        raise ValueError(
            "node mask mismatch"
        )

    if (
        num_nodes.shape
        != (
            batch_size,
        )
    ):
        raise ValueError(
            "num_nodes mismatch"
        )

    p = (
        0.5
        * (
            probabilities
            + probabilities.transpose(
                1,
                2,
            )
        )
    )

    valid_pair = (
        node_mask[
            :,
            :,
            None,
        ]
        & node_mask[
            :,
            None,
            :,
        ]
    )

    diagonal = torch.eye(
        max_nodes,
        dtype=torch.bool,
        device=p.device,
    )[
        None,
    ]

    valid_pair = (
        valid_pair
        & ~diagonal
    )

    p = p.masked_fill(
        ~valid_pair,
        0.0,
    )

    degree = p.sum(
        dim=-1
    )

    counts = num_nodes.to(
        device=p.device,
        dtype=p.dtype,
    )

    denominator = (
        counts
        - 1.0
    ).clamp_min(
        1.0
    )

    normalized_degree = (
        degree
        / denominator[
            :,
            None,
        ]
    )

    mask_float = node_mask.to(
        p.dtype
    )

    degree_mean = (
        (
            normalized_degree
            * mask_float
        ).sum(
            dim=1
        )
        / counts
    )

    centered = (
        normalized_degree
        - degree_mean[
            :,
            None,
        ]
    )

    degree_std = torch.sqrt(
        (
            centered.square()
            * mask_float
        ).sum(
            dim=1
        )
        / counts
        + 1e-8
    )

    degree_max = (
        normalized_degree
        .masked_fill(
            ~node_mask,
            -1.0,
        )
        .max(
            dim=1
        )
        .values
    )

    centers = torch.linspace(
        0.0,
        1.0,
        8,
        device=p.device,
        dtype=p.dtype,
    )

    bandwidth = p.new_tensor(
        0.10
    )

    histogram = torch.exp(
        -0.5
        * (
            (
                normalized_degree[
                    :,
                    :,
                    None,
                ]
                - centers[
                    None,
                    None,
                    :,
                ]
            )
            / bandwidth
        ).square()
    )

    histogram = (
        histogram
        * mask_float[
            :,
            :,
            None,
        ]
    ).sum(
        dim=1
    )

    histogram = (
        histogram
        / histogram.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(
            1e-8
        )
    )

    possible_edges = (
        counts
        * (
            counts - 1.0
        )
        / 2.0
    ).clamp_min(
        1.0
    )

    edge_count = (
        p.sum(
            dim=(
                1,
                2,
            )
        )
        / 2.0
    )

    edge_density = (
        edge_count
        / possible_edges
    )

    p2 = torch.matmul(
        p,
        p,
    )

    p3 = torch.matmul(
        p2,
        p,
    )

    triangle_per_node = (
        torch.diagonal(
            p3,
            dim1=1,
            dim2=2,
        )
        / 2.0
    )

    triangle_count = (
        triangle_per_node.sum(
            dim=1
        )
        / 3.0
    )

    wedge_per_node = (
        degree.square()
        - p.square().sum(
            dim=-1
        )
    ) / 2.0

    wedge_per_node = (
        wedge_per_node
        .clamp_min(
            0.0
        )
        * mask_float
    )

    clustering = torch.where(
        wedge_per_node > 1e-8,
        triangle_per_node
        / wedge_per_node.clamp_min(
            1e-8
        ),
        torch.zeros_like(
            wedge_per_node
        ),
    )

    clustering_mean = (
        clustering.sum(
            dim=1
        )
        / counts
    )

    possible_triangles = (
        counts
        * (
            counts - 1.0
        )
        * (
            counts - 2.0
        )
        / 6.0
    ).clamp_min(
        1.0
    )

    triangle_density = (
        triangle_count
        / possible_triangles
    )

    maximum_wedges = (
        counts
        * (
            counts - 1.0
        )
        * (
            counts - 2.0
        )
        / 2.0
    ).clamp_min(
        1.0
    )

    total_wedges = (
        wedge_per_node.sum(
            dim=1
        )
    )

    wedge_density = (
        total_wedges
        / maximum_wedges
    )

    transitivity = (
        3.0
        * triangle_count
        / total_wedges.clamp_min(
            1e-8
        )
    )

    spectral_rows = []

    for row in range(
        batch_size
    ):

        n = int(
            num_nodes[
                row
            ].item()
        )

        graph = p[
            row,
            :n,
            :n,
        ]

        graph_degree = graph.sum(
            dim=-1
        )

        inverse_sqrt = torch.where(
            graph_degree > 1e-8,
            graph_degree.rsqrt(),
            torch.zeros_like(
                graph_degree
            ),
        )

        normalized = (
            inverse_sqrt[
                :,
                None,
            ]
            * graph
            * inverse_sqrt[
                None,
                :
            ]
        )

        laplacian = (
            torch.eye(
                n,
                device=p.device,
                dtype=p.dtype,
            )
            - normalized
        )

        eigenvalues = (
            torch.linalg.eigvalsh(
                0.5
                * (
                    laplacian
                    + laplacian.T
                )
            )
            .clamp(
                0.0,
                2.0,
            )
        )

        first = eigenvalues[
            :min(
                6,
                n,
            )
        ]

        if len(first) < 6:
            first = torch.cat(
                (
                    first,
                    torch.zeros(
                        6 - len(first),
                        device=p.device,
                        dtype=p.dtype,
                    ),
                )
            )

        spectral_rows.append(
            first
        )

    spectral = torch.stack(
        spectral_rows,
        dim=0,
    )

    result = torch.cat(
        (
            histogram,

            degree_mean[
                :,
                None,
            ],

            degree_std[
                :,
                None,
            ],

            degree_max[
                :,
                None,
            ],

            edge_density[
                :,
                None,
            ],

            clustering_mean[
                :,
                None,
            ],

            triangle_density[
                :,
                None,
            ],

            wedge_density[
                :,
                None,
            ],

            transitivity[
                :,
                None,
            ],

            spectral,
        ),
        dim=-1,
    )

    if (
        result.shape
        != (
            batch_size,
            SIGNATURE_DIM,
        )
    ):
        raise RuntimeError(
            "unexpected topology "
            "signature dimension"
        )

    if not torch.isfinite(
        result
    ).all():
        raise FloatingPointError(
            "topology signature "
            "became nonfinite"
        )

    return result


__all__ = [
    "ExchangeableDecoderConfig",
    "ExchangeableTopologyDecoder",
    "MASK_LOGIT",
    "SIGNATURE_DIM",
    "soft_topology_signature",
]
