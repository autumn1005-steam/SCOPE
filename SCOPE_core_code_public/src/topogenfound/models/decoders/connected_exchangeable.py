"""Connected exchangeable graph decoder.

Connectivity is part of the generative support itself:
each graph contains a latent-conditioned exchangeable spanning tree,
followed by latent-conditioned residual cycle edges.

There is no fixed node identity and no post-generation connectivity repair.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ConnectedDecoderConfig:

    latent_dim: int
    max_nodes: int

    node_noise_dim: int = 16
    context_dim: int = 48
    node_hidden_dim: int = 32
    pair_hidden_dim: int = 64
    conditioning_mode: str = "legacy_context"
    film_max_scale: float = 0.5
    pair_residual_rank: int = 8
    pair_residual_max_logit: float = 1.0

    def __post_init__(self):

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
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{name} must be positive"
                )

        if self.max_nodes < 2:
            raise ValueError(
                "max_nodes must be >= 2"
            )

        if self.conditioning_mode not in {
            "legacy_context",
            "multilayer_film",
            "direct_pair_residual",
        }:
            raise ValueError(
                "conditioning_mode must be legacy_context, multilayer_film, "
                "or direct_pair_residual"
            )

        if (
            isinstance(self.film_max_scale, bool)
            or not isinstance(self.film_max_scale, (int, float))
            or not 0.0 < float(self.film_max_scale) <= 1.0
        ):
            raise ValueError(
                "film_max_scale must be in (0,1]"
            )

        if (
            isinstance(self.pair_residual_rank, bool)
            or not isinstance(self.pair_residual_rank, int)
            or self.pair_residual_rank < 1
        ):
            raise ValueError("pair_residual_rank must be positive")
        if (
            isinstance(self.pair_residual_max_logit, bool)
            or not isinstance(self.pair_residual_max_logit, (int, float))
            or not 0.0 < float(self.pair_residual_max_logit) <= 5.0
        ):
            raise ValueError("pair_residual_max_logit must be in (0,5]")


@dataclass(frozen=True)
class ConnectedSoftOutput:

    tree_probability: Tensor
    residual_probability: Tensor
    edge_probability: Tensor

    tree_logits: Tensor
    residual_logits: Tensor

    expected_edges: Tensor


@dataclass(frozen=True)
class ConnectedSampleOutput:

    adjacency: Tensor
    tree_adjacency: Tensor
    residual_adjacency: Tensor
    expected_edges: Tensor


class ConnectedExchangeableDecoder(nn.Module):

    def __init__(
        self,
        config:
        ConnectedDecoderConfig,
    ) -> None:

        super().__init__()

        self.config = config

        self.context = nn.Sequential(
            nn.Linear(
                config.latent_dim + 2,
                config.context_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(
                config.context_dim,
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

        self.node_encoder = nn.Sequential(
            nn.Linear(
                config.node_hidden_dim
                + config.context_dim,
                config.node_hidden_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(
                config.node_hidden_dim,
            ),
            nn.Linear(
                config.node_hidden_dim,
                config.node_hidden_dim,
            ),
            nn.SiLU(),
        )

        pair_dim = (
            3 * config.node_hidden_dim
            + config.context_dim
        )

        self.tree_head = nn.Sequential(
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

        self.residual_head = nn.Sequential(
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

        if config.conditioning_mode == "multilayer_film":
            self.latent_conditioner = nn.LayerNorm(
                config.latent_dim,
                elementwise_affine=False,
            )
            self.node_film = nn.Linear(
                config.latent_dim,
                2 * config.node_hidden_dim,
            )
            self.pair_film = nn.Linear(
                config.latent_dim,
                2 * pair_dim,
            )


        if config.conditioning_mode == "direct_pair_residual":
            self.direct_latent_conditioner = nn.LayerNorm(
                config.latent_dim, elementwise_affine=False
            )
            self.pair_latent_projection = nn.Linear(
                config.latent_dim, config.pair_residual_rank
            )
            self.pair_feature_projection = nn.Linear(
                pair_dim, config.pair_residual_rank, bias=False
            )
            self.tree_pair_residual = nn.Linear(
                config.pair_residual_rank, 1, bias=False
            )
            self.residual_pair_residual = nn.Linear(
                config.pair_residual_rank, 1, bias=False
            )
            nn.init.zeros_(self.tree_pair_residual.weight)
            nn.init.zeros_(self.residual_pair_residual.weight)

    def _pair_state(
        self,
        latent: Tensor,
        counts: Tensor,
        node_mask: Tensor,
        node_noise: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        int,
    ]:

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

        if counts.shape != (
            batch_size,
        ):
            raise ValueError(
                "counts must be [B]"
            )

        if node_mask.shape != (
            batch_size,
            cfg.max_nodes,
        ):
            raise ValueError(
                "node mask mismatch"
            )

        if node_noise.shape != (
            batch_size,
            cfg.max_nodes,
            cfg.node_noise_dim,
        ):
            raise ValueError(
                "node noise mismatch"
            )

        counts = counts.to(
            device=latent.device,
            dtype=torch.long,
        )

        expected_mask = (
            torch.arange(
                cfg.max_nodes,
                device=latent.device,
            )[
                None,
                :
            ]
            <
            counts[
                :,
                None,
            ]
        )

        if not torch.equal(
            node_mask.to(
                latent.device
            ),
            expected_mask,
        ):
            raise ValueError(
                "mask/count mismatch"
            )

        active_max = int(
            counts.max().item()
        )

        active_noise = (
            node_noise[
                :,
                :active_max,
            ]
            .to(
                device=latent.device,
                dtype=latent.dtype,
            )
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
                / torch.log(
                    latent.new_tensor(
                        float(
                            cfg.max_nodes
                            + 1
                        )
                    )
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

        noise_state = (
            self.noise_encoder(
                active_noise
            )
        )

        node_state = (
            self.node_encoder(
                torch.cat(
                    (
                        noise_state,

                        context[
                            :,
                            None,
                            :,
                        ].expand(
                            -1,
                            active_max,
                            -1,
                        ),
                    ),
                    dim=-1,
                )
            )
        )

        if cfg.conditioning_mode == "multilayer_film":
            conditioned_latent = self.latent_conditioner(latent)
            node_scale, node_shift = self.node_film(
                conditioned_latent
            ).chunk(2, dim=-1)
            gain = float(cfg.film_max_scale)
            node_state = (
                node_state
                * (1.0 + gain * torch.tanh(node_scale)[:, None, :])
                + gain * torch.tanh(node_shift)[:, None, :]
            )

        active_mask = (
            expected_mask[
                :,
                :active_max,
            ]
        )

        node_state = (
            node_state.masked_fill(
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
            ].expand(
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

        if cfg.conditioning_mode == "multilayer_film":
            pair_scale, pair_shift = self.pair_film(
                conditioned_latent
            ).chunk(2, dim=-1)
            gain = float(cfg.film_max_scale)
            pair_features = (
                pair_features
                * (1.0 + gain * torch.tanh(pair_scale)[:, None, None, :])
                + gain * torch.tanh(pair_shift)[:, None, None, :]
            )

        return (
            pair_features,
            active_noise,
            active_max,
        )

    def forward_soft(
        self,
        latent: Tensor,
        counts: Tensor,
        node_mask: Tensor,
        node_noise: Tensor,
    ) -> ConnectedSoftOutput:

        (
            pair_features,
            active_noise,
            active_max,
        ) = self._pair_state(
            latent,
            counts,
            node_mask,
            node_noise,
        )

        batch_size = len(
            latent
        )

        tree_logits = (
            self.tree_head(
                pair_features
            ).squeeze(-1)
        )

        residual_logits = (
            self.residual_head(
                pair_features
            ).squeeze(-1)
        )

        if self.config.conditioning_mode == "direct_pair_residual":
            latent_code = torch.tanh(self.pair_latent_projection(
                self.direct_latent_conditioner(latent)
            ))[:, None, None, :]
            pair_code = torch.tanh(
                self.pair_feature_projection(pair_features)
            )
            interaction = latent_code * pair_code
            max_logit = float(self.config.pair_residual_max_logit)
            tree_logits = tree_logits + max_logit * torch.tanh(
                self.tree_pair_residual(interaction).squeeze(-1)
            )
            residual_logits = residual_logits + max_logit * torch.tanh(
                self.residual_pair_residual(interaction).squeeze(-1)
            )

        tree_logits = (
            0.5
            * (
                tree_logits
                + tree_logits.transpose(
                    1,
                    2,
                )
            )
        )

        residual_logits = (
            0.5
            * (
                residual_logits
                + residual_logits.transpose(
                    1,
                    2,
                )
            )
        )

        tree_probability = (
            latent.new_zeros(
                (
                    batch_size,
                    active_max,
                    active_max,
                )
            )
        )

        counts_device = counts.to(
            latent.device
        )

        # Random exchangeable order comes from IID node noise.
        # It is not a learned node identity.
        priority = (
            active_noise[
                :,
                :,
                0,
            ]
        )

        for row in range(
            batch_size
        ):

            n = int(
                counts_device[
                    row
                ].item()
            )

            order = torch.argsort(
                priority[
                    row,
                    :n,
                ],
                descending=True,
            )

            # Every node after the root chooses exactly
            # one earlier node as its soft parent.
            for rank in range(
                1,
                n,
            ):

                child = order[
                    rank
                ]

                parents = order[
                    :rank
                ]

                probability = (
                    torch.softmax(
                        tree_logits[
                            row,
                            child,
                            parents,
                        ],
                        dim=0,
                    )
                )

                tree_probability[
                    row,
                    child,
                    parents,
                ] = probability

                tree_probability[
                    row,
                    parents,
                    child,
                ] = probability

        residual_probability = (
            torch.sigmoid(
                residual_logits
            )
        )

        active_mask = (
            node_mask[
                :,
                :active_max,
            ].to(
                latent.device
            )
        )

        valid = (
            active_mask[
                :,
                :,
                None,
            ]
            &
            active_mask[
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

        residual_probability = (
            residual_probability
            .masked_fill(
                ~valid,
                0.0,
            )
        )

        # Union probability of tree and residual processes.
        edge_probability = (
            1.0
            - (
                1.0
                - tree_probability
            )
            * (
                1.0
                - residual_probability
            )
        )

        expected_edges = (
            torch.triu(
                edge_probability,
                diagonal=1,
            )
            .sum(
                dim=(
                    1,
                    2,
                )
            )
        )

        def pad(matrix):
            output = latent.new_zeros(
                (
                    batch_size,
                    self.config.max_nodes,
                    self.config.max_nodes,
                )
            )

            output[
                :,
                :active_max,
                :active_max,
            ] = matrix

            return output

        return ConnectedSoftOutput(
            tree_probability=
            pad(
                tree_probability
            ),

            residual_probability=
            pad(
                residual_probability
            ),

            edge_probability=
            pad(
                edge_probability
            ),

            tree_logits=
            pad(
                tree_logits
            ),

            residual_logits=
            pad(
                residual_logits
            ),

            expected_edges=
            expected_edges,
        )

    @torch.no_grad()
    def sample_adjacency(
        self,
        latent: Tensor,
        counts: Tensor,
        node_mask: Tensor,
        node_noise: Tensor,
        *,
        generator:
        torch.Generator,
    ) -> ConnectedSampleOutput:

        soft = self.forward_soft(
            latent,
            counts,
            node_mask,
            node_noise,
        )

        batch_size = len(
            latent
        )

        adjacency = torch.zeros(
            (
                batch_size,
                self.config.max_nodes,
                self.config.max_nodes,
            ),
            dtype=torch.bool,
            device=latent.device,
        )

        tree_adjacency = (
            torch.zeros_like(
                adjacency
            )
        )

        residual_adjacency = (
            torch.zeros_like(
                adjacency
            )
        )

        counts_device = counts.to(
            latent.device
        )

        priority = (
            node_noise[
                ...,
                0
            ].to(
                latent.device
            )
        )

        for row in range(
            batch_size
        ):

            n = int(
                counts_device[
                    row
                ].item()
            )

            order = torch.argsort(
                priority[
                    row,
                    :n,
                ],
                descending=True,
            )

            # ------------------------------------------------
            # Structural backbone:
            # exactly one parent for every non-root node.
            # ------------------------------------------------

            for rank in range(
                1,
                n,
            ):

                child = order[
                    rank
                ]

                parents = order[
                    :rank
                ]

                probability = (
                    torch.softmax(
                        soft.tree_logits[
                            row,
                            child,
                            parents,
                        ],
                        dim=0,
                    )
                )

                selected = (
                    torch.multinomial(
                        probability,
                        1,
                        generator=generator,
                    )
                    .item()
                )

                parent = parents[
                    selected
                ]

                tree_adjacency[
                    row,
                    child,
                    parent,
                ] = True

                tree_adjacency[
                    row,
                    parent,
                    child,
                ] = True

            # ------------------------------------------------
            # Residual cycles.
            #
            # Edge budget comes from the decoder's OWN soft
            # residual distribution, not reference graph edges.
            # ------------------------------------------------

            candidates = []
            scores = []

            for left in range(
                n
            ):

                for right in range(
                    left + 1,
                    n,
                ):

                    if tree_adjacency[
                        row,
                        left,
                        right,
                    ]:
                        continue

                    candidates.append(
                        (
                            left,
                            right,
                        )
                    )

                    scores.append(
                        soft.residual_logits[
                            row,
                            left,
                            right,
                        ]
                    )

            if candidates:

                expected_extra = (
                    soft.residual_probability[
                        row,
                        :n,
                        :n,
                    ]
                    .triu(
                        diagonal=1
                    )
                    .masked_fill(
                        tree_adjacency[
                            row,
                            :n,
                            :n,
                        ].triu(
                            diagonal=1
                        ),
                        0.0,
                    )
                    .sum()
                )

                extra_count = int(
                    torch.round(
                        expected_extra
                    ).item()
                )

                extra_count = max(
                    0,
                    min(
                        extra_count,
                        len(
                            candidates
                        ),
                    ),
                )

                if extra_count:

                    score_tensor = (
                        torch.stack(
                            scores
                        )
                    )

                    uniform = torch.rand(
                        score_tensor.shape,
                        generator=generator,
                        device=score_tensor.device,
                        dtype=score_tensor.dtype,
                    ).clamp(
                        1e-6,
                        1.0 - 1e-6,
                    )

                    gumbel = (
                        -torch.log(
                            -torch.log(
                                uniform
                            )
                        )
                    )

                    selected = (
                        torch.topk(
                            score_tensor
                            + gumbel,
                            k=extra_count,
                        )
                        .indices
                        .tolist()
                    )

                    for index in selected:

                        left, right = (
                            candidates[
                                index
                            ]
                        )

                        residual_adjacency[
                            row,
                            left,
                            right,
                        ] = True

                        residual_adjacency[
                            row,
                            right,
                            left,
                        ] = True

        adjacency = (
            tree_adjacency
            | residual_adjacency
        )

        return ConnectedSampleOutput(
            adjacency=
            adjacency,

            tree_adjacency=
            tree_adjacency,

            residual_adjacency=
            residual_adjacency,

            expected_edges=
            soft.expected_edges,
        )


__all__ = [
    "ConnectedDecoderConfig",
    "ConnectedExchangeableDecoder",
    "ConnectedSampleOutput",
    "ConnectedSoftOutput",
]
