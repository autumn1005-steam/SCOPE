"""Deterministic structural node ordering for graph decoding.

The graph itself is unchanged.  Adjacency rows/columns and node
features are permuted together into a reproducible structural order.

This is decoder infrastructure rather than a source-selection signal;
it uses only the individual graph being transformed.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from topogenfound.data.graph_batch import (
    GraphRecord,
)


_WL_STEPS = 6
_FEATURE_DECIMALS = 8


def _feature_key(
    row: Tensor,
) -> tuple[float, ...]:

    values = (
        row.detach()
        .cpu()
        .to(torch.float64)
        .tolist()
    )

    return tuple(
        round(
            float(value),
            _FEATURE_DECIMALS,
        )
        for value in values
    )


def _compress_signatures(
    signatures,
) -> list[int]:

    unique = sorted(
        set(signatures)
    )

    mapping = {
        signature: index
        for index, signature
        in enumerate(unique)
    }

    return [
        mapping[signature]
        for signature in signatures
    ]


def _wl_colors(
    adjacency: Tensor,
    node_features: Tensor,
) -> list[int]:

    n = adjacency.shape[0]

    adjacency_bool = (
        adjacency.detach()
        .cpu()
        > 0.5
    )

    degrees = (
        adjacency_bool.sum(-1)
        .tolist()
    )

    initial = [
        (
            int(degrees[i]),
            _feature_key(
                node_features[i]
            ),
        )
        for i in range(n)
    ]

    colors = _compress_signatures(
        initial
    )

    for _ in range(_WL_STEPS):

        signatures = []

        for i in range(n):

            neighbors = torch.nonzero(
                adjacency_bool[i],
                as_tuple=False,
            ).flatten().tolist()

            neighbor_colors = tuple(
                sorted(
                    colors[j]
                    for j in neighbors
                )
            )

            signatures.append(
                (
                    colors[i],
                    neighbor_colors,
                )
            )

        refined = _compress_signatures(
            signatures
        )

        if refined == colors:
            break

        colors = refined

    return colors


def _distance_profile(
    adjacency: Tensor,
    source: int,
) -> tuple[int, ...]:

    adjacency_bool = (
        adjacency.detach()
        .cpu()
        > 0.5
    )

    n = adjacency_bool.shape[0]

    distances = [
        -1
        for _ in range(n)
    ]

    distances[source] = 0

    frontier = [source]

    while frontier:

        next_frontier = []

        for node in frontier:

            neighbors = torch.nonzero(
                adjacency_bool[node],
                as_tuple=False,
            ).flatten().tolist()

            for neighbor in neighbors:

                if distances[
                    neighbor
                ] >= 0:
                    continue

                distances[
                    neighbor
                ] = (
                    distances[node]
                    + 1
                )

                next_frontier.append(
                    neighbor
                )

        frontier = next_frontier

    # Histogram rather than target-index distances,
    # therefore invariant to node permutation.
    max_distance = max(
        [
            value
            for value in distances
            if value >= 0
        ],
        default=0,
    )

    histogram = []

    for distance in range(
        max_distance + 1
    ):
        histogram.append(
            sum(
                value == distance
                for value in distances
            )
        )

    disconnected = sum(
        value < 0
        for value in distances
    )

    histogram.append(
        disconnected
    )

    return tuple(
        histogram
    )


def _canonical_order(
    adjacency: Tensor,
    node_features: Tensor,
) -> Tensor:

    if (
        adjacency.ndim != 2
        or adjacency.shape[0]
        != adjacency.shape[1]
    ):
        raise ValueError(
            "adjacency must be square"
        )

    n = adjacency.shape[0]

    if (
        node_features.ndim != 2
        or node_features.shape[0]
        != n
    ):
        raise ValueError(
            "node feature rows must match adjacency"
        )

    adjacency_cpu = (
        adjacency.detach()
        .cpu()
    )

    degrees = (
        adjacency_cpu
        .sum(-1)
        .tolist()
    )

    colors = _wl_colors(
        adjacency,
        node_features,
    )

    keys = []

    for i in range(n):

        neighbors = torch.nonzero(
            adjacency_cpu[i] > 0.5,
            as_tuple=False,
        ).flatten().tolist()

        neighbor_degrees = tuple(
            sorted(
                round(
                    float(
                        degrees[j]
                    ),
                    8,
                )
                for j in neighbors
            )
        )

        key = (
            colors[i],
            round(
                float(degrees[i]),
                8,
            ),
            _distance_profile(
                adjacency,
                i,
            ),
            neighbor_degrees,
            _feature_key(
                node_features[i]
            ),
        )

        keys.append(
            (
                key,
                i,
            )
        )

    # Final index tie-break only acts when every structural
    # signature above is identical.  For ordinary TU graphs
    # WL + degree + distance + feature signatures resolve
    # nearly all non-automorphic roles.
    ordered = sorted(
        keys,
        key=lambda item: (
            item[0],
            item[1],
        ),
    )

    return torch.tensor(
        [
            index
            for _, index
            in ordered
        ],
        dtype=torch.long,
        device=adjacency.device,
    )


def canonicalize_graph_record(
    record: GraphRecord,
) -> GraphRecord:

    order = _canonical_order(
        record.adjacency,
        record.node_features,
    )

    adjacency = (
        record.adjacency[
            order
        ][
            :,
            order
        ]
    )

    node_features = (
        record.node_features[
            order
        ]
    )

    return GraphRecord(
        adjacency=adjacency,
        node_features=node_features,
        dataset_id=record.dataset_id,
        graph_id=record.graph_id,
    )


def canonicalize_graph_records(
    records: Sequence[GraphRecord],
) -> tuple[GraphRecord, ...]:

    return tuple(
        canonicalize_graph_record(
            record
        )
        for record in records
    )


__all__ = [
    "canonicalize_graph_record",
    "canonicalize_graph_records",
]
