"""Validated padded batches for independent static graphs.

Source project: TopSHD.
Source path: audited batching and adjacency-padding concepts documented in
docs/CODEBASE_MAPPING.md (the original tree remains read-only).
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: one canonical edge mask, explicit node counts and dataset IDs,
strict symmetry/no-self-loop checks, fail-fast size handling, and device-safe
batch transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class GraphRecord:
    """One unpadded graph and its stable dataset/graph identity."""

    adjacency: Tensor
    node_features: Tensor
    dataset_id: str
    graph_id: str

    @property
    def num_nodes(self) -> int:
        """Return the literal number of adjacency rows."""

        return int(self.adjacency.shape[0]) if self.adjacency.ndim >= 1 else 0

    def validate(self) -> None:
        """Fail if tensor shapes or graph invariants are invalid."""

        if self.adjacency.ndim != 2 or self.adjacency.shape[0] != self.adjacency.shape[1]:
            raise ValueError("adjacency must be a square rank-2 tensor")
        if self.num_nodes < 1:
            raise ValueError("graph must contain at least one node")
        if self.node_features.ndim != 2:
            raise ValueError("node_features must be a rank-2 tensor")
        if self.node_features.shape[0] != self.num_nodes:
            raise ValueError("node feature rows must equal the number of nodes")
        if self.node_features.shape[1] < 1:
            raise ValueError("node_features must contain at least one feature")
        if not self.dataset_id.strip():
            raise ValueError("dataset_id must not be empty")
        if not self.graph_id.strip():
            raise ValueError("graph_id must not be empty")
        if not torch.isfinite(self.adjacency).all():
            raise ValueError("adjacency must be finite")
        if not torch.isfinite(self.node_features).all():
            raise ValueError("node_features must be finite")
        if not torch.allclose(self.adjacency, self.adjacency.transpose(0, 1)):
            raise ValueError("adjacency must be symmetric")
        if torch.count_nonzero(torch.diagonal(self.adjacency)).item() != 0:
            raise ValueError("adjacency must not contain self-loops")


@dataclass
class GraphBatch:
    """A dense padded graph batch with a single canonical validity mask."""

    adjacency: Tensor
    node_mask: Tensor
    node_features: Tensor
    num_nodes: Tensor
    dataset_id: tuple[str, ...]
    graph_id: tuple[str, ...]

    @property
    def edge_mask(self) -> Tensor:
        """Return valid ordered node pairs, excluding every diagonal entry."""

        pair_mask = self.node_mask.unsqueeze(-1) & self.node_mask.unsqueeze(-2)
        size = self.node_mask.shape[1]
        diagonal = torch.eye(size, dtype=torch.bool, device=self.node_mask.device)
        return pair_mask & ~diagonal.unsqueeze(0)

    def validate(self) -> None:
        """Validate shapes, identities, masks, symmetry, and zero padding."""

        if self.adjacency.ndim != 3:
            raise ValueError("batch adjacency must have shape [B,N,N]")
        batch_size, max_nodes, other_nodes = self.adjacency.shape
        if max_nodes != other_nodes:
            raise ValueError("batch adjacency must be square")
        if self.node_mask.shape != (batch_size, max_nodes):
            raise ValueError("node_mask must have shape [B,N]")
        if self.node_mask.dtype != torch.bool:
            raise ValueError("node_mask must use boolean dtype")
        if self.node_features.ndim != 3 or self.node_features.shape[:2] != (
            batch_size,
            max_nodes,
        ):
            raise ValueError("node_features must have shape [B,N,F]")
        if self.num_nodes.shape != (batch_size,):
            raise ValueError("num_nodes must have shape [B]")
        if len(self.dataset_id) != batch_size or len(self.graph_id) != batch_size:
            raise ValueError("identity counts must equal batch size")
        if len(set(self.graph_id)) != len(self.graph_id):
            raise ValueError("graph_id values must be unique within a batch")
        if any(not value.strip() for value in (*self.dataset_id, *self.graph_id)):
            raise ValueError("dataset_id and graph_id must not be empty")
        expected_counts = self.node_mask.sum(dim=1).to(self.num_nodes.dtype)
        if not torch.equal(expected_counts, self.num_nodes):
            raise ValueError("num_nodes does not match node_mask")
        positions = torch.arange(max_nodes, device=self.node_mask.device).unsqueeze(0)
        expected_mask = positions < self.num_nodes.unsqueeze(1)
        if not torch.equal(expected_mask, self.node_mask):
            raise ValueError("node_mask must be left-aligned and contiguous")
        if not torch.isfinite(self.adjacency).all() or not torch.isfinite(
            self.node_features
        ).all():
            raise ValueError("batch tensors must be finite")
        if not torch.allclose(self.adjacency, self.adjacency.transpose(-1, -2)):
            raise ValueError("batch adjacency must be symmetric")
        if torch.count_nonzero(torch.diagonal(self.adjacency, dim1=-2, dim2=-1)):
            raise ValueError("batch adjacency must not contain self-loops")
        if torch.count_nonzero(self.adjacency.masked_select(~self.edge_mask)):
            raise ValueError("adjacency padding must be zero")
        feature_padding = ~self.node_mask.unsqueeze(-1).expand_as(self.node_features)
        if torch.count_nonzero(self.node_features.masked_select(feature_padding)):
            raise ValueError("node feature padding must be zero")

    def to(self, device: torch.device | str) -> "GraphBatch":
        """Return an equivalent batch with every tensor on ``device``."""

        moved = GraphBatch(
            adjacency=self.adjacency.to(device),
            node_mask=self.node_mask.to(device),
            node_features=self.node_features.to(device),
            num_nodes=self.num_nodes.to(device),
            dataset_id=self.dataset_id,
            graph_id=self.graph_id,
        )
        moved.validate()
        return moved


def collate_graphs(
    graphs: Sequence[GraphRecord], max_nodes: int | None = None
) -> GraphBatch:
    """Pad records to an exact common size without truncating any graph."""

    if not graphs:
        raise ValueError("collate_graphs requires at least one graph")
    for graph in graphs:
        graph.validate()
    feature_width = graphs[0].node_features.shape[1]
    if any(graph.node_features.shape[1] != feature_width for graph in graphs):
        raise ValueError("all graphs must use the same feature width")
    graph_ids = tuple(graph.graph_id for graph in graphs)
    if len(set(graph_ids)) != len(graph_ids):
        raise ValueError("graph_id values must be unique within a batch")

    largest = max(graph.num_nodes for graph in graphs)
    padded_nodes = largest if max_nodes is None else max_nodes
    if not isinstance(padded_nodes, int) or isinstance(padded_nodes, bool) or padded_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    if largest > padded_nodes:
        raise ValueError(
            f"graph with {largest} nodes exceeds configured max_nodes={padded_nodes}"
        )

    batch_size = len(graphs)
    adjacency = graphs[0].adjacency.new_zeros(batch_size, padded_nodes, padded_nodes)
    node_features = graphs[0].node_features.new_zeros(
        batch_size, padded_nodes, feature_width
    )
    node_mask = torch.zeros(batch_size, padded_nodes, dtype=torch.bool)
    counts: list[int] = []
    for batch_index, graph in enumerate(graphs):
        count = graph.num_nodes
        adjacency[batch_index, :count, :count] = graph.adjacency.to(
            device=adjacency.device, dtype=adjacency.dtype
        )
        node_features[batch_index, :count] = graph.node_features.to(
            device=node_features.device, dtype=node_features.dtype
        )
        node_mask[batch_index, :count] = True
        counts.append(count)

    batch = GraphBatch(
        adjacency=adjacency,
        node_mask=node_mask,
        node_features=node_features,
        num_nodes=torch.tensor(counts, dtype=torch.long),
        dataset_id=tuple(graph.dataset_id for graph in graphs),
        graph_id=graph_ids,
    )
    batch.validate()
    return batch

