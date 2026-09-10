"""Selected-source dataset embeddings for an unchanged :class:`GraphAE`."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn

from topogenfound.data.graph_batch import GraphBatch
from topogenfound.models.graph_ae import GraphAE, GraphAEOutput


@dataclass(frozen=True)
class DatasetEmbeddingIndex:
    """Map stable selected-source names and global IDs to local table rows."""

    source_names: tuple[str, ...]
    global_name_to_id: Mapping[str, int]
    source_name_to_local_row: Mapping[str, int]
    global_id_to_local_row: Mapping[int, int]

    @classmethod
    def build(
        cls,
        selected_source_names: Sequence[str],
        global_dataset_ids: Mapping[str, int],
    ) -> "DatasetEmbeddingIndex":
        names = tuple(sorted(selected_source_names))
        if not names or len(set(names)) != len(names):
            raise ValueError("selected sources must be unique and nonempty")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("selected source names must be nonempty strings")
        all_global_ids: set[int] = set()
        for name, global_id in global_dataset_ids.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("global dataset ID names must be nonempty strings")
            if (
                not isinstance(global_id, int)
                or isinstance(global_id, bool)
                or global_id < 0
            ):
                raise ValueError("global dataset IDs must be nonnegative integers")
            if global_id in all_global_ids:
                raise ValueError("global dataset IDs must be unique")
            all_global_ids.add(global_id)
        missing = set(names) - set(global_dataset_ids)
        if missing:
            raise KeyError(f"missing global dataset IDs: {sorted(missing)}")
        name_rows = {name: row for row, name in enumerate(names)}
        global_rows: dict[int, int] = {}
        for name in names:
            global_id = global_dataset_ids[name]
            global_rows[global_id] = name_rows[name]
        return cls(
            names,
            MappingProxyType(dict(sorted(global_dataset_ids.items()))),
            MappingProxyType(name_rows),
            MappingProxyType(global_rows),
        )

    def metadata_dict(self) -> dict[str, object]:
        """Return the full global mapping and selected local projections."""

        return {
            "global_name_to_id": dict(self.global_name_to_id),
            "name_to_local_row": dict(self.source_name_to_local_row),
            "global_id_to_local_row": {
                str(global_id): row
                for global_id, row in sorted(self.global_id_to_local_row.items())
            },
        }

    def local_rows_for_names(self, names: Sequence[str]) -> Tensor:
        try:
            return torch.tensor(
                [self.source_name_to_local_row[name] for name in names], dtype=torch.long
            )
        except KeyError as error:
            raise KeyError(f"unknown or unselected source name: {error.args[0]!r}") from None

    def local_rows_for_global_ids(self, global_ids: Tensor) -> Tensor:
        if global_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("global dataset IDs must be an integer tensor")
        try:
            rows = [self.global_id_to_local_row[int(value)] for value in global_ids.reshape(-1).tolist()]
        except KeyError as error:
            raise KeyError(f"unknown or unselected global dataset ID: {error.args[0]!r}") from None
        return torch.tensor(rows, dtype=torch.long, device=global_ids.device).reshape(global_ids.shape)


class DatasetEmbeddingTable(nn.Module):
    """A trainable embedding table containing exactly the selected sources."""

    def __init__(self, index: DatasetEmbeddingIndex, embedding_dim: int) -> None:
        super().__init__()
        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive integer")
        self.index = index
        self.embedding = nn.Embedding(len(index.source_names), embedding_dim)

    def lookup_names(self, names: Sequence[str]) -> Tensor:
        rows = self.index.local_rows_for_names(names).to(self.embedding.weight.device)
        return self.embedding(rows)

    def lookup_global_ids(self, global_ids: Tensor) -> Tensor:
        rows = self.index.local_rows_for_global_ids(global_ids).to(self.embedding.weight.device)
        return self.embedding(rows)


class DatasetConditionedGraphAEWrapper(nn.Module):
    """Supply one selected-source embedding tensor to GraphAE's two paths."""

    def __init__(self, graph_ae: GraphAE, embedding_table: DatasetEmbeddingTable) -> None:
        super().__init__()
        self.graph_ae = graph_ae
        self.embedding_table = embedding_table
        embedding_dim = embedding_table.embedding.embedding_dim
        for component_name, component in (("encoder", graph_ae.encoder), ("decoder", graph_ae.decoder)):
            configured_dim = getattr(component, "dataset_embedding_dim", None)
            if configured_dim is not None and configured_dim != embedding_dim:
                raise ValueError(
                    f"{component_name} dataset_embedding_dim must equal table embedding_dim"
                )

    def forward(
        self,
        batch: GraphBatch,
        *,
        target_query: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> GraphAEOutput:
        context = self.embedding_table.lookup_names(batch.dataset_id)
        mu, logvar = self.graph_ae.encode(batch, dataset_embedding=context)
        latent = self.graph_ae.reparameterize(mu, logvar, generator)
        logits = self.graph_ae.decode(
            latent, batch, dataset_embedding=context, target_query=target_query
        )
        probabilities = torch.sigmoid(logits).masked_fill(~batch.edge_mask, 0.0)
        return GraphAEOutput(logits, probabilities, mu, logvar, latent)

    def encode_mu(self, batch: GraphBatch) -> Tensor:
        context = self.embedding_table.lookup_names(batch.dataset_id)
        mu, _ = self.graph_ae.encode(batch, dataset_embedding=context)
        return mu
