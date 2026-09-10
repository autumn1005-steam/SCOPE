"""Variational graph autoencoder with injected fixed or dynamic decoder.

Source project: TopSHD.
Source path: audited GraphAE and variational bottleneck documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: wrapped/reimplemented.
Modifications: injected decoder, canonical batch masking, explicit generator,
dataset context, requested-size forwarding, and loss-free model outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from topogenfound.data.graph_batch import GraphBatch
from topogenfound.models.decoders.legacy_fixed import LegacyFixedDecoder
from topogenfound.models.encoders import MaskedGraphEncoder


@dataclass(frozen=True)
class GraphAEOutput:
    """All tensors needed to compose reconstruction, KL, and topology losses."""

    logits: Tensor
    probabilities: Tensor
    mu: Tensor
    logvar: Tensor
    latent: Tensor


class GraphAE(nn.Module):
    """Mask-aware variational graph autoencoder."""

    def __init__(self, encoder: MaskedGraphEncoder, decoder: nn.Module) -> None:
        super().__init__()
        if not hasattr(decoder, "max_nodes"):
            raise ValueError("decoder must expose max_nodes")
        self.encoder = encoder
        self.decoder = decoder

    def encode(
        self, batch: GraphBatch, dataset_embedding: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Encode a batch into Gaussian parameters."""

        return self.encoder(batch, dataset_embedding)

    def reparameterize(
        self,
        mu: Tensor,
        logvar: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample with the VAE reparameterization trick."""

        if mu.shape != logvar.shape:
            raise ValueError("mu and logvar must have equal shapes")
        if generator is None:
            noise = torch.randn_like(mu)
        else:
            noise = torch.randn(
                mu.shape,
                dtype=mu.dtype,
                device=mu.device,
                generator=generator,
            )
        return mu + torch.exp(0.5 * logvar) * noise

    def decode(
        self,
        latent: Tensor,
        batch: GraphBatch,
        dataset_embedding: Tensor | None = None,
        target_query: Tensor | None = None,
    ) -> Tensor:
        """Decode using literal requested node counts from ``batch``."""

        if self.decoder.max_nodes != batch.adjacency.shape[1]:
            raise ValueError("decoder max_nodes must equal the padded batch size")
        if isinstance(self.decoder, LegacyFixedDecoder):
            return self.decoder(latent, node_mask=batch.node_mask)
        return self.decoder(
            latent,
            batch.num_nodes,
            batch.node_mask,
            dataset_embedding,
            target_query,
        )

    def forward(
        self,
        batch: GraphBatch,
        dataset_embedding: Tensor | None = None,
        target_query: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> GraphAEOutput:
        """Encode, sample, and decode without composing training losses."""

        mu, logvar = self.encode(batch, dataset_embedding)
        latent = self.reparameterize(mu, logvar, generator)
        logits = self.decode(latent, batch, dataset_embedding, target_query)
        probabilities = torch.sigmoid(logits).masked_fill(~batch.edge_mask, 0.0)
        return GraphAEOutput(logits, probabilities, mu, logvar, latent)

