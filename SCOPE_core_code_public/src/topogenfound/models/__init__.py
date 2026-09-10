"""TopoGenFound neural model components."""

from topogenfound.models.decoders import DynamicGraphDecoder, LegacyFixedDecoder, PairwiseGraphDecoder
from topogenfound.models.dataset_conditioning import (
    DatasetConditionedGraphAEWrapper,
    DatasetEmbeddingIndex,
    DatasetEmbeddingTable,
)
from topogenfound.models.encoders import MaskedGraphEncoder
from topogenfound.models.graph_ae import GraphAE, GraphAEOutput
from topogenfound.models.topology_losses import (
    TopologyLossError,
    assortativity_loss,
    degree_loss,
    spectral_loss,
    transitivity_loss,
    triangle_loss,
    wedge_loss,
)

__all__ = [
    "DynamicGraphDecoder",
    "DatasetConditionedGraphAEWrapper",
    "DatasetEmbeddingIndex",
    "DatasetEmbeddingTable",
    "GraphAE",
    "GraphAEOutput",
    "LegacyFixedDecoder",
    "PairwiseGraphDecoder",
    "MaskedGraphEncoder",
    "TopologyLossError",
    "assortativity_loss",
    "degree_loss",
    "spectral_loss",
    "transitivity_loss",
    "triangle_loss",
    "wedge_loss",
]
