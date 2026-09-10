"""Leakage-safe graph data abstractions."""

from topogenfound.data.graph_batch import GraphBatch, GraphRecord, collate_graphs
from topogenfound.data.fewshot import create_fewshot_view
from topogenfound.data.partitions import (
    EvaluationGraphView,
    PartitionAccessError,
    TrainGraphView,
    TrainOnlyConsumer,
    require_train_view,
)
from topogenfound.data.registry import DatasetRegistry
from topogenfound.data.size_prior import TargetSizePrior
from topogenfound.data.splits import DatasetSplit, create_split, load_split, save_split
from topogenfound.data.structural_features import build_structural_node_features
from topogenfound.data.train_size_bound import TrainOnlySizeBound
from topogenfound.data.topology_signature import (
    DatasetTopologySignature,
    compute_topology_signature,
)

__all__ = [
    "EvaluationGraphView",
    "DatasetRegistry",
    "DatasetSplit",
    "DatasetTopologySignature",
    "GraphBatch",
    "GraphRecord",
    "PartitionAccessError",
    "TrainGraphView",
    "TrainOnlyConsumer",
    "TrainOnlySizeBound",
    "TargetSizePrior",
    "collate_graphs",
    "create_fewshot_view",
    "create_split",
    "compute_topology_signature",
    "load_split",
    "require_train_view",
    "save_split",
    "build_structural_node_features",
]
