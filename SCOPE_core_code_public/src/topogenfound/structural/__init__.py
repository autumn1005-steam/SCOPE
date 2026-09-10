"""Structural evidence, scaling, and query encoders for TopoRouter."""

from .descriptors import (
    GLOBAL_DIM,
    LOCAL_DIM,
    MESO_DIM,
    SCALE_NAMES,
    StructuralDescriptorBatch,
    compute_structural_descriptors,
)
from .query_encoder import StructuralQueryEncoder
from .scaler import SourceStructuralScaler

__all__ = [
    "GLOBAL_DIM",
    "LOCAL_DIM",
    "MESO_DIM",
    "SCALE_NAMES",
    "SourceStructuralScaler",
    "StructuralQueryEncoder",
    "StructuralDescriptorBatch",
    "compute_structural_descriptors",
]

from .topology_plan_v4 import (
    PLAN_BLOCKS,
    PLAN_COORDINATE_TYPES,
    PLAN_DIM,
    PLAN_NAMES,
    TopologyPlanBatch,
    compute_topology_plan_v4,
)

__all__ += [
    "PLAN_BLOCKS",
    "PLAN_COORDINATE_TYPES",
    "PLAN_DIM",
    "PLAN_NAMES",
    "TopologyPlanBatch",
    "compute_topology_plan_v4",
]
