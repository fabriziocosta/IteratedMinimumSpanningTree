"""IMSTE (Iterated Minimum Spanning Tree Embedding)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("imste")
except PackageNotFoundError:
    __version__ = "development"

from ._estimator import IteratedMinimumSpanningTreeEmbedder
from ._api import fit_graph_transform
from ._tuning import spatial_coverage_score
from ._outliers import OutlierDetectionResult, detect_outliers
from .metrics import (
    ClassRivalOrderResult,
    ClassRivalPointOrderResult,
    ClassRivalPointRanks,
    ClassRivalRanks,
    class_rival_order,
    class_rival_order_pointwise,
    class_rival_point_ranks,
    class_rival_ranks,
    embedding_knn_balanced_accuracy,
    FalseNeighborResult,
    false_neighbor_rate,
    HierarchyProfile,
    HierarchyPreservationResult,
    hierarchy_profile,
    hierarchy_preservation,
)
from ._point_false_neighbors import FalseNeighborRepairResult, repair_false_neighbors
from .losses import (
    log_attraction_loss,
    logistic_repulsion_loss,
)

__all__ = [
    "__version__",
    "IteratedMinimumSpanningTreeEmbedder",
    "fit_graph_transform",
    "spatial_coverage_score",
    "detect_outliers",
    "OutlierDetectionResult",
    "class_rival_order",
    "class_rival_order_pointwise",
    "class_rival_point_ranks",
    "ClassRivalPointOrderResult",
    "ClassRivalPointRanks",
    "class_rival_ranks",
    "embedding_knn_balanced_accuracy",
    "FalseNeighborResult",
    "FalseNeighborRepairResult",
    "repair_false_neighbors",
    "false_neighbor_rate",
    "HierarchyProfile",
    "HierarchyPreservationResult",
    "hierarchy_profile",
    "hierarchy_preservation",
    "ClassRivalOrderResult",
    "ClassRivalRanks",
    "log_attraction_loss",
    "logistic_repulsion_loss",
]
