"""Scikit-learn estimator for IMSTE embeddings."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_array

from ._estimator_graph import _EstimatorGraphMethods
from ._estimator_utils import (
    _append_candidate_attraction_edges,
    _finite_nonnegative,
    _label_edge_multipliers,
    _normalized_edge_weights,
    _positive_integer,
    _sample_negative_targets,
    _sample_sparse_negative_targets,
    _scale_initialization_coordinates,
    _standardized_pca_initialization,
    _target_edge_multipliers,
)
from ._optimizer import optimize_embedding
from ._multilevel import (
    _canonical_edges,
    aggregate_features_by_group,
    build_multilevel_hierarchy,
    expand_coordinates,
)
from .mst import build_mst_edges
from .mst.prim import (
    _cosine_safe_normalize,
    iterated_prim_distance_edges as _iterated_mst_edges,
)

class _DefaultLevelCount(int):
    """Distinguish an omitted depth from an explicitly requested single level."""


_DEFAULT_LEVEL_COUNT = _DefaultLevelCount(1)


def _place_expanded_groups(coordinates, features, groups, random_state):
    """Match PCA centres to the current layout by a size-weighted similarity."""
    pooled = aggregate_features_by_group(features, groups)
    if issparse(pooled):
        pooled = pooled.toarray()
    target = PCA(n_components=2, random_state=random_state).fit_transform(pooled)
    counts = np.bincount(groups)
    weights = counts / counts.sum()
    current = np.column_stack([
        np.bincount(groups, weights=axis, minlength=len(counts)) / counts
        for axis in coordinates.T
    ])
    target_mean = np.average(target, axis=0, weights=weights)
    current_mean = np.average(current, axis=0, weights=weights)
    centred = target - target_mean
    u, singular, vt = np.linalg.svd(
        (centred * weights[:, None]).T @ (current - current_mean)
    )
    scale = singular.sum() / max((weights[:, None] * np.square(centred)).sum(), 1e-12)
    aligned = centred @ (u @ vt) * scale + current_mean
    coordinates[:] += (aligned - current)[groups]


if TYPE_CHECKING:
    from ._outliers import OutlierDetectionResult


class IteratedMinimumSpanningTreeEmbedder(
    _EstimatorGraphMethods, TransformerMixin, BaseEstimator
):
    """Learn training-row coordinates from ranked iterated spanning trees.

    Trees use unused edges where possible. When a residual graph has a local
    bottleneck, only the edges needed to reconnect its components are reused;
    each reuse increments that edge's rank and lowers its attraction weight.

    This is the transductive estimator. ``transform`` returns the learned
    coordinates only for the exact training matrix in its original row order.
    Use :class:`imste.inductive.InductiveIMSTE` to project new rows.
    Dense arrays and SciPy CSR matrices are supported.

    Parameters
    ----------
    n_msts : int, default=5
        Number of spanning-tree iterations to construct. Bottleneck edges may
        be reused, with their rank incremented each time.
    n_components : int, default=2
        Number of embedding coordinates per sample.
    pca_init : bool, default=True
        Initialize ``fit(X)`` coordinates from PCA on standardized features.
        ``fit_graph`` also uses PCA when ``init_features`` is supplied. Extra
        coordinates beyond the available PCA dimensions are zero. The existing
        random initialization is used when false or when graph features are absent.
    pca_init_scaling : {'global', 'none'}, default='global'
        Apply one uniform scale so all PCA coordinates fit in ``[-1, 1]``, or
        preserve the raw PCA score magnitudes. Does not affect random initialization.
    init_coordinates : array-like of shape (n_samples, n_components), default=None
        Explicit starting coordinates for optimization. These take precedence
        over PCA and random initialization and must follow the input row order.
    multilevel_init : bool or None, default=None
        Legacy switch: True selects automatic coarsening and False skips it when
        depth is omitted. None uses the default one-pass initialization.
        Explicit ``init_coordinates`` take precedence. If coarsening makes no
        progress, the configured PCA or seeded random initialization is used.
        When ``pca_init=True`` and features are available, initialize the
        coarsest graph from PCA of its pooled group features; otherwise use a
        seeded random start at the coarsest level.
    coarse_antifold_weight : float, default=0
        Experimental weight for false-contact triplets on the finest coarse level.
        Zero disables it; it never changes full-resolution optimization directly.
    coarse_false_neighbor_weight : float, default=0.10
        Strength of an experimental penalty on distant source groups that
        appear among one another's mapped neighbours on coarse levels. Zero
        disables the penalty. It never acts at full resolution.
    coarse_false_neighbor_radius_multiplier : float, default=3
        Coarse source distances must exceed this multiple of the anchor's
        local source radius to be eligible for the penalty.
    n_levels : int or None, default=1
        Number of coarse levels to request. None uses automatic stopping
        at the configured base size; 0 skips coarsening. A positive count
        overrides the automatic stop and multilevel_init, but coarsening
        can stop early if no further nontrivial contraction is possible. Explicit initial
        coordinates still take precedence.
    coarse_landmark_layout : bool, default=True
        Use the native MST groups as anchors in a multi-range distance fit at
        each coarse level, instead of one-time PCA group placement.
    coarse_landmark_power : float, default=1
        Power on scaled source distances in the landmark layout. Values below
        one allocate more room to nearby groups.
    coarse_landmark_fade : float, default=0
        Early fraction of the final fit during which whole groups are briefly
        shifted towards the coarse landmark arrangement. Zero disables shifts.
    coarse_landmark_patch_scale : float, default=1.1
        Experimental local chart initialization inside MST groups when landmark
        placement is enabled. Zero preserves the usual expansion offsets.
        Positive values scale each group's local chart relative to coarse spacing.
    point_false_neighbor_repair : bool, default=True
        On eligible 2D feature fits with a landmark layout, repair distant map
        neighbours after optimization. It keeps the best audited result, not
        a guarantee of zero false links.
    point_false_neighbor_min_distance : float, default=0
        Additional absolute cutoff in the source metric's units.
    point_false_neighbor_max_samples : int, default=10000
        Skip exact point repair above this size; set to zero to disable it.
    group_pca_init : bool, default=True
        For a one-level 2D fit, translate expanded graph groups once to their
        aligned PCA centres before the final optimizer. Requires PCA and at least
        four groups with feature data. It adds no constraint to the final fit.
    multilevel_reduction_ratio : int, default=32
        Approximate reduction factor for each coarsening level.
    multilevel_base_size : int, default=512
        Stop coarsening once a level has at most this many nodes.
    multilevel_epochs : int, default=1
        Refinement epochs at each coarsened level.
    use_mst_sampling : bool, default=True
        Use a per-epoch tree budget for sufficiently large ranked MST fits.
    mst_sampling_threshold : int, default=10
        Activate sampling only when the requested tree count exceeds this value.
    mst_sampling_mode : {"edges", "trees"}, default="edges"
        Sample individual later-tree edges by default; "trees" uses the
        previous whole-tree sampler. The first tree remains active in either mode.
    neighbor_repair : bool, default=False
        Move clear strays once toward the centroid of their coherent mutual
        neighbours after 2D layout.
    neighbor_repair_neighbors : int, default=5
        Number of nearest neighbours used for reciprocal links in both spaces.
    neighbor_repair_min_mutual : int, default=2
        Minimum original mutual neighbours required, between 2 and the
        neighbour count. Only points with zero surviving mutual links qualify.
    mst_later_edge_budget : float, default=1.0
        Later-edge budget per epoch as a multiple of the first tree's edge count.
    sampled_msts_per_epoch : int, default=5
        In "trees" mode, maximum rank groups used per epoch. Includes the first rank,
        which is always active; later ranks are drawn with inverse-rank preference.
    n_epochs : int, default=2000
        Number of optimization epochs.
    batch_size : int, default=131072
        Maximum active edges per GPU update batch. Ignored by the CPU optimizer.
    learning_rate : float, default=0.005
        Base SGD step size; updates are sample-scaled and decay linearly by epoch.
    negative_ratio : int, default=2
        Number of sampled non-neighbors per endpoint of each positive edge.
    lambda_rep : float, default=0.15
        Repulsion share in the objective, from zero to one.
    label_strength : float, default=0.0
        Optional supervised edge reweighting strength. Same-class edges are
        multiplied by ``exp(label_strength / 2)`` and different-class edges
        by ``exp(-label_strength / 2)``. Zero preserves unsupervised fitting.
    target_strength : float, default=0.0
        Continuous-target edge reweighting strength. Similar target values
        strengthen attraction between feature-neighbor edges, while dissimilar
        values weaken it. Mutually exclusive with positive ``label_strength``.
    target_bandwidth : float, default=1.0
        Positive bandwidth for continuous-target similarity, measured in
        robust target-scale units. Smaller values focus attraction on closer
        target values.
    logistic_margin : float, default=1.0
        Squared-distance margin used by logistic repulsion.
    logistic_temperature : float, default=0.5
        Positive temperature controlling logistic repulsion softness.
    random_state : int or None, default=42
        Seed controlling initialization, edge ordering, and negative sampling.
    epsilon : float, default=1e-4
        Smoothing added to squared distances in the logarithmic attraction.
    device : {'auto', 'cpu', 'mps', 'cuda'}, default='cpu'
        ``'auto'`` selects MPS on Apple Silicon, CUDA when available, and CPU
        otherwise. ``'cpu'`` selects the Numba optimizer; ``'mps'`` and
        ``'cuda'`` select their corresponding PyTorch GPU backends.
    mst_method : {'prim', 'famst'}, default='famst'
        ``'prim'`` constructs exact trees. CSR inputs and dense inputs with
        distance matrices above 256 MiB compute rows on demand.
        ``'famst'`` uses a sparse neighbor graph and FAMST-style component
        connection and refinement. Both modes reuse an edge only when required
        to connect a residual bottleneck, incrementing its rank for each reuse.
        FAMST uses the backend selected by ``mst_neighbor_backend``.
    mst_neighbor_backend : {'auto', 'rinnd', 'pynndescent', 'mps_exact'}, default='auto'
        Neighbor search backend for dense Euclidean FAMST inputs. ``'auto'``
        prefers RINND when available, otherwise it uses the existing device-based
        choice. RINND search does not change the optimizer selected by ``device``.
    metric : {'euclidean', 'cosine'}, default='euclidean'
        Feature distance used to construct the spanning-tree graph. Cosine
        distance with FAMST uses the exact Prim backend.
    mst_neighbors : int, default=15
        Minimum initial approximate-neighbor count for ``mst_method='famst'``.
        FAMST targets the larger of this value and ``2 * n_msts``, subject to
        ``mst_max_neighbors``.
    include_knn_attraction : bool, default=False
        Include FAMST's approximate candidate-neighbor edges as additional
        rank-one attractive edges alongside the ranked spanning trees. This
        makes local neighborhoods denser and is available for Euclidean FAMST
        fits.
    mst_inter_component_edges : int, default=5
        FAMST candidate edges retained between each component pair selected by
        the representative MST.
    mst_representatives_per_component : int, default=10
        Maximum points sampled from each ANN component to select bridge-search
        component pairs with a representative MST.
    mst_max_neighbors : int or None, default=None
        Maximum approximate-neighbor count. ``None`` allows the FAMST builder to
        increase the count up to four times its starting neighbor count before
        reusing residual bottleneck edges.
    progress_callback : callable or None, default=None
        Optional function called with ``(completed_epochs, total_epochs)`` after
        each optimization epoch, including multilevel refinement epochs.
    embedding_snapshot_callback : callable or None, default=None
        Optional read-only observer called with (coordinates, completed_epochs, total_epochs)
        at the requested final-optimization epochs. Receives an independent copy.
    embedding_snapshot_epochs : tuple of int, default=()
        One-based epochs for the full embedding, not the coarse hierarchy.
    mst_progress_callback : callable or None, default=None
        Optional function called with ``(completed, total, detail)`` during MST
        construction and multilevel coarsening/refinement. FAMST's detail
        includes its current neighbor count.
    verbose : bool, default=False
        Print timestamped fit stages and display progress bars for graph
        construction, multilevel initialization, and optimization.
    input_preprocessor : {'text', 'image', 'graph'} or transformer, default=None
        Optional raw-input transformer to fit before IMSTE. Use
        :meth:`preprocessor` to select a modality preset with its options.
    """

    def __init__(
        self,
        n_msts: int = 5,
        n_components: int = 2,
        n_epochs: int = 2000,
        batch_size: int = 131072,
        learning_rate: float = 0.005,
        negative_ratio: int = 2,
        lambda_rep: float = 0.15,
        random_state: int | None = 42,
        epsilon: float = 1e-4,
        device: str = "cpu",
        logistic_margin: float = 1.0,
        logistic_temperature: float = 0.5,
        mst_method: str = "famst",
        mst_neighbors: int = 15,
        mst_inter_component_edges: int = 5,
        mst_max_neighbors: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        mst_progress_callback: Callable[[int, int, str], None] | None = None,
        verbose: bool = False,
        mst_representatives_per_component: int = 10,
        pca_init: bool = True,
        pca_init_scaling: str = "global",
        init_coordinates: object | None = None,
        multilevel_init: bool | None = None,
        multilevel_reduction_ratio: int = 32,
        multilevel_base_size: int = 512,
        multilevel_epochs: int = 1,
        metric: str = "euclidean",
        mst_neighbor_backend: str = "auto",
        include_knn_attraction: bool = False,
        input_preprocessor: object | str | None = None,
        label_strength: float = 0.0,
        target_strength: float = 0.0,
        target_bandwidth: float = 1.0,
        use_mst_sampling: bool = True,
        mst_sampling_threshold: int = 10,
        sampled_msts_per_epoch: int = 5,
        mst_sampling_mode: str = "edges",
        mst_later_edge_budget: float = 1.0,
        neighbor_repair: bool = False,
        neighbor_repair_neighbors: int = 5,
        neighbor_repair_min_mutual: int = 2,
        n_levels: int | None = _DEFAULT_LEVEL_COUNT,
        coarse_antifold_weight: float = 0.0,
        coarse_false_neighbor_weight: float = 0.10,
        coarse_false_neighbor_radius_multiplier: float = 3.0,
        group_pca_init: bool = True,
        coarse_landmark_layout: bool = True,
        coarse_landmark_power: float = 1.0,
        coarse_landmark_fade: float = 0.0,
        coarse_landmark_patch_scale: float = 1.1,
        point_false_neighbor_repair: bool = True,
        point_false_neighbor_min_distance: float = 0.0,
        point_false_neighbor_max_samples: int = 10000,
        embedding_snapshot_callback: Callable[[np.ndarray, int, int], None] | None = None,
        embedding_snapshot_epochs: tuple[int, ...] = (),
    ) -> None:
        self.n_msts = n_msts
        self.n_components = n_components
        self.n_epochs = n_epochs
        self.use_mst_sampling = use_mst_sampling
        self.mst_sampling_threshold = mst_sampling_threshold
        self.sampled_msts_per_epoch = sampled_msts_per_epoch
        self.mst_sampling_mode = mst_sampling_mode
        self.mst_later_edge_budget = mst_later_edge_budget
        self.neighbor_repair = neighbor_repair
        self.neighbor_repair_neighbors = neighbor_repair_neighbors
        self.neighbor_repair_min_mutual = neighbor_repair_min_mutual
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.negative_ratio = negative_ratio
        self.lambda_rep = lambda_rep
        self.label_strength = label_strength
        self.target_strength = target_strength
        self.target_bandwidth = target_bandwidth
        self.random_state = random_state
        self.pca_init = pca_init
        self.epsilon = epsilon
        self.device = device
        self.logistic_margin = logistic_margin
        self.logistic_temperature = logistic_temperature
        self.mst_method = mst_method
        self.mst_neighbors = mst_neighbors
        self.mst_inter_component_edges = mst_inter_component_edges
        self.mst_max_neighbors = mst_max_neighbors
        self.progress_callback = progress_callback
        self.mst_progress_callback = mst_progress_callback
        self.embedding_snapshot_callback = embedding_snapshot_callback
        self.embedding_snapshot_epochs = embedding_snapshot_epochs
        self.verbose = verbose
        self._active_progress_callback = progress_callback
        self._active_mst_progress_callback = mst_progress_callback
        self._progress_reporter = None
        self.mst_representatives_per_component = mst_representatives_per_component
        self.pca_init_scaling = pca_init_scaling
        self.init_coordinates = init_coordinates
        self.multilevel_init = multilevel_init
        self.n_levels = n_levels
        self.coarse_antifold_weight = coarse_antifold_weight
        self.coarse_false_neighbor_weight = coarse_false_neighbor_weight
        self.coarse_false_neighbor_radius_multiplier = coarse_false_neighbor_radius_multiplier
        self.group_pca_init = group_pca_init
        self.coarse_landmark_layout = coarse_landmark_layout
        self.coarse_landmark_power = coarse_landmark_power
        self.coarse_landmark_fade = coarse_landmark_fade
        self.coarse_landmark_patch_scale = coarse_landmark_patch_scale
        self.point_false_neighbor_repair = point_false_neighbor_repair
        self.point_false_neighbor_min_distance = point_false_neighbor_min_distance
        self.point_false_neighbor_max_samples = point_false_neighbor_max_samples
        self.multilevel_reduction_ratio = multilevel_reduction_ratio
        self.multilevel_base_size = multilevel_base_size
        self.multilevel_epochs = multilevel_epochs
        self.metric = metric
        self.mst_neighbor_backend = mst_neighbor_backend
        self.include_knn_attraction = include_knn_attraction
        self.input_preprocessor = input_preprocessor

    def _validated_fit_options(self) -> dict[str, object]:
        if not isinstance(self.verbose, (bool, np.bool_)):
            raise ValueError("verbose must be a boolean.")
        n_msts = _positive_integer("n_msts", self.n_msts)
        n_components = _positive_integer("n_components", self.n_components)
        if not isinstance(self.use_mst_sampling, (bool, np.bool_)):
            raise ValueError("use_mst_sampling must be a boolean.")
        _positive_integer("mst_sampling_threshold", self.mst_sampling_threshold, allow_zero=True)
        _positive_integer("sampled_msts_per_epoch", self.sampled_msts_per_epoch)
        if self.mst_sampling_mode not in ("edges", "trees"):
            raise ValueError("mst_sampling_mode must be 'edges' or 'trees'.")
        _finite_nonnegative("mst_later_edge_budget", self.mst_later_edge_budget)
        if not isinstance(self.neighbor_repair, (bool, np.bool_)):
            raise ValueError("neighbor_repair must be True or False.")
        repair_k = _positive_integer("neighbor_repair_neighbors", self.neighbor_repair_neighbors)
        repair_min = _positive_integer("neighbor_repair_min_mutual", self.neighbor_repair_min_mutual)
        if not 2 <= repair_min <= repair_k:
            raise ValueError("Minimum mutual neighbours must be between 2 and the repair neighbour count.")
        n_epochs = _positive_integer("n_epochs", self.n_epochs, allow_zero=True)
        batch_size = _positive_integer("batch_size", self.batch_size)
        negative_ratio = _positive_integer(
            "negative_ratio", self.negative_ratio, allow_zero=True
        )
        mst_neighbors = _positive_integer("mst_neighbors", self.mst_neighbors)
        inter_component_edges = _positive_integer(
            "mst_inter_component_edges", self.mst_inter_component_edges
        )
        representatives_per_component = _positive_integer(
            "mst_representatives_per_component",
            self.mst_representatives_per_component,
        )
        multilevel_reduction_ratio = _positive_integer(
            "multilevel_reduction_ratio", self.multilevel_reduction_ratio
        )
        if isinstance(self.n_levels, _DefaultLevelCount):
            if self.multilevel_init is not None:
                n_levels = None if self.multilevel_init else 0
            else:
                n_levels = 1 if self.multilevel_base_size == 512 else None
        else:
            n_levels = (None if self.n_levels is None else
                        _positive_integer("n_levels", self.n_levels, allow_zero=True))
        multilevel_base_size = _positive_integer(
            "multilevel_base_size", self.multilevel_base_size
        )
        multilevel_epochs = _positive_integer(
            "multilevel_epochs", self.multilevel_epochs, allow_zero=True
        )
        max_neighbors = (
            None
            if self.mst_max_neighbors is None
            else _positive_integer("mst_max_neighbors", self.mst_max_neighbors)
        )
        if self.mst_method not in {"prim", "famst"}:
            raise ValueError("mst_method must be either 'prim' or 'famst'.")
        if self.mst_neighbor_backend not in {
            "auto", "rinnd", "pynndescent", "mps_exact"
        }:
            raise ValueError(
                "mst_neighbor_backend must be one of 'auto', 'rinnd', "
                "'pynndescent', or 'mps_exact'."
            )
        if self.metric not in {"euclidean", "cosine"}:
            raise ValueError("metric must be either 'euclidean' or 'cosine'.")
        if self.mst_method == "famst" and self.metric != "euclidean":
            if self.mst_neighbor_backend in {"rinnd", "mps_exact"}:
                raise ValueError(
                    f"mst_neighbor_backend={self.mst_neighbor_backend!r} "
                    "requires dense Euclidean FAMST input."
                )
        if self.mst_method == "prim" and self.mst_neighbor_backend != "auto":
            raise ValueError(
                "mst_neighbor_backend applies only when mst_method='famst'."
            )
        if not isinstance(self.include_knn_attraction, (bool, np.bool_)):
            raise ValueError("include_knn_attraction must be a boolean.")
        if self.include_knn_attraction and self.mst_method != "famst":
            raise ValueError("include_knn_attraction requires mst_method='famst'.")
        if self.include_knn_attraction and self.metric != "euclidean":
            raise ValueError("include_knn_attraction requires metric='euclidean'.")
        learning_rate = _finite_nonnegative(
            "learning_rate", self.learning_rate, strictly_positive=True
        )
        lambda_rep = _finite_nonnegative("lambda_rep", self.lambda_rep)
        if lambda_rep > 1.0:
            raise ValueError("lambda_rep must be between 0 and 1 inclusive.")
        label_strength = _finite_nonnegative("label_strength", self.label_strength)
        target_strength = _finite_nonnegative("target_strength", self.target_strength)
        target_bandwidth = _finite_nonnegative(
            "target_bandwidth", self.target_bandwidth, strictly_positive=True
        )
        if label_strength > 0.0 and target_strength > 0.0:
            raise ValueError(
                "label_strength and target_strength are mutually exclusive; "
                "choose categorical or continuous-target supervision."
            )
        epsilon = _finite_nonnegative("epsilon", self.epsilon, strictly_positive=True)
        logistic_margin = _finite_nonnegative("logistic_margin", self.logistic_margin)
        logistic_temperature = _finite_nonnegative(
            "logistic_temperature", self.logistic_temperature, strictly_positive=True
        )
        if not isinstance(self.pca_init, (bool, np.bool_)):
            raise ValueError("pca_init must be a boolean.")
        if not isinstance(self.point_false_neighbor_repair, (bool, np.bool_)):
            raise ValueError("point_false_neighbor_repair must be a boolean.")
        if not isinstance(self.coarse_landmark_layout, (bool, np.bool_)):
            raise ValueError("coarse_landmark_layout must be a boolean.")
        landmark_power = _finite_nonnegative(
            "coarse_landmark_power", self.coarse_landmark_power, strictly_positive=True,
        )
        landmark_fade = _finite_nonnegative("coarse_landmark_fade", self.coarse_landmark_fade)
        if landmark_fade > 1:
            raise ValueError("coarse_landmark_fade must be at most one.")
        if not isinstance(self.group_pca_init, (bool, np.bool_)):
            raise ValueError("group_pca_init must be a boolean.")
        if self.multilevel_init is not None and not isinstance(self.multilevel_init, (bool, np.bool_)):
            raise ValueError("multilevel_init must be a boolean or None.")
        if not isinstance(self.pca_init_scaling, str) or self.pca_init_scaling not in {
            "global",
            "none",
        }:
            raise ValueError("pca_init_scaling must be either 'global' or 'none'.")
        if self.device not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError("device must be one of 'auto', 'cpu', 'mps', or 'cuda'.")
        resolved_device = "cpu"
        if self.device != "cpu":
            try:
                import torch
            except ImportError:
                if self.device != "auto":
                    raise RuntimeError(
                        f"device={self.device!r} requires PyTorch with a GPU backend. "
                        "Install it with `python -m pip install 'imste[gpu]'`."
                    )
            else:
                mps_backend = getattr(torch.backends, "mps", None)
                mps_available = (
                    mps_backend is not None and mps_backend.is_available()
                )
                cuda_available = torch.cuda.is_available()
                if self.device == "mps":
                    if not mps_available:
                        raise RuntimeError(
                            "device='mps' requires an MPS-capable PyTorch installation "
                            "on a Mac with a supported Apple GPU."
                        )
                    resolved_device = "mps"
                elif self.device == "cuda":
                    if not cuda_available:
                        raise RuntimeError(
                            "device='cuda' requires an available CUDA-capable GPU."
                        )
                    resolved_device = "cuda"
                elif mps_available:
                    resolved_device = "mps"
                elif cuda_available:
                    resolved_device = "cuda"
        return {
            "n_msts": n_msts,
            "n_components": n_components,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "negative_ratio": negative_ratio,
            "mst_neighbors": mst_neighbors,
            "inter_component_edges": inter_component_edges,
            "representatives_per_component": representatives_per_component,
            "max_neighbors": max_neighbors,
            "mst_neighbor_backend": self.mst_neighbor_backend,
            "include_knn_attraction": bool(self.include_knn_attraction),
            "learning_rate": learning_rate,
            "lambda_rep": lambda_rep,
            "label_strength": label_strength,
            "target_strength": target_strength,
            "target_bandwidth": target_bandwidth,
            "epsilon": epsilon,
            "logistic_margin": logistic_margin,
            "logistic_temperature": logistic_temperature,
            "pca_init": bool(self.pca_init),
            "group_pca_init": bool(self.group_pca_init),
            "point_false_neighbor_repair": bool(self.point_false_neighbor_repair),
            "point_false_neighbor_min_distance": _finite_nonnegative(
                "point_false_neighbor_min_distance", self.point_false_neighbor_min_distance,
            ),
            "point_false_neighbor_max_samples": _positive_integer(
                "point_false_neighbor_max_samples", self.point_false_neighbor_max_samples, allow_zero=True,
            ),
            "coarse_landmark_layout": bool(self.coarse_landmark_layout),
            "coarse_landmark_power": landmark_power,
            "coarse_landmark_fade": landmark_fade,
            "coarse_landmark_patch_scale": _finite_nonnegative(
                "coarse_landmark_patch_scale", self.coarse_landmark_patch_scale,
            ),
            "multilevel_init": (self.multilevel_init is None or bool(self.multilevel_init))
            if n_levels is None else n_levels > 0,
            "n_levels": n_levels,
            "coarse_antifold_weight": _finite_nonnegative("coarse_antifold_weight", self.coarse_antifold_weight),
            "coarse_false_neighbor_weight": _finite_nonnegative(
                "coarse_false_neighbor_weight", self.coarse_false_neighbor_weight,
            ),
            "coarse_false_neighbor_radius_multiplier": _finite_nonnegative(
                "coarse_false_neighbor_radius_multiplier", self.coarse_false_neighbor_radius_multiplier,
            ),
            "multilevel_reduction_ratio": multilevel_reduction_ratio,
            "multilevel_base_size": multilevel_base_size,
            "multilevel_epochs": multilevel_epochs,
            "pca_init_scaling": self.pca_init_scaling,
            "resolved_device": resolved_device,
            "metric": self.metric,
        }

    def _activate_progress_reporting(self) -> None:
        """Combine user callbacks with the built-in verbose progress display."""
        self._active_progress_callback = self.progress_callback
        self._active_mst_progress_callback = self.mst_progress_callback
        self._progress_reporter = None
        if not self.verbose:
            return

        from ._progress import IMSTEProgressReporter

        reporter = IMSTEProgressReporter(self)
        reporter.start()
        self._progress_reporter = reporter

        def report_epochs(completed: int, total: int) -> None:
            if self.progress_callback is not None:
                self.progress_callback(completed, total)
            reporter.epoch_callback(completed, total)

        def report_stages(completed: int, total: int, detail: str) -> None:
            if self.mst_progress_callback is not None:
                self.mst_progress_callback(completed, total, detail)
            reporter.mst_callback(completed, total, detail)

        self._active_progress_callback = report_epochs
        self._active_mst_progress_callback = report_stages

    def _mst_sampling_budget(self, schedule_by_rank):
        if self.use_mst_sampling and schedule_by_rank and self.n_msts > self.mst_sampling_threshold:
            return min(self.n_msts, self.sampled_msts_per_epoch)
        return None

    def _fit_edges(
        self,
        *,
        n_samples: int,
        n_components: int,
        edges: np.ndarray,
        tree_ranks: np.ndarray,
        fit_started: float,
        resolved_device: str,
        schedule_by_rank: bool,
        X_checked: object | None = None,
        X_original: object | None = None,
        labels: object | None = None,
        initialization_features: object | None = None,
        initial_coordinates: object | None = None,
        **options,
    ) -> "IteratedMinimumSpanningTreeEmbedder":
        """Optimize coordinates from a graph and attach fitted diagnostics.

        ``X_checked`` distinguishes feature-based fits from ``fit_graph``.
        Feature inputs can provide PCA initialization, while
        ``initial_coordinates`` directly supplies the optimizer's starting
        coordinates when present.
        """
        if options["target_strength"] > 0.0:
            label_multipliers = _target_edge_multipliers(
                labels,
                edges,
                options["target_strength"],
                options["target_bandwidth"],
                n_samples,
            )
        else:
            label_multipliers = _label_edge_multipliers(
                labels,
                edges,
                options["label_strength"],
                n_samples,
            )
        effective_edge_weights = (
            1.0 / np.asarray(tree_ranks, dtype=np.float64) * label_multipliers
        )
        self.optimization_edge_weights_ = _normalized_edge_weights(
            tree_ranks, label_multipliers
        )
        embedding_started = time.perf_counter()
        self.multilevel_initialization_time_ = 0.0
        self.hierarchy_grouping_levels_ = []
        self._landmark_target = None
        self.landmark_translation_updates_ = 0
        self.landmark_local_charts_ = 0
        self.point_false_neighbor_repair_ = None
        self.multilevel_level_sizes_ = []
        rng = np.random.RandomState(self.random_state)
        seed = int(rng.randint(0, np.iinfo(np.int32).max))
        pca_features = (
            X_checked if initialization_features is None else initialization_features
        )
        if initial_coordinates is not None:
            coordinates = check_array(
                initial_coordinates, dtype=np.float64, ensure_2d=True
            )
            if coordinates.shape != (n_samples, n_components):
                raise ValueError(
                    "init_coordinates must have shape "
                    f"({n_samples}, {n_components}); got {coordinates.shape}."
                )
            coordinates = coordinates.astype(np.float32, copy=True)
        elif options["multilevel_init"]:
            multilevel_started = time.perf_counter()
            coordinates = self._multilevel_initialization(
                n_samples,
                n_components,
                edges,
                tree_ranks,
                resolved_device,
                pca_features,
                options,
                base_weights=effective_edge_weights,
            )
            self.multilevel_initialization_time_ = (
                time.perf_counter() - multilevel_started
            )
            if self._progress_reporter is not None:
                self._progress_reporter.multilevel_finished()
                self._progress_reporter.phase_finished(
                    "Multilevel initialization",
                    self.multilevel_initialization_time_,
                )
            if coordinates is None:
                coordinates = self._default_initialization(
                    rng, pca_features, n_samples, n_components, options
                )
        elif pca_features is not None and options["pca_init"]:
            coordinates = _standardized_pca_initialization(
                pca_features, n_components, self.random_state
            )
            coordinates = _scale_initialization_coordinates(
                coordinates, options["pca_init_scaling"]
            ).astype(np.float32)
        else:
            coordinates = (
                rng.standard_normal((n_samples, n_components)) * 1e-3
            ).astype(np.float32)
        optimizer_profile = {"negative_sampling": 0.0, "coordinate_updates": 0.0}

        def record_optimizer_timing(
            sampling_seconds: float, update_seconds: float
        ) -> None:
            optimizer_profile["negative_sampling"] += sampling_seconds
            optimizer_profile["coordinate_updates"] += update_seconds

        optimizer = optimize_embedding
        if resolved_device in {"mps", "cuda"}:
            from functools import partial

            from ._optimizer_torch import optimize_embedding_torch

            optimizer = partial(
                optimize_embedding_torch, device_type=resolved_device
            )
            optimizer_batch_size = options["batch_size"]
        else:
            optimizer_batch_size = None
        optimizer_kwargs = dict(
            n_epochs=options["n_epochs"],
            learning_rate=options["learning_rate"],
            negative_ratio=options["negative_ratio"],
            lambda_rep=options["lambda_rep"],
            epsilon=options["epsilon"],
            margin=options["logistic_margin"],
            temperature=options["logistic_temperature"],
            random_state=seed,
            schedule_by_rank=schedule_by_rank,
            progress_callback=self._active_progress_callback,
            timing_callback=record_optimizer_timing,
            snapshot_callback=self.embedding_snapshot_callback,
            snapshot_epochs=frozenset(self.embedding_snapshot_epochs),
        )
        if options["label_strength"] > 0.0 or options["target_strength"] > 0.0:
            optimizer_kwargs["edge_weights"] = (
                label_multipliers
                if schedule_by_rank
                else effective_edge_weights
            )
        budget = self._mst_sampling_budget(schedule_by_rank)
        self.effective_mst_sampling_budget_ = None
        self.effective_mst_edge_budget_ = None
        if budget is not None and self.mst_sampling_mode == "edges":
            first_count = int(np.count_nonzero(tree_ranks == 1))
            self.effective_mst_edge_budget_ = int(
                min(len(tree_ranks) - first_count, self.mst_later_edge_budget * first_count)
            )
            optimizer_kwargs["sampled_later_edges"] = self.effective_mst_edge_budget_
        elif budget is not None:
            self.effective_mst_sampling_budget_ = budget
            optimizer_kwargs["sampled_msts_per_epoch"] = budget
        if optimizer_batch_size is not None:
            optimizer_kwargs["batch_size"] = optimizer_batch_size
        if self._active_mst_progress_callback is not None:
            self._active_mst_progress_callback(
                0,
                max(options["n_epochs"], 1),
                "Final embedding optimization",
            )
        final_optimization_started = time.perf_counter()
        landmark_callback = None
        used_landmarks = self._landmark_target is not None
        if self._landmark_target is not None and options["coarse_landmark_fade"]:
            from ._coarse_landmarks import FadingGroupTranslations

            groups, centres = self._landmark_target
            landmark_callback = FadingGroupTranslations(
                groups, centres, options["n_epochs"], options["coarse_landmark_fade"],
            )
            if landmark_callback.schedule:
                optimizer_kwargs["coordinate_callback"] = landmark_callback
        self._landmark_target = None
        optimizer(coordinates, edges, tree_ranks, **optimizer_kwargs)
        if landmark_callback is not None:
            self.landmark_translation_updates_ = landmark_callback.applied
        self.final_embedding_optimization_time_ = (
            time.perf_counter() - final_optimization_started
        )
        if self._progress_reporter is not None:
            self._progress_reporter.phase_finished(
                "Final embedding optimization",
                self.final_embedding_optimization_time_,
            )
        if self._active_mst_progress_callback is not None:
            self._active_mst_progress_callback(
                options["n_epochs"],
                max(options["n_epochs"], 1),
                "Final embedding optimization",
            )

        if (used_landmarks and X_checked is not None and n_components == 2
                and options["n_epochs"] > 0 and options["point_false_neighbor_repair"]
                and 3 <= n_samples <= options["point_false_neighbor_max_samples"]
                and options["metric"] in {"euclidean", "cosine"}):
            from ._point_false_neighbors import repair_false_neighbors

            if self._active_mst_progress_callback is not None:
                self._active_mst_progress_callback(0, 1, "Repairing false neighbours")
            repaired = repair_false_neighbors(
                X_checked, coordinates, n_neighbors=min(10, n_samples-1),
                metric=options["metric"],
                radius_multiplier=options["coarse_false_neighbor_radius_multiplier"],
                min_source_distance=options["point_false_neighbor_min_distance"],
            )
            coordinates = repaired.embedding.copy()
            self.point_false_neighbor_repair_ = {
                "before": repaired.before, "after": repaired.after, "passes": repaired.passes,
            }
            if self._active_mst_progress_callback is not None:
                self._active_mst_progress_callback(1, 1, "Repaired false neighbours")

        self.embedding_optimization_time_ = time.perf_counter() - embedding_started
        self.optimizer_negative_sampling_time_ = optimizer_profile["negative_sampling"]
        self.optimizer_coordinate_update_time_ = optimizer_profile["coordinate_updates"]
        self.device_ = resolved_device
        self.embedding_ = coordinates.copy()
        self.graph_edges_ = edges.copy()
        self.graph_ranks_ = tree_ranks.copy()
        self.graph_weights_ = 1.0 / tree_ranks.astype(np.float64)
        if X_checked is not None:
            if hasattr(self, "n_samples_fit_"):
                del self.n_samples_fit_
            self.n_features_in_ = X_checked.shape[1]
            if hasattr(X_original, "columns") and all(
                isinstance(column, str) for column in X_original.columns
            ):
                self.feature_names_in_ = np.asarray(X_original.columns, dtype=object)
            elif hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
            self.X_fit_ = X_checked.copy()
            self.graph_input_ = False
        else:
            for name in ("n_features_in_", "feature_names_in_", "X_fit_"):
                if hasattr(self, name):
                    delattr(self, name)
            self.n_samples_fit_ = n_samples
            self.graph_input_ = True
        self.fit_time_ = time.perf_counter() - fit_started
        return self

    def _default_initialization(
        self, rng, pca_features, n_samples, n_components, options
    ):
        if pca_features is not None and options["pca_init"]:
            coordinates = _standardized_pca_initialization(
                pca_features, n_components, self.random_state
            )
            return _scale_initialization_coordinates(
                coordinates, options["pca_init_scaling"]
            ).astype(np.float32)
        return (rng.standard_normal((n_samples, n_components)) * 1e-3).astype(
            np.float32
        )

    def _multilevel_initialization(
        self,
        n_samples,
        n_components,
        edges,
        ranks,
        resolved_device,
        pca_features,
        options,
        *,
        base_weights: np.ndarray,
    ):
        levels = build_multilevel_hierarchy(
            n_samples,
            edges,
            ranks,
            base_weights=base_weights,
            reduction_ratio=options["multilevel_reduction_ratio"],
            base_size=options["multilevel_base_size"],
            n_levels=options["n_levels"],
            progress_callback=self._active_mst_progress_callback,
        )
        self.multilevel_level_sizes_ = [int(labels.max()) + 1 for labels, _, _ in levels]
        if not levels:
            return None
        if self._progress_reporter is not None:
            self._progress_reporter.begin_multilevel_refinement(
                len(levels), options["multilevel_epochs"]
            )

        quotient_edges = np.asarray(edges, dtype=np.int64)
        quotient_weights = np.asarray(base_weights, dtype=np.float64).copy()
        n_nodes = n_samples
        for labels, _, _ in levels:
            n_nodes = int(labels.max()) + 1
            if quotient_edges.size:
                left, right = labels[quotient_edges[:, 0]], labels[quotient_edges[:, 1]]
                crossing = left != right
                quotient_edges, quotient_weights = _canonical_edges(
                    np.column_stack((left[crossing], right[crossing])),
                    quotient_weights[crossing],
                )
            else:
                quotient_edges = np.empty((0, 2), dtype=np.int64)
                quotient_weights = np.empty(0, dtype=np.float64)

        if pca_features is not None and options["pca_init"]:
            if n_nodes < 2:
                coordinates = np.zeros((n_nodes, n_components), dtype=np.float32)
            else:
                coarse_labels = np.arange(n_samples, dtype=np.int64)
                for labels, _, _ in levels:
                    coarse_labels = labels[coarse_labels]
                coarse_features = aggregate_features_by_group(
                    pca_features, coarse_labels
                )
                coordinates = _standardized_pca_initialization(
                    coarse_features, n_components, self.random_state
                )
                coordinates = _scale_initialization_coordinates(
                    coordinates, options["pca_init_scaling"]
                ).astype(np.float32)
        else:
            seed_rng = np.random.RandomState(self.random_state)
            coordinates = (
                seed_rng.standard_normal((n_nodes, n_components)) * 1e-3
            ).astype(np.float32)
        optimizer = optimize_embedding
        if resolved_device in {"mps", "cuda"}:
            from functools import partial

            from ._optimizer_torch import optimize_embedding_torch

            optimizer = partial(
                optimize_embedding_torch, device_type=resolved_device
            )
        original_groups = []
        # A hierarchy with no feature-space geometry still works as before.
        # Cosine-normalized inputs use the original cosine ranking via their
        # equivalent Euclidean chord distances.
        if pca_features is not None and options["metric"] in {"euclidean", "cosine"}:
            groups = np.arange(n_samples, dtype=np.intp)
            for labels, _, _ in levels:
                groups = labels[groups]
                original_groups.append(groups)
        use_landmarks = options["coarse_landmark_layout"] and bool(original_groups)
        pca_group_placement = (
            not use_landmarks
            and options["n_levels"] == 1
            and options["group_pca_init"]
            and options["pca_init"]
            and n_components == 2
            and n_nodes >= 4
            and pca_features is not None
            and pca_features.shape[1] >= 2
        )
        for level_index in range(len(levels), -1, -1):
            level_edges = quotient_edges if level_index == len(levels) else None
            level_weights = quotient_weights if level_index == len(levels) else None
            if level_index != len(levels):
                labels, level_edges, level_weights = levels[level_index]
                if self._active_mst_progress_callback is not None:
                    self._active_mst_progress_callback(
                        0,
                        max(n_samples, 1),
                        f"Expanding level {len(levels) - level_index}",
                    )
                coordinates = expand_coordinates(
                    labels,
                    level_edges,
                    level_weights,
                    coordinates,
                    random_state=None
                    if self.random_state is None
                    else self.random_state + level_index,
                )
                if self._active_mst_progress_callback is not None:
                    self._active_mst_progress_callback(
                        n_samples,
                        max(n_samples, 1),
                        f"Expanded level {len(levels) - level_index}",
                    )
            if level_edges.size and options["multilevel_epochs"]:
                if self._active_mst_progress_callback is not None:
                    self._active_mst_progress_callback(
                        0,
                        options["multilevel_epochs"],
                        f"Refining level {level_index + 1}",
                    )
                kwargs = dict(
                    n_epochs=options["multilevel_epochs"],
                    learning_rate=options["learning_rate"],
                    negative_ratio=options["negative_ratio"],
                    lambda_rep=options["lambda_rep"],
                    epsilon=options["epsilon"],
                    margin=options["logistic_margin"],
                    temperature=options["logistic_temperature"],
                    random_state=None
                    if self.random_state is None
                    else self.random_state + level_index,
                    schedule_by_rank=False,
                    edge_weights=level_weights,
                    progress_callback=self._active_progress_callback,
                )
                if resolved_device in {"mps", "cuda"}:
                    kwargs["batch_size"] = options["batch_size"]
                ranks_at_level = np.ones(len(level_edges), dtype=np.int32)
                optimizer(coordinates, level_edges, ranks_at_level, **kwargs)
                if self._active_mst_progress_callback is not None:
                    self._active_mst_progress_callback(
                        options["multilevel_epochs"],
                        options["multilevel_epochs"],
                        f"Refined level {level_index + 1}",
                    )
            if level_index and original_groups:
                from ._hierarchy_grouping import refine_quotient_hierarchy

                if self._active_mst_progress_callback is not None:
                    self._active_mst_progress_callback(
                        0, 1, f"Preserving coarse groups ({len(coordinates):,} nodes)"
                    )
                diagnostic = refine_quotient_hierarchy(
                    coordinates, pca_features, original_groups[level_index - 1],
                    random_state=None if self.random_state is None
                    else self.random_state + len(levels) - level_index,
                    antifold_weight=options["coarse_antifold_weight"] if level_index == 1 else 0.0,
                    false_neighbor_weight=(
                        0.0 if pca_group_placement else options["coarse_false_neighbor_weight"]
                    ),
                    false_neighbor_radius_multiplier=options["coarse_false_neighbor_radius_multiplier"],
                    edges=level_edges,
                )
                if use_landmarks:
                    from ._coarse_landmarks import layout_coarse_landmarks

                    groups = original_groups[level_index - 1]
                    layout = layout_coarse_landmarks(
                        coordinates, pca_features, groups, power=options["coarse_landmark_power"],
                    )
                    if layout is not None:
                        centres, landmark_info = layout
                        coordinates[:] = centres
                        diagnostic = {**(diagnostic or {"nodes": len(coordinates)}), **landmark_info}
                        if level_index == 1:
                            self._landmark_target = (groups, centres.copy())
                if diagnostic is not None:
                    self.hierarchy_grouping_levels_.append(diagnostic)
                if self._active_mst_progress_callback is not None:
                    self._active_mst_progress_callback(
                        1, 1, f"Preserved coarse groups ({len(coordinates):,} nodes)"
                    )
        if pca_group_placement:
            labels = levels[0][0]
            _place_expanded_groups(coordinates, pca_features, labels, self.random_state)
            if original_groups and options["coarse_false_neighbor_weight"]:
                from ._coarse_false_neighbors import refine_aligned_centres

                diagnostic = refine_aligned_centres(
                    coordinates, pca_features, labels,
                    weight=options["coarse_false_neighbor_weight"],
                    radius_multiplier=options["coarse_false_neighbor_radius_multiplier"],
                )
                if (self.hierarchy_grouping_levels_
                        and self.hierarchy_grouping_levels_[-1]["nodes"] == diagnostic["nodes"]):
                    self.hierarchy_grouping_levels_[-1].update(diagnostic)
                else:
                    self.hierarchy_grouping_levels_.append(diagnostic)
        if self._landmark_target is not None and options["coarse_landmark_patch_scale"]:
            from ._coarse_landmarks import initialize_local_charts

            groups, _ = self._landmark_target
            self.landmark_local_charts_ = initialize_local_charts(
                coordinates, pca_features, groups, scale=options["coarse_landmark_patch_scale"],
            )
        return coordinates

    def _apply_neighbor_repair(self, features):
        self.neighbor_repair_time_ = 0.0
        self.neighbor_repair_moved_ = 0
        if not self.neighbor_repair or features is None or self.n_components != 2:
            return
        from ._neighbor_repair import centroid_repair

        started = time.perf_counter()
        callback = self._active_mst_progress_callback
        if callback is not None:
            callback(0, 1, "Centroid neighbour repair")
        self.embedding_, self.neighbor_repair_moved_ = centroid_repair(
            features, self.embedding_, k=int(self.neighbor_repair_neighbors),
            min_mutual=int(self.neighbor_repair_min_mutual), metric=self.metric,
            random_state=self.random_state,
        )
        self.neighbor_repair_time_ = time.perf_counter() - started
        if callback is not None:
            callback(1, 1, "Centroid neighbour repair")

    def fit(self, X: object, y: object = None) -> "IteratedMinimumSpanningTreeEmbedder":
        """Fit the embedding and store coordinates for the input rows.

        When ``label_strength`` is positive, ``y`` must contain one categorical
        label per row. When ``target_strength`` is positive, ``y`` must contain
        one numeric target per row. In either mode, ``None`` and NaN entries
        are treated as unknown and do not alter incident edge weights.

        Dense and CSR feature matrices are accepted. By default, standardized
        PCA scores are uniformly scaled by their global maximum absolute value
        so every coordinate fits in ``[-1, 1]``. Set
        ``pca_init_scaling="none"`` to preserve raw magnitudes, or
        ``pca_init=False`` to use the seeded random start. Supplying
        ``init_coordinates`` starts from those coordinates instead and takes
        precedence over either setting.

        Successful fits expose stage timings in seconds: `graph_construction_time_`,
        `multilevel_initialization_time_`, `final_embedding_optimization_time_`,
        `embedding_optimization_time_`, `optimizer_negative_sampling_time_`,
        `optimizer_coordinate_update_time_`, and total `fit_time_`.
        GPU backends report negative
        sampling and coordinate updates as one combined duration to avoid
        per-batch device event recording on long fits.
        """
        fit_started = time.perf_counter()
        if self.input_preprocessor is None:
            if hasattr(self, "preprocessor_"):
                del self.preprocessor_
        else:
            from sklearn.base import clone

            from ._preprocessing import fit_transform_input, make_preprocessor

            configured = self.input_preprocessor
            if isinstance(configured, str):
                configured = make_preprocessor(configured)
            self.preprocessor_ = clone(configured)
            X = fit_transform_input(self.preprocessor_, X, y)
        options = self._validated_fit_options()
        X_checked = check_array(
            X, dtype=np.float64, ensure_2d=True, accept_sparse="csr"
        )
        n_samples = X_checked.shape[0]
        # Keep optional neighbour repair on the original, potentially sparse features.
        repair_features = X_checked
        if issparse(X_checked):
            X_checked = csr_matrix(X_checked)
            if self.mst_method == "famst":
                # FAMST's approximate-neighbor backends operate on dense
                # features. Keep accepting sparse caller input, but convert it
                # here so selecting the approximate method is sufficient.
                X_checked = X_checked.toarray()
        # Cosine distance depends only on row direction. Normalize with a
        # scale-first algorithm so very large finite inputs cannot overflow
        # scikit-learn's dot products during distance calculation or PCA init.
        metric_features = (
            _cosine_safe_normalize(X_checked)
            if options["metric"] == "cosine"
            else X_checked
        )
        if n_samples < 2:
            raise ValueError("X must contain at least two samples to construct an MST.")
        if options["include_knn_attraction"] and n_samples <= max(
            options["mst_neighbors"], 2 * options["n_msts"]
        ) + 1:
            raise ValueError(
                "include_knn_attraction requires enough samples for FAMST "
                "approximate-neighbor search."
            )
        self._activate_progress_reporting()
        graph_started = time.perf_counter()
        candidate_neighbor_edges: list[np.ndarray] = []
        candidate_edges_callback = (
            candidate_neighbor_edges.append
            if options["include_knn_attraction"]
            else None
        )

        edges, tree_ranks = build_mst_edges(
            metric_features,
            n_msts=options["n_msts"],
            random_state=self.random_state,
            method=self.mst_method,
            neighbors=options["mst_neighbors"],
            inter_component_edges=options["inter_component_edges"],
            max_neighbors=options["max_neighbors"],
            representatives_per_component=options["representatives_per_component"],
            neighbor_device=options["resolved_device"],
            neighbor_backend=options["mst_neighbor_backend"],
            progress_callback=self._active_mst_progress_callback,
            return_ranks=True,
            metric=options["metric"],
            candidate_edges_callback=candidate_edges_callback,
        )
        tree_ranks = np.asarray(tree_ranks, dtype=np.int32)
        if options["include_knn_attraction"]:
            if not candidate_neighbor_edges:
                raise RuntimeError(
                    "FAMST did not expose candidate neighbors for attraction; "
                    "try a larger input or disable include_knn_attraction."
                )
            edges, tree_ranks = _append_candidate_attraction_edges(
                edges,
                tree_ranks,
                candidate_neighbor_edges[-1],
                n_samples,
            )
        self.graph_construction_time_ = time.perf_counter() - graph_started
        if self._progress_reporter is not None:
            self._progress_reporter.phase_finished(
                "MST graph construction", self.graph_construction_time_
            )
        self._fit_edges(
            n_samples=n_samples,
            n_components=options["n_components"],
            edges=edges,
            tree_ranks=tree_ranks,
            fit_started=fit_started,
            resolved_device=options["resolved_device"],
            schedule_by_rank=self.mst_method != "prim",
            X_checked=X_checked,
            X_original=X,
            labels=y,
            initialization_features=metric_features,
            initial_coordinates=self.init_coordinates,
            **{
                name: value
                for name, value in options.items()
                if name not in {
                    "n_components", "n_msts", "resolved_device",
                    "mst_neighbor_backend", "include_knn_attraction",
                }
            },
        )
        self._apply_neighbor_repair(repair_features)
        self.fit_time_ = time.perf_counter() - fit_started
        if self._progress_reporter is not None:
            self._progress_reporter.finish()
        return self

    def preprocessor(self, preprocessor: str | object, **options: object):
        """Attach an input transformer for raw text, images, graphs, or features.

        ``preprocessor`` may be ``'text'`` or ``'image'`` for the optional
        EmbeddingGemma 2 model, ``'graph'`` for NSPPK, or any scikit-learn-
        compatible transformer. The transformer is fitted before IMSTE when
        :meth:`fit` or :meth:`fit_transform` is called. This method configures
        and returns this estimator for chaining.

        Text and image presets accept ``model_name`` (default
        ``'google/embeddinggemma-2'``), ``batch_size`` (default 32), and
        ``device`` (default ``None``). Graph preset options are passed to
        ``NSPPK``. Custom transformers do not accept additional options.

        Parameters
        ----------
        preprocessor : {'text', 'image', 'graph'} or transformer
            Modality preset or transformer implementing ``fit`` and
            ``transform``.
        **options
            Preset-specific options.

        Returns
        -------
        self
            The configured IMSTE estimator.
        """
        from ._preprocessing import make_preprocessor

        self.input_preprocessor = make_preprocessor(
            preprocessor, options=options
        )
        return self

    def tune(
        self,
        X: object,
        y: object,
        *,
        search_space: Mapping[str, object] | None = None,
        k: int = 5,
        n_samples: int = 40,
        n_initial_points: int = 20,
        coverage_weight: float = 0.4,
        scoring: str | Callable | None = None,
        trial_callback: Callable[[dict[str, object]], None] | None = None,
        verbose: bool = False,
        task: str = "classification",
    ):
        """Tune settings for classification or continuous-target regression.

        For classification, each unsupervised search trial fits IMSTE once on
        all rows in ``X``; labels are used only to score the transductive
        embedding with shuffled, stratified five-fold cross-validation.
        Supervised classification uses one fit per fold with held-out labels
        masked. Regression uses shuffled five-fold validation and fits one
        embedding per fold when positive target supervision is active. Numeric
        ``(low, high)`` tuples
        define inclusive bounds, with integer or continuous dimensions inferred
        from the estimator parameter's declared default type. Parameters with
        a ``None`` default use their current value or the tuple endpoint types.
        Lists define explicit values
        to try, including categorical choices; tuples are reserved for numeric
        bounds. If ``search_space`` is omitted, the search varies ``n_msts``
        from 3 to 30, ``learning_rate`` from 0.01 to 0.1, ``negative_ratio``
        from 1 to 10. The first
        ``min(n_initial_points, n_samples)`` trials use
        Latin hypercube sampling; remaining trials use Gaussian-process Bayesian
        optimization.

        Trials maximize ``(1 - coverage_weight) * score +
        coverage_weight * spatial_coverage``. For ``task='classification'``,
        ``scoring`` accepts a
        scikit-learn scorer name or scorer callable, plus the shortcuts
        ``"accuracy"``, ``"roc"`` (macro one-vs-rest ROC AUC), ``"apr"``
        (average precision), and ``"f-score"`` (macro F1). Spatial coverage
        is normalized to [0, 1] from a robust, quantile-scaled 2D occupancy
        entropy score.
        The default ``coverage_weight=0.4`` gives the selected scorer 60% of the
        objective; set it to zero to tune the scorer alone. Accuracy is also
        recorded separately for every classification trial.

        For ``task='regression'``, ``y`` must be one finite, non-constant
        numeric target and ``scoring`` is ``None`` or ``"r2"``. Layout fits
        use continuous target-aware edge attraction when ``target_strength``
        is positive. Shuffled five-fold KFold scores a k-NN regressor using
        each embedding. Validation targets are masked during every supervised
        fold fit. R² is mapped smoothly to [0, 1] before it is combined with
        spatial coverage; raw R², MAE, RMSE, and Spearman correlation are
        retained as diagnostics. By default, regression tuning searches
        ``target_strength`` over (0, 4) and ``target_bandwidth`` over
        (0.25, 2) in robust target-scale units.

        ``trial_callback``, when supplied, is called after each completed trial
        with task-specific metrics, coverage and objective scores, the
        best-so-far metrics and parameters, and a copy of that trial's
        embedding. This is useful for displaying live progress in a notebook.

        ``verbose`` controls progress output from the optimizer and trial/final
        estimator fits. It defaults to ``False``; ``trial_callback`` remains
        independent and is silent when omitted.

        The best configuration is then fitted on all rows and stored on this
        estimator. The returned scikit-optimize ``OptimizeResult`` contains the
        separate trial metrics, the selected parameters, and final embedding.
        ``best_score`` is raw accuracy or R² depending on ``task``;
        ``best_objective`` is the value optimized by Bayesian search.
        ``n_components`` is fixed to 2 during tuning.

        Parameters
        ----------
        X, y : array-like
            Feature rows and corresponding class labels or a single numeric
            regression target, depending on ``task``.
        search_space : mapping
            Estimator parameter names mapped to numeric ``(low, high)`` tuple
            bounds or lists of explicit values to try. ``None`` uses defaults for
            ``n_msts`` (3–30), ``learning_rate`` (0.01–0.1), ``negative_ratio``
            (1–10).
        k : int, default=5
            Number of neighbors in the k-NN scoring classifier or regressor.
        n_samples : int, default=40
            Total number of parameter configurations to evaluate, including
            initial Latin hypercube trials.
        n_initial_points : int, default=20
            Maximum number of initial Latin hypercube trials.
        coverage_weight : float, default=0.4
            Weight of spatial coverage in the combined objective, from zero to
            one. The selected scorer receives the remaining weight.
        scoring : str or callable or None, default=None
            Classification scorer name/callable or regression ``"r2"``.
            ``None`` selects accuracy for classification and R² for regression.
        trial_callback : callable or None, default=None
            Function receiving a trial-result dictionary after each evaluation.
        verbose : bool, default=False
            Whether to show optimizer and estimator fit progress.
        task : {'classification', 'regression'}, default='classification'
            Whether to tune a class-separating layout or a continuous-target-
            shaped layout.

        Returns
        -------
        scikit-optimize OptimizeResult
            Search history with task-appropriate scores, coverage, and combined
            objective values, plus the best fitted embedding.
            The estimator exposes ``best_params_``, ``best_score_`` (selected
            scorer), ``best_coverage_``, ``best_objective_``, and
            ``tune_result_``. Regression also exposes ``best_r2_``,
            ``best_mae_``, ``best_rmse_``, and ``best_spearman_``.
        """
        from ._tuning import tune_estimator

        return tune_estimator(
            self,
            X,
            y,
            search_space=search_space,
            k=k,
            n_samples=n_samples,
            n_initial_points=n_initial_points,
            coverage_weight=coverage_weight,
            scoring=scoring,
            trial_callback=trial_callback,
            verbose=verbose,
            task=task,
        )

    def fit_transform(self, X: object, y: object = None) -> np.ndarray:
        """Fit and return the optimized embedding."""
        self.fit(X, y=y)
        return self.embedding_.copy()

    def outliers(
        self,
        *,
        k: int = 20,
        n_components: int | Iterable[int] | None = None,
        y: object = None,
    ) -> "OutlierDetectionResult":
        """Score local outliers in one or more embedding dimensions.

        Fit this estimator first with ``fit`` or ``fit_transform``. Its
        current fitted dimension is scored when ``n_components`` is omitted.
        Supply an integer sequence to refit cloned estimators at those
        dimensions and aggregate their anomaly rankings. The original fitted
        estimator is not changed.

        Parameters
        ----------
        k : int, default=20
            Number of embedding-space neighbors used for LOF and reciprocal
            neighbor counts.
        n_components : int or sequence of int, default=None
            Embedding dimensions to evaluate. ``None`` scores the current
            fitted embedding. For example, ``[5, 10, 30]`` fits each dimension
            and ranks samples by their mean LOF rank across those fits.
        y : array-like, default=None
            Labels to pass when refitting dimensions if ``label_strength`` is
            positive. Labels are not needed to score the current embedding.

        Returns
        -------
        OutlierDetectionResult
            Aggregate ranks and diagnostics. The result's estimator, embedding,
            LOF scores, and reciprocal-neighbor counts describe its first
            requested dimension; this estimator remains unchanged.
        """
        from ._outliers import _outlier_result

        return _outlier_result(self, k=k, n_components=n_components, y=y)
