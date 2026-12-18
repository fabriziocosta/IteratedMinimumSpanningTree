"""Sparse-graph fitting and feature-transform methods for IMSTE."""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, issparse
from sklearn.base import clone
from sklearn.utils.validation import check_array, check_is_fitted

from .mst import iterated_graph_edges


class _EstimatorGraphMethods:

    def fit_graph(
        self,
        distance_graph: sparse.spmatrix,
        *,
        y: object | None = None,
        init_features: object | None = None,
        init_coordinates: object | None = None,
    ) -> "IteratedMinimumSpanningTreeEmbedder":
        """Fit directly from a sparse graph whose stored values are distances.

        Every explicitly stored off-diagonal entry is a candidate edge; an
        implicit sparse zero means that no edge is available. Edges are treated
        as undirected, reciprocal entries use their smaller distance, and
        explicit zero-distance edges are retained. The graph's connected
        components define separate spanning forests. Later iterations reuse
        short edges when necessary and increase their ranks, which reduces
        their attraction weights.

        When ``label_strength`` is positive, ``y`` supplies categorical labels;
        when ``target_strength`` is positive, it supplies numeric targets.
        ``None`` and NaN entries are treated as unknown in either mode.
        ``init_features`` optionally supplies the sample-by-feature matrix used
        for standardized PCA initialization and optional density compaction.
        Compaction requires features. ``init_coordinates`` can instead
        supply a complete initial embedding with one row per graph node and one
        column per output dimension; it takes precedence over PCA and the
        estimator's ``init_coordinates`` parameter. All rows must follow the
        graph's order. Initialization affects coordinates only; graph edges
        still determine the optimization objective. Without either form of
        initialization, the seeded random start is used. The fitted coordinates
        are available as ``embedding_``; feature-based ``transform`` is
        unavailable after ``fit_graph``.
        """
        if self.stepwise_refinement:
            raise ValueError("Stepwise refinement requires feature-based fit(X), not fit_graph().")
        if hasattr(self, "stepwise_embedding_"):
            del self.stepwise_embedding_
        self.stepwise_intermediate_time_ = 0.0
        fit_started = time.perf_counter()
        options = self._validated_fit_options()
        if options["include_knn_attraction"]:
            raise ValueError(
                "include_knn_attraction is available for feature-based fit(X), "
                "not fit_graph()."
            )
        if not sparse.issparse(distance_graph):
            raise ValueError("distance_graph must be a SciPy sparse matrix.")
        if (
            distance_graph.ndim != 2
            or distance_graph.shape[0] != distance_graph.shape[1]
        ):
            raise ValueError("distance_graph must be square.")
        if distance_graph.shape[0] < 2:
            raise ValueError("distance_graph must contain at least two samples.")

        initialization_features = None
        if init_features is not None:
            initialization_features = check_array(
                init_features, dtype=np.float64, ensure_2d=True, accept_sparse="csr"
            )
            if issparse(initialization_features):
                initialization_features = csr_matrix(initialization_features)
            if initialization_features.shape[0] != distance_graph.shape[0]:
                raise ValueError(
                    "init_features must have one row per distance_graph node."
                )
        if (self.density_compaction is not None and self.density_compaction_sparse_fraction
                and initialization_features is None):
            raise ValueError("Density compaction for fit_graph() requires init_features.")
        graph_initial_coordinates = (
            self.init_coordinates if init_coordinates is None else init_coordinates
        )
        self._activate_progress_reporting()
        graph_started = time.perf_counter()
        edges, tree_ranks = iterated_graph_edges(
            distance_graph,
            options["n_msts"],
            progress_callback=self._active_mst_progress_callback,
            return_ranks=True,
        )
        self.graph_construction_time_ = time.perf_counter() - graph_started
        if self._progress_reporter is not None:
            self._progress_reporter.phase_finished(
                "MST graph construction", self.graph_construction_time_
            )
        tree_ranks = np.asarray(tree_ranks, dtype=np.int32)
        self._fit_edges(
            n_samples=distance_graph.shape[0],
            n_components=options["n_components"],
            edges=edges,
            tree_ranks=tree_ranks,
            fit_started=fit_started,
            resolved_device=options["resolved_device"],
            schedule_by_rank=True,
            labels=y,
            initialization_features=initialization_features,
            initial_coordinates=graph_initial_coordinates,
            **{
                name: value
                for name, value in options.items()
                if name not in {
                    "n_components", "n_msts", "resolved_device",
                    "mst_neighbor_backend",
                }
            },
        )
        self._apply_density_compaction(initialization_features, edges)
        self.fit_time_ = time.perf_counter() - fit_started
        if self._progress_reporter is not None:
            self._progress_reporter.finish()
        return self

    def fit_graph_transform(
        self,
        distance_graph: sparse.spmatrix,
        *,
        y: object | None = None,
        X: object | None = None,
        init_features: object | None = None,
    ) -> np.ndarray:
        """Fit from a sparse distance graph and return the embedding array.

        If ``X`` is supplied, fit IMSTE to ``X`` first and use that embedding
        to initialize optimization over ``distance_graph``. The graph remains
        the objective for the final fit. ``y`` adjusts attraction weights in
        both fits when categorical or target supervision is enabled.
        ``init_features``
        retains the direct standardized-PCA initialization behavior of
        :meth:`fit_graph` and cannot be combined with ``X``.
        """
        if X is None:
            self.fit_graph(distance_graph, y=y, init_features=init_features)
            return self.embedding_.copy()
        if init_features is not None:
            raise ValueError("Pass either X or init_features, not both.")
        if (
            not sparse.issparse(distance_graph)
            or distance_graph.ndim != 2
            or distance_graph.shape[0] != distance_graph.shape[1]
        ):
            raise ValueError("distance_graph must be a square SciPy sparse matrix.")
        if distance_graph.shape[0] < 2:
            raise ValueError("distance_graph must contain at least two samples.")
        X_checked = check_array(
            X, dtype=np.float64, ensure_2d=True, accept_sparse="csr"
        )
        if X_checked.shape[0] != distance_graph.shape[0]:
            raise ValueError("X must have one row per distance_graph node.")
        feature_estimator = clone(self).set_params(density_compaction=None)
        initialization = feature_estimator.fit_transform(X_checked, y=y)
        self.fit_graph(
            distance_graph, y=y, init_coordinates=initialization, init_features=X_checked
        )
        return self.embedding_.copy()

    def transform(self, X: object) -> np.ndarray:
        """Return fitted coordinates for the exact training rows only."""
        if getattr(self, "graph_input_", False):
            raise ValueError(
                "transform(X) is unavailable after fit_graph(); use embedding_."
            )
        check_is_fitted(self, attributes=["embedding_", "X_fit_"])
        if getattr(self, "input_preprocessor", None) is not None:
            check_is_fitted(self, attributes=["preprocessor_"])
            X = self.preprocessor_.transform(X)
        self._check_feature_names(X)
        X_checked = check_array(
            X, dtype=np.float64, ensure_2d=True, accept_sparse="csr"
        )
        if issparse(X_checked):
            X_checked = csr_matrix(X_checked)
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_checked.shape[1]} features, but this estimator was fitted "
                f"with {self.n_features_in_} features."
            )
        same_input = False
        if X_checked.shape == self.X_fit_.shape:
            if hasattr(X_checked, "tocsr") or hasattr(self.X_fit_, "tocsr"):
                left = csr_matrix(X_checked).copy()
                right = csr_matrix(self.X_fit_).copy()
                left.sum_duplicates()
                right.sum_duplicates()
                left.eliminate_zeros()
                right.eliminate_zeros()
                difference = left - right
                difference.eliminate_zeros()
                if getattr(self, "input_preprocessor", None) is None:
                    same_input = difference.nnz == 0
                else:
                    same_input = not np.any(np.abs(difference.data) > 1e-7)
            else:
                if getattr(self, "input_preprocessor", None) is None:
                    same_input = np.array_equal(X_checked, self.X_fit_)
                else:
                    same_input = np.allclose(
                        X_checked, self.X_fit_, rtol=0.0, atol=1e-7
                    )
        if same_input:
            return self.embedding_.copy()
        raise ValueError(
            "transform is available only for the original training rows in the "
            "same order. Use imste.inductive.InductiveIMSTE to project new rows."
        )

    def _check_feature_names(self, X: object) -> None:
        fitted_names = getattr(self, "feature_names_in_", None)
        if fitted_names is None:
            return
        input_columns = getattr(X, "columns", None)
        if input_columns is None:
            raise ValueError(
                "X must be a DataFrame with the same named columns used during fit."
            )
        input_names = np.asarray(input_columns, dtype=object)
        if not np.array_equal(input_names, fitted_names):
            raise ValueError(
                "X must have the same feature names in the same order as during fit."
            )
