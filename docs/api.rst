API reference
=============

Estimators
----------

.. currentmodule:: imste

.. autoclass:: IteratedMinimumSpanningTreeEmbedder
   :members: fit, fit_transform, transform, outliers, fit_graph, fit_graph_transform, preprocessor, tune
   :show-inheritance:

.. py:class:: InductiveIMSTE

   Available from ``imste.inductive`` when PyTorch is installed. Install the
   optional dependency with ``python -m pip install "imste[gpu]"``. This
   estimator fits a transductive IMSTE embedding, then learns an MLP to map
   input feature rows to approximate embedding coordinates. Its
   ``reference_embedding_`` attribute holds the exact IMSTE coordinates;
   ``transform`` always returns MLP predictions, including for training rows.
   See the :doc:`inductive-guide` for a complete example and training details.

   Parameters
   ^^^^^^^^^^

   * ``embedder``: transductive ``IteratedMinimumSpanningTreeEmbedder``
     instance, or ``None`` to use its defaults.
   * ``n_layers=6``, ``layer_size=128``, ``dropout=0.1``: MLP architecture.
   * ``epochs=200``, ``min_epochs=100``, ``patience=20``: early-stopping
     training budget.
   * ``batch_size=256``, ``learning_rate=0.001``: MLP training settings.

Functions
---------

.. autofunction:: fit_graph_transform

.. autofunction:: spatial_coverage_score

.. autofunction:: detect_outliers

.. autoclass:: OutlierDetectionResult
   :members:

Class-rival order
-----------------

Measure whether labelled classes keep the same relative order around each
source class. A perfect order scores 1. This is not a classifier accuracy or
individual-neighbour recall score.

.. code-block:: python

   from imste import class_rival_order

   result = class_rival_order(X, embedding, labels, sample_indices=rows)
   print(f"{result.score:.1%}", result.per_class_score)
   rank_changes = result.rank_shift

The same selected rows define both the query points and the rival reference
pool in both spaces. Changing the sample changes both who votes and which
points can represent each rival class. This function does not sample
implicitly, and labels do not enter the fit.

To compare several maps against one original representation without repeating
its nearest-neighbour search:

.. code-block:: python

   from imste import class_rival_ranks

   reference = class_rival_ranks(X, labels, sample_indices=rows)
   for name, coordinates in embeddings.items():
       profile = class_rival_ranks(coordinates, labels, sample_indices=rows)
       print(name, reference.compare(profile).score)

Mean rank is the default. With ``aggregation="median"``, check
``comparable_pairs`` and ``reference_ties``: more original ties can mean a
different set of pairs contributes to the reported score. Mapped ties score
one-half and are counted separately.

.. autofunction:: class_rival_order

.. autofunction:: class_rival_ranks

.. autoclass:: ClassRivalRanks
   :members: compare

.. autoclass:: ClassRivalOrderResult
   :members: classes, rank_shift, mean_absolute_rank_shift

.. autofunction:: imste.visualization.plot_class_rival_order

Pointwise rival order
---------------------

Use ``class_rival_order_pointwise`` when a class may contain several styles or
blobs. It uses the same neighbour searches as ``class_rival_order``, but
**compares each point first and averages second**. It never needs to find
clusters or assign a single position to a class.

For one handwritten 4, find the five closest 7s and average their distances;
do the same for 9s and every other rival digit. If the average for 9 is smaller,
9 ranks ahead of 7 for this 4. Repeat in the embedding, using the same query
and candidate rows. The five closest members of each rival class may change:
the score only asks whether 9 is still ahead of 7. A different 4 can have the
opposite order and earn full credit for keeping it.

Each point scores the fraction of comparable rival pairs whose order survives.
Reference rank ties are excluded; a tie in the embedding receives half credit.
Points with no comparable pairs are skipped. The resulting point scores are
averaged within their source class, then all defined source classes get equal
weight. An undefined point or class has a NaN score. The result gives the
overall score, the per-class and per-point scores, and the number of comparable
pairs per point. This is not the pooled score above: opposite orders can
cancel when ranks are pooled before comparison.

.. code-block:: python

   from imste import class_rival_order_pointwise

   result = class_rival_order_pointwise(
       X, embedding, labels, sample_indices=rows, n_neighbors=5
   )
   print(f"{result.score:.1%}", result.per_class_score)
   # Map point scores back to their source rows.
   scores_by_row = dict(zip(result.reference.sample_indices, result.per_point_score))

For several embeddings, use ``class_rival_point_ranks`` once on the original
features and once per map. ``reference.compare(mapped)`` returns pointwise
agreement; ``reference.aggregate().compare(mapped.aggregate())`` returns
the existing mean-rank score without another neighbour search.
The fit can use the whole dataset, even when evaluation uses a subset.
A purity-biased sample describes that sample, not necessarily every point
in the full dataset. Use the same sample for every method.

.. autofunction:: class_rival_order_pointwise

To also check whether labels remain distinguishable in 2D, score a k-nearest
neighbour classifier on the same rows. The default is five neighbours, with
five shuffled, stratified train/test folds and the same split seed for every
embedding. Balanced accuracy is the mean recall across classes, averaged
over folds. It measures the separability of a fixed map, not the ability to
embed unseen points. For an unsupervised comparison, fit all maps without
labels. Report the two components separately; their arithmetic mean weights
them equally.

.. code-block:: python

   from imste import embedding_knn_balanced_accuracy

   accuracy = embedding_knn_balanced_accuracy(embedding[rows], labels[rows])
   combined = (result.score + accuracy) / 2

.. autofunction:: embedding_knn_balanced_accuracy

.. autofunction:: class_rival_point_ranks

.. autoclass:: ClassRivalPointRanks
   :members: compare, aggregate

.. autoclass:: ClassRivalPointOrderResult
   :members: classes

Differentiable losses
---------------------

These helpers operate on PyTorch tensors and require the ``gpu`` extra.

.. autofunction:: imste.losses.log_attraction_loss

.. autofunction:: imste.losses.logistic_repulsion_loss


Hierarchy preservation
----------------------

Hierarchy preservation compares nested, label-free groups in the original
features and the embedding. It builds two independent Euclidean
hierarchical clusterings (average linkage by default), cuts them at the
same group counts, and averages the adjusted Rand agreement. One means
exact agreement, zero is chance-level agreement, and negative values
are possible. It does not measure gap sizes or rival class order.

Use a fixed uniform subset on large datasets. Both trees use the same
observations. Cache the reference when comparing several maps:

.. code-block:: python

   import numpy as np
   from imste import hierarchy_preservation, hierarchy_profile

   rows = np.random.default_rng(0).choice(len(X), min(3000, len(X)), replace=False)
   result = hierarchy_preservation(X, embedding, sample_indices=rows)
   print(result.score, result.scores_by_cluster_count)

   reference = hierarchy_profile(X, sample_indices=rows)
   for name, coordinates in embeddings.items():
       print(name, reference.compare(
           hierarchy_profile(coordinates, sample_indices=rows)
       ).score)

.. autofunction:: hierarchy_preservation
.. autofunction:: hierarchy_profile
.. autoclass:: HierarchyPreservationResult
   :members:
.. autoclass:: HierarchyProfile
   :members:

False-neighbour rate
--------------------

Audit a map without labels. For each anchor, count mapped neighbours whose
source distances exceed **both** the absolute distance floor and a multiple
of the anchor's source neighbour radius. Lower is better. This detects added
long links; it does not detect all missing genuine links or measure class
separation.

.. code-block:: python

   from imste import false_neighbor_rate

   report = false_neighbor_rate(X, embedding, n_neighbors=10, radius_multiplier=3)
   print(f"{report.rate:.1%}")
   colour_by = report.per_point_counts

Use the source-space units when setting an absolute floor. For a globe, pass
latitude and longitude in radians and convert kilometres to radians:

.. code-block:: python

   report = false_neighbor_rate(
       lat_lon_radians, embedding, metric="haversine",
       min_source_distance=1000 / 6371.0088,
   )

On large datasets use fixed, representative sample_indices across maps.
Only those anchors vote; the entire dataset remains in each neighbour pool.
Each returned map-neighbour link retains the corresponding original row ID.
This function is an evaluation tool, independent of the coarse training loss.

.. autofunction:: false_neighbor_rate
.. autoclass:: FalseNeighborResult
   :members:

To apply the bounded point-level repair explicitly, including custom source
units such as haversine radians:

.. code-block:: python

   from imste import repair_false_neighbors

   repaired = repair_false_neighbors(
       lat_lon_radians, embedding, metric="haversine",
       min_source_distance=1000 / 6371.0088,
   )
   print(repaired.before, repaired.after)
   Y = repaired.embedding

The default estimator repair operates in its existing Euclidean or cosine
feature metric, without a domain-specific absolute distance floor. It applies
only to eligible 2D landmark fits with at most 10,000 rows. Use
point_false_neighbor_repair=False to disable it. The explicit API returns the
lowest audited false-link count from its bounded passes; neither API guarantees
zero false links or preserves every other score.

.. autofunction:: repair_false_neighbors
.. autoclass:: FalseNeighborRepairResult
   :members:
