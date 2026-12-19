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

Differentiable losses
---------------------

These helpers operate on PyTorch tensors and require the ``gpu`` extra.

.. autofunction:: imste.losses.log_attraction_loss

.. autofunction:: imste.losses.logistic_repulsion_loss
