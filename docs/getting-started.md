# Getting started

IMSTE is a scikit-learn transformer for learning a low-dimensional layout of a
fixed dataset. It builds a graph from ranked minimum spanning tree iterations
and optimizes one coordinate vector per input row. The default graph builder
uses a sparse approximate neighbor graph; exact Prim construction is also
available.

## Install

Install the CPU-capable core package from PyPI:

```bash
python -m pip install imste
```

Install optional features only when you need them:

```bash
python -m pip install "imste[gpu]"           # PyTorch optimizer and InductiveIMSTE
python -m pip install "imste[notebook]"       # plotting, widgets, and notebook tools
python -m pip install "imste[preprocessing]"  # text and image vectorization
python -m pip install "imste[tuning]"         # Bayesian parameter search
```

The graph preprocessing preset also requires `NSPPK`, which is installed from
its source repository; see the [preprocessing guide](preprocessing-guide.md).
From a source checkout, append the desired extra to `.` (for example,
`python -m pip install ".[gpu]"`).

## Embed a dataset

This example uses scikit-learn's built-in digits dataset and needs no download:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

from imste import IteratedMinimumSpanningTreeEmbedder

digits = load_digits()
X = StandardScaler().fit_transform(digits.data)

mapper = IteratedMinimumSpanningTreeEmbedder(random_state=42)
embedding = mapper.fit_transform(X)

plt.scatter(embedding[:, 0], embedding[:, 1], c=digits.target, s=10, cmap="tab10")
plt.show()
```

`fit_transform` returns an array with shape `(n_samples, n_components)`. The
result here has shape `(1797, 2)`. In the plot, nearby points form the learned
layout and color indicates the known digit class. With the default
`label_strength=0`, IMSTE did not use those labels to construct the coordinates.
The plot is an exploratory view rather than a guarantee that every class forms
a separate cluster. Scale features when they use substantially different
units or ranges.

To let known classes guide the MST edge attraction, pass labels as `y` and set
`label_strength` above zero:

```python
supervised_mapper = IteratedMinimumSpanningTreeEmbedder(
    label_strength=0.6, random_state=42
)
supervised_embedding = supervised_mapper.fit_transform(X, y=digits.target)
```

Same-class edges receive a factor of `exp(label_strength / 2)` and
different-class edges a factor of `exp(-label_strength / 2)`, before
normalization. Edges touching `None` or NaN labels keep their ordinary
inverse-rank weight. This changes edge attraction only; it does not add edges
or directly repel different classes.
See the dedicated [supervised embeddings guide](supervised-guide.md) for label
requirements, unknown labels, and graph-based fits.

## Choose the graph builder

The default `mst_method="famst"` uses approximate nearest neighbors and is
designed for sparse graph construction. Choose `mst_method="prim"` for exact
trees. Exact Prim can take quadratic time. It computes distance rows on
demand for CSR inputs and for dense inputs whose full float64 distance
matrix would exceed 256 MiB. This saves memory at the cost of recomputing
distances for each tree. The threshold applies to the retained matrix only.

The CPU optimizer uses a packed neighbor lookup when it fits within both
64 MiB and 64 bytes per attraction edge. Larger lookups use sorted sparse
neighbors. Repeated edges retain their separate attraction ranks and count
once toward the number of distinct neighbors. This correction can change
seeded embeddings when repeated edges previously excluded a node from
negative sampling.

```python
mapper = IteratedMinimumSpanningTreeEmbedder(
    n_msts=5,
    mst_method="famst",
    mst_neighbors=15,
    random_state=42,
)
embedding = mapper.fit_transform(X)
```

For an existing sparse distance graph, use `fit_graph()` or
`fit_graph_transform()`. The matrix must be square and contain finite,
non-negative stored distances. Implicit zeros mean absent edges; explicitly
stored zero-distance edges are retained. See the [estimator API](api) for
details.

## Layout settings

The default fit uses five trees, 3,000 epochs, five negatives per positive, and
zero label strength. It coarsens the graph once, then places the expanded groups
at aligned PCA centres before the unconstrained final optimizer starts.
Set `neighbor_repair=True` to opt into a separate centroid repair pass.
See [Layout controls](layout-controls.md) for details and tree sampling options.

### Use the same defaults in Explorer

Open **Advanced Parameters** and select **Reset defaults** to restore the
current settings after loading an older run. Check that **One-time PCA group
placement** is enabled and **Hierarchy levels** is set to 1. Explorer uses the CPU
and leaves centroid neighbour repair off by default.

To compare layouts with and without the initial placement, keep the same
input and random seed, then turn off **One-time PCA group placement** for
the second fit. This corresponds to `group_pca_init=False` in Python.
It keeps the coarse graph and skips only the placement step. Setting
`n_levels=0` skips coarsening as well.

## Training rows and new rows

`IteratedMinimumSpanningTreeEmbedder` is transductive: its `transform` method
returns fitted coordinates for the original rows in their original order. It
does not project new observations. Install the `gpu` extra to use
`InductiveIMSTE`, which fits an MLP to approximate a mapping from feature rows
to embedding coordinates. The [inductive guide](inductive-guide.md) explains
how to train that mapping and check its predictions.

## Next steps

* [Preprocess raw text, images, and graph inputs](preprocessing-guide.md)
* [Understand multilevel initialization](multilevel-initialization.md)
* [Tune layouts for class separation and coverage](tuning-guide.md)
* [Use labels to guide edge attraction](supervised-guide.md)
* [Rank and inspect local outliers](outlier-detection.md)
* [Explore visualization helpers](visualization-guide.md)
* [Read the method overview](whitepaper.md)
