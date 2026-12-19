# Visualizing IMSTE embeddings

A two-dimensional embedding is easier to understand when it is viewed in a few different ways. This gallery uses the complete **60,000-image MNIST training set**, fits IMSTE once, then reuses the same coordinates in each visualization. Digit labels are used for coloring and post-fit evaluation; they are not passed to the embedding fit.

The figures below illustrate the visualization API. For a runnable starting point, use the [Digits notebook](../notebooks/01_quickstart_digits.ipynb). Digits is included with scikit-learn and needs no download. Install the plotting dependencies with:

```bash
python -m pip install "imste[notebook]"
```

The full gallery fits one layout on all 60,000 images with 784 features, using
64 MST iterations and 900 optimization epochs. That is a substantial run and
may need significant time and memory, depending on the graph-search backend
and hardware. To try the plotting API first, use the smaller digits example in
[getting started](getting-started.md), or run the notebook on a representative
subset and keep its feature rows, labels, and metadata aligned. The notebook's
static gallery images below were generated from the full dataset.

## At a glance

| Helper | What it shows | Output |
| --- | --- | --- |
| `plot_embedding` | Sample positions colored by labels or metadata | Matplotlib figure and axes |
| `render_datashader_embedding` | Rasterized point density or categorical labels | Datashader image |
| `plot_knn_union` | Cross-validated same-label local neighborhoods | Matplotlib figure and axes |
| `plot_ellipses` | Compact summaries of selected local class regions | Matplotlib figure and axes |
| `plot_density_parent_tree` | Connections from points to nearby denser points | Matplotlib figure and axes |
| `plot_class_rival_order` | Colored rival rank strips for one source class | Matplotlib figure and axes |
| `plot_class_mixture_mst` | A graph between Gaussian mixture components of different classes | Figure, axes, and edge-score table |
| `interactive_force` | Interactive label-guided adjustment of coordinates | Jupyter widget |
| `cross_validate_embedding_knn` | Predictability of labels from the 2D embedding | Metrics, predictions, and confusion matrix |

## The embedding used throughout

The notebook uses all 60,000 MNIST training images, standardizes their 784 pixel features, and fits one 2D IMSTE layout. The labels are used only for coloring and post-fit evaluation. The current layout can be fit as below. Existing illustrations are from the earlier release.

```python
mapper = IteratedMinimumSpanningTreeEmbedder(
    n_msts=5,
    n_epochs=900,
    mst_neighbors=15,
    random_state=42,
    device="auto",
)
Z = mapper.fit_transform(X)
```

![MNIST sample colored by digit in one IMSTE embedding](images/visualization-embedding.png)

## Render the same coordinates in different ways

### `plot_embedding`

Use this as the reference view. It accepts a label vector, Series, or metadata DataFrame and can color by one or more metadata columns.

```python
from imste.visualization import plot_embedding

fig, axes = plot_embedding(
    Z, obs, label_key="digit", point_size=10, point_alpha=0.8
)
```

### `render_datashader_embedding`

Datashader rasterizes point density or categories into an image. It helps when a scatter plot becomes visually crowded, and is useful for larger embeddings.

![Datashader rendering of the MNIST embedding](images/visualization-datashader.png)

```python
from imste.visualization import render_datashader_embedding

image = render_datashader_embedding(
    Z, obs, label_key="digit", width=1000, height=800,
    preserve_aspect=True, how="eq_hist", spread_px=1, min_alpha=60,
)
image.to_pil()  # display or save with Pillow
```

### `plot_knn_union`

This plot outlines cross-validated local neighborhoods whose samples share a label. It highlights locally coherent regions rather than one global boundary per digit.

![Cross-validated same-digit neighborhood regions](images/visualization-knn-union.png)

```python
from imste.visualization import plot_knn_union

fig, ax = plot_knn_union(
    Z, obs, label_key="digit", k=30, cv_neighbors=5, cv_splits=5,
    random_state=42, legend_position="bottom",
)
```

### `plot_ellipses`

Ellipses summarize selected local regions. They provide a compact view of spread and overlap; treat them as descriptive summaries, not as class decision boundaries.

![Local ellipse summaries for MNIST digits](images/visualization-ellipses.png)

```python
from imste.visualization import plot_ellipses

fig, ax = plot_ellipses(
    Z, obs, label_key="digit", k=5, cv_neighbors=5, cv_splits=5,
    random_state=42, point_size=9, point_alpha=0.45,
    min_ellipse_area=0.03,
    legend_position="bottom",
)
```

`min_ellipse_area` filters small fitted ellipses by area in squared embedding units; the notebook uses `0.03`. Its default `0.0` keeps every fitted ellipse.

### `plot_density_parent_tree`

This plot links observations toward nearby points with higher estimated density. Fading cross-label edges helps compare the density structure with known digit labels.

![Density-parent graph over the embedding](images/visualization-density-parent-tree.png)

```python
from imste.visualization import plot_density_parent_tree

tree_rng = np.random.default_rng(42)
tree_indices = np.sort(tree_rng.choice(len(Z), size=5_000, replace=False))
fig, ax = plot_density_parent_tree(
    Z[tree_indices], obs.iloc[tree_indices], label_key="digit", k=30,
    point_size=9, point_alpha=0.05, edge_alpha=0.75,
    cross_label_edge_alpha=0.08, legend_position="bottom",
)
```

### `plot_class_mixture_mst`

This helper fits Gaussian mixture components within each class and connects components from different classes with iterated MST edges. Edge opacity reflects estimated component overlap. It returns the edge scores as a DataFrame for inspection.

![Class-mixture MST over MNIST digit components](images/visualization-class-mixture-mst.png)

```python
from imste.visualization import plot_class_mixture_mst

fig, axes, class_edges = plot_class_mixture_mst(
    X, y, {"IMSTE": Z}, title="Class-mixture graph on MNIST",
    n_msts=5, max_components_per_class=2,
    min_component_size=12, random_state=42,
)
```

### `interactive_force`

In a Jupyter notebook, this widget lets you adjust same-label attraction, different-label repulsion, neighborhood size, and how much of the adjusted layout to show. It starts from the fitted coordinates and does not refit IMSTE.

![Starting layout shown by the interactive force example](images/visualization-interactive-force.png)

The notebook starts with `initial_k=8`, `initial_iterations=30`, and `initial_distance_fraction=0.3`; the controls allow up to `max_k=30` and `max_iterations=120`, with `point_size=9`.

Use the widget example above to try the live controls.

## Evaluate the layout

### `cross_validate_embedding_knn`

This helper is an evaluation function rather than a plot. It runs stratified cross-validation using only the 2D coordinates and returns accuracy, balanced accuracy, predictions, and a confusion matrix. A high score means labels are locally predictable in this embedding; it does not establish that the embedding preserves every meaningful relationship in the original data.

The confusion matrix is row-normalized: each cell is the fraction of examples for that true digit assigned to each predicted digit, so each row sums to 1.

![Five-fold kNN confusion matrix shown as row fractions in the 2D embedding](images/visualization-knn-cross-validation.png)

```python
from imste.visualization import cross_validate_embedding_knn

scores = cross_validate_embedding_knn(
    Z, obs, label_key="digit", n_neighbors=5, n_splits=5, random_state=42
)
print(scores["accuracy"], scores["balanced_accuracy"])
confusion = scores["confusion_matrix"]  # raw counts returned by the helper
row_fractions = confusion / confusion.sum(axis=1, keepdims=True)
```

The notebook uses the same `n_neighbors=5`, `n_splits=5`, and `random_state=42` settings. It displays `row_fractions` with a fixed color scale from 0 to 1 and labels each cell to two decimal places.

## Run the complete example

Use the [Digits notebook](../notebooks/01_quickstart_digits.ipynb) for a basic plot. The snippets on this page demonstrate the advanced plotting helpers.


### Compare rival ranks across embeddings

The first row shows the order in feature space; each subsequent row shows
one map. Colors follow class labels, not rank positions. Equals signs mark
ties instead of implying a strict order.

```python
from imste import class_rival_ranks
from imste.visualization import plot_class_rival_order

reference = class_rival_ranks(X, labels, sample_indices=rows)
results = {
    name: reference.compare(class_rival_ranks(Y, labels, sample_indices=rows))
    for name, Y in embeddings.items()
}
fig, ax = plot_class_rival_order(results, source_class=4, title="MNIST rivals to 4")
```
