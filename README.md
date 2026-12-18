# IMSTE

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24307529.svg)](https://doi.org/10.5281/zenodo.24307529)

Iterated Minimum Spanning Tree Embedding (IMSTE) is a scikit-learn compatible
dimensionality-reduction library. It builds a weighted graph from ranked
spanning trees and learns low-dimensional coordinates. The default CPU
workflow does not require PyTorch. Gravity and mean shift are off by default;
set `gravity_strength` or `mean_shift_iterations` to opt in.

## Install

```sh
python -m pip install imste
```

From a source checkout, use `python -m pip install .`. Install optional
extras only when required:

| Extra | What it adds |
| --- | --- |
| `imste[notebook]` | Plotting and notebook dependencies |
| `imste[gpu]` | PyTorch optimization and the inductive estimator |
| `imste[tuning]` | Bayesian parameter search |
| `imste[preprocessing]` | Optional pretrained text and image encoders |

## Quick start

```python
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from imste import IteratedMinimumSpanningTreeEmbedder

digits = load_digits()
X = StandardScaler().fit_transform(digits.data)
model = IteratedMinimumSpanningTreeEmbedder(device="cpu", random_state=42)
Y = model.fit_transform(X)
```

For an optional two-pass embedding, use
`IteratedMinimumSpanningTreeEmbedder(stepwise_refinement=True, intermediate_dimensions=4)`.
IMSTE fits the original features in 4D, then fits a fresh 2D graph using
the 4D coordinates as features. The first pass is available as
`model.stepwise_embedding_`; gravity and mean shift run only after the
final fit. This option is off by default.


The core embedder learns coordinates for the fitted rows. Use
`InductiveIMSTE` when you also need an approximate mapping for new rows.
For precomputed sparse distance graphs, use `fit_graph_transform`.

## Example notebooks

From a checkout, install plotting and JupyterLab with
`python -m pip install ".[notebook]" jupyterlab`, then open `notebooks/`.
These examples use generated data or scikit-learn's bundled Digits dataset.
They do not download data or need a private workspace.

All three examples set `recall_refinement=True`, matching Explorer. After
fitting a 2D map, IMSTE checks how many of each row’s ten nearest feature
neighbors remain neighbors in 2D. It keeps the best checkpoint, including
the original map, and reports both scores in `model.recall_refinement_result_`.
Use `recall_k=10` to set the neighbor count and `recall_steps=600` to set the
number of refinement iterations. For graph input, supply the reference
features with `init_features=X`.
The estimator defaults to `False` outside these examples. Set it to `False`
to skip the extra search on large datasets.

1. [Embed and plot Digits](notebooks/01_quickstart_digits.ipynb)
2. [Embed a supplied sparse distance graph](notebooks/02_sparse_distance_graph.ipynb)
3. [Rank outliers on a small synthetic example](notebooks/03_outlier_detection.ipynb)
4. [Compare MST sampling schedules on MNIST](notebooks/04_mnist_mst_sampling.ipynb)

On ranked MST fits with more than ten trees, IMSTE keeps every first-tree
edge and budgets one first-tree equivalent of later edges per epoch by
default. The later batches favour early ranks. Use `mst_later_edge_budget`
to change the budget, `mst_sampling_mode="trees"` for whole-tree sampling,
or `use_mst_sampling=False` for the original non-budgeted schedule.
Gravity and mean shift default to zero.

## Documentation and Explorer

- [Getting started](docs/getting-started.md) and [documentation](https://imste.readthedocs.io/en/latest/)
- [New rows with InductiveIMSTE](docs/inductive-guide.md)
- [Preprocessing](docs/preprocessing-guide.md), [tuning](docs/tuning-guide.md), and [visualization](docs/visualization-guide.md)
- [IMSTE Explorer](webapp/README.md): the standalone local browser app

The public repository contains the installable library, documentation,
Explorer, tests and the examples above. Paper experiments, their full benchmark
notebooks and results, and datasets are kept separately and are not part of
the public checkout.

## AnchorMap comparison

See [the paired comparison protocol](docs/anchormap-comparison.md) for a small,
checksum-verified subset of the [published AnchorMap suite](https://jacobgil.github.io/anchormap/).
The runner compares IMSTE, AnchorMap, and PCA on identical inputs. It reports
local and global scores separately rather than claiming a rank on the full suite.

## CPU performance checks

From the checkout on Linux or macOS, run the benchmark before and after a
change on the same machine with the same dependencies and thread settings.

```sh
python -m benchmarks.cpu --output /tmp/imste-baseline.json
python -m benchmarks.cpu --baseline /tmp/imste-baseline.json
```

The default checks 1,000 samples. Add `--sizes 1000 10000 100000` to both
commands for a scaling run. Each size runs dense features, CSR features and
a supplied 40-neighbor distance graph in separate processes. Input generation
is excluded from fit time. Peak RSS includes imports, inputs and first-fit
overhead. First-fit time includes any Numba compilation or cache loading.
Use a fresh `NUMBA_CACHE_DIR` for each run to measure cold startup.

The comparison flags increases above 20% in median warm fit time or peak RSS,
and drops above 0.02 in trustworthiness on a fixed sample of up to 1,000 rows.
Repeat noisy measurements before drawing conclusions.
