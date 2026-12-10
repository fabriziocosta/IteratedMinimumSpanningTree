# IMSTE vs. AnchorMap: benchmark notebooks

Open from this folder or the repository root. The notebooks all default to
small runs; full experiments must be selected explicitly. There are no changes
to how IMSTE fits or how Explorer runs.

| Notebook | Question |
| --- | --- |
| [01 Local fidelity](01_local_fidelity.ipynb) | Which true neighbors stay nearby? LCMC, 10-NN recall, trustworthiness, continuity, and a sensitivity sweep over k. |
| [02 Global geometry](02_global_geometry.ipynb) | Are distant relationships preserved? Euclidean distance Spearman, DEMaP, and reachable-pair coverage. |
| [03 Class structure](03_class_structure.ipynb) | Can k-means recover known groups, and are their relative distances preserved? ARI and centroid Spearman. |
| [04 IMSTE ablations](04_imste_ablations.ipynb) | What changes when we remove multiple MSTs, gravity, mean shift, or multilevel initialization? Matched deltas versus full IMSTE. |
| [05 Speed and memory](05_speed_memory.ipynb) | How long do fits take and what is their peak memory? Includes isolated RSS and IMSTE's stage timings. |
| [06 ZADU robustness](06_zadu_robustness.ipynb) | Do conclusions survive measures of group distortion, density, rank error, and label distortion? |
| [07 Visual diagnostics](07_visual_diagnostics.ipynb) | Where do the maps disagree? Matched scatterplots and ambient/geodesic distance rank plots. |
| [08 Landmark distance ablation](08_landmark_distance_ablation.ipynb) | Does a landmark loss improve IMSTE's global fidelity without sacrificing neighbor recall? Standalone experimental notebook; set `IMSTE_LANDMARK_MODE=compare` for the matched four-dataset run. |

## Run on the Mac

From the repository root, run the setup script once. On Apple Silicon,
install Homebrew's OpenMP first if needed (`brew install libomp`).

```sh
bash notebooks/anchormap_benchmark/setup_kernel.sh
```

In Jupyter or VS Code, choose the registered **Python 3.12 (IMSTE Benchmark)**
kernel, then restart the kernel and use **Run All**. In VS Code, choose
**Select Another Kernel → Jupyter Kernel** if the current interpreter is
still selected. Installing packages on the terminal's Python does not make
them available in a different notebook kernel. The registered kernel also
sets the macOS OpenMP path without changing system settings.

To start a new JupyterLab instance from the repository root:

```sh
~/.venvs/imste-benchmark/bin/python -m jupyter lab notebooks/anchormap_benchmark
```

If you want to verify the
notebook without optional baselines, set `IMSTE_BENCH_METHODS=pca,imste`;
the ZADU notebook additionally needs ZADU and the timing notebook uses its own
method list.

For the main comparison, set `IMSTE_BENCH_MODE=full` before launching Jupyter
(or edit the setup cell). Full uses the complete inputs and seeds 0–4 unless a
notebook explicitly defines a different run profile. The timing notebook has
separate `compare` and `stress` modes. Start with one dataset before running the
whole suite; dense rank evaluations at 10,000 points and long scaling runs
are not lightweight. Leave the machine idle for timing runs.

## The published 71-input suite

[The pinned catalog](anchormap_catalog.json) follows AnchorMap’s
[published split definitions](https://github.com/jacobgil/anchormap/blob/4725aecff17bbcf840d619be8c2b2646c9a4ffe8/bench/landing_tables.py):
32 development, 32 validation, and seven test inputs. The eight notebooks share
this selector. Leave it unset to keep the original smoke/four-dataset defaults.

Edit **Notebook settings** near the top of any notebook, then choose **Run All**:

```python
RUN_MODE = "full"  # notebook 05 uses RUN_PROFILE instead
DATASETS_TO_RUN = ["local:pbmc3k", "local:swissroll"]  # local pilot inputs
MAX_ROWS = None
```

Use `"ready"` for all currently prepared published inputs, `"all"` for
the complete catalog, a published split name, or a list of published IDs
such as `["digits", "dilbert"]`. The background runner can still set the
same options through environment variables. The visual notebook displays and
writes both plots for **every** selected dataset, not just the first one.

Remove the cap for full input sizes where the notebook’s own profile allows it.
`all` and named splits require every selected dataset; `ready` uses only
what exists locally and is not a complete benchmark. In notebook 05 an explicit
selection replaces the timing profile’s built-in workloads; choose `compare`
for all six methods and leave the machine idle. Notebook 07 writes one figure
pair per selected dataset. Notebook 08 keeps its own landmark/seed settings.

The default store is `data/anchormap_71/prepared/<upstream-id>.npz`, with numeric
`X` and optional integer `y`; set `IMSTE_ANCHORMAP_DATA` to use another store.
To recover downloadable inputs and create their provenance manifest:

```sh
git clone https://github.com/jacobgil/anchormap /path/to/anchormap
git -C /path/to/anchormap checkout 4725aecff17bbcf840d619be8c2b2646c9a4ffe8
~/.venvs/imste-benchmark/bin/python notebooks/anchormap_benchmark/prepare_anchor_datasets.py \
  --upstream /path/to/anchormap
```

The preparer resumes from numeric files and records failures or inputs that
require regeneration in `data/anchormap_71/status.json`. Exact precomputed
features not publicly distributed are not silently replaced. To deliberately
include documented regenerated representations from `regenerated/`, set
`IMSTE_ANCHORMAP_ALLOW_REBUILT=1`; those rows carry `anchor_rebuilt__`, not
`anchor__`. Report their results separately when making an exact replication claim.

The optional rebuild command uses pinned public model and dataset revisions.
It retains download caches and writes output checksums and provenance to
`data/anchormap_71/regeneration_status.json`. The historic ResNet-50 encoding
pipeline was not published; its new recreation is not equivalent to the old
matrix. Keep this work away from timed benchmarks.

```sh
~/.venvs/imste-benchmark/bin/python -m pip install -r notebooks/anchormap_benchmark/requirements-embeddings.txt
~/.venvs/imste-benchmark/bin/python notebooks/anchormap_benchmark/rebuild_anchor_features.py
```

To resume the same rebuild after an interruption, repeat the command. Append
`--prefetch-only` to download without encoding.

For the full campaign, run each notebook on each available input and checkpoint
the output and coverage, then rerun the same command to pick up newly prepared
inputs. This explicitly uses full dataset sizes and collects duration and peak
RSS, so use an idle machine and expect the full campaign to take substantially
longer than the four-dataset pilot.

```sh
~/.venvs/imste-benchmark/bin/python notebooks/anchormap_benchmark/run_published.py \
  --run-dir notebooks/anchormap_benchmark/results/published-71
```

Only prepared, non-pickle files are read. Published inputs are prefixed
`anchor__` in outputs so they cannot be confused with the older IMSTE pilot
representations of similarly named datasets. Some upstream labels are spatial
colour bins rather than class ground truth; those are not scored as classes.
Even with all 71 inputs, the notebooks use our scoring and CPU protocol, not
a bit-for-bit reproduction of AnchorMap’s GPU benchmark.

## Inputs and interpretation

- **MNIST:** repository cache `data/mnist/cache/mnist_784_v1.npz`, 70k raw-pixel rows scaled to [0,1].
- **20 Newsgroups:** local sklearn archive in `data/20newsgroups/raw/`, stripped headers/footers/quotes; English-stopword TF-IDF, drop empty documents, 100-component SVD, row L2 normalization. The loader does not fetch missing data.
- **PBMC3k:** `data/pbmc3k_processed.h5ad`, original 50 PCA features and Louvain cell annotations. Do not treat those annotations as independent biological truth.
- **Swiss roll:** fixed 20k-point synthetic manifold. No class scores.
- **Digits:** bundled with sklearn and used for quick checks. Use the four
  larger datasets for the first substantial comparison.

Every method gets the same rows; labels never enter the fit. These notebooks
follow the [published AnchorMap protocol](https://github.com/jacobgil/anchormap/blob/main/bench/score_final.py)
where practical, but are **not** a recreation of all 71 datasets, the original
GPU hardware, or bit-identical scoring. We use tie-aware Spearman, explicit
fixed samples, and symmetric shortest paths. Seed-to-seed spread and per-dataset
results matter more than one aggregate rank. If tuning on these four datasets,
freeze the settings before evaluating a separate held-out suite. For speed and
memory, compare like hardware and thread budgets, and keep timeouts in the report.

Tables, figures and hashed embedding caches are created in the ignored
`results/` directory. Each cache key includes the actual input hash, method,
settings, seed, requested CPU threads, code revision, and dependency versions.
The memory notebook uses fresh processes and deliberately bypasses the cache.
