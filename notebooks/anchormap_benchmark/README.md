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
