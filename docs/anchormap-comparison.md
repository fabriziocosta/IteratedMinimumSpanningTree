# Paired AnchorMap comparison

[AnchorMap's published benchmark](https://jacobgil.github.io/anchormap/#benchmark)
compares 15 methods over 71 datasets at seed 0, then aggregates per-dataset
ranks. IMSTE was not evaluated in that table. The runner here is an independent
CPU pilot, not an addition to the published leaderboard.

It uses the five smallest test-split datasets at the
[pinned AnchorMap input revision](https://github.com/jacobgil/anchormap/blob/4725aecff17bbcf840d619be8c2b2646c9a4ffe8/bench/landing_tables.py):
Cardio, Christine, Ionosphere, QSAR and WDBC. The two larger test datasets
(Devanagari30k and Dilbert) are not included in this lightweight pilot.
The input choice is based on row count, not scores.

Prepare the original inputs with the pinned upstream loaders. The runner reads
numeric `X` and optional `y` arrays from `prepared/<id>.npz` and checks each against
the SHA-256, shape, split and ready status in the supplied `status.json`.
Rebuilt feature representations are not substituted. From the IMSTE checkout,
with AnchorMap installed in the benchmark environment:

```sh
python -m benchmarks.anchormap_compare /path/to/prepared-store --output /tmp/imste-anchormap.json
```

Both mappers and a PCA reference fit the same full input, on CPU, in two
dimensions, at seed 0. Labels are not used for fitting. The runner requests
one thread from AnchorMap, Numba and the detected numerical libraries. Fit
times are diagnostic, not the published warm-run speed protocol.

Reported measures are 10-neighbor recall, LCMC, trustworthiness, continuity,
ambient distance Spearman correlation, DEMaP, and class-centroid order where
at least three classes exist. We share the random pair sample and the same
10-neighbor geodesic reference across methods. Trustworthiness and continuity
use a fixed sample of up to 2,500 rows; DEMaP uses up to 256 source vertices
and reports reachable-pair coverage. These are paired local estimates, not
bit-identical upstream scores. Keep the per-dataset rows and don't aggregate
undefined class scores as zeros.

## IMSTE epoch sensitivity

The paired default comparison uses 200 IMSTE epochs. Keep that output and
run the same seed, scoring and baseline defaults at another budget:

```sh
python -m benchmarks.anchormap_compare /path/to/prepared-store \
  --imste-epochs 2000 --output /tmp/imste-anchormap-2000.json
```

The output records the epoch count. This is an IMSTE sensitivity check,
not a new default-settings leaderboard or a matched compute-budget test.
IMSTE 0.9.17 disables gravity and mean shift by default. The December 17
benchmark snapshot predates that change and used gravity 0.2 and one
mean-shift iteration unless a run explicitly says otherwise.

To compare 30 trees against the 15-tree baseline, keep epochs and inputs fixed:

```sh
python -m benchmarks.anchormap_compare /path/to/prepared-store \
  --imste-epochs 2000 --imste-msts 30 --output /tmp/imste-anchormap-30-msts.json
```

The report records the tree count. This option changes only the benchmark
fit, not the library or Explorer defaults.


## Interpreting older results on the current version

Older post-fit recall numbers reflect historical settings, not the current
default. On the archived 4,096-point MNIST test, at 100 trees and 2,000
epochs, edge sampling versus five whole trees lowered layout time from
10.67 to 5.12 seconds, and **before any post-fit pass**, recall at ten rose
from 19.0% to 22.6%. This was one paired run on the same graph, not evidence
that building 100 trees is faster or generally preferable. The current
[layout controls](layout-controls.md) document what runs in a new fit.
