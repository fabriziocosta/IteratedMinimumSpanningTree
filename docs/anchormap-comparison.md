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

## Add inverse-rank neighbor edges

The optional feature-space experiment keeps the MST edges and adds missing
neighbor edges with strength proportional to `1 / rank`. Two directed
neighbor entries collapse to the better rank. If the pair already has an
MST edge, the default adds the two attractions without duplicating the
edge. Use `--ranked-neighbor-merge max` to keep only the stronger attraction. FAMST's existing sorted lists are reused where
available, so there is normally no second nearest-neighbor search. The
estimator default stays `ranked_neighbors=0`.

```sh
python -m benchmarks.anchormap_compare /path/to/prepared-store \
  --imste-epochs 2000 --ranked-neighbors 10 --output /tmp/imste-ranked10.json
```

Use `--ranked-neighbor-search exact` for a separate exact-neighbor comparison.
