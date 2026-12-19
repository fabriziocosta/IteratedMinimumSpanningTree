# Layout controls

A default fit builds five spanning trees and optimizes the layout for 999
epochs with zero label strength. For 2D maps with reference features,
density compaction follows optimization. Existing Explorer maps retain
their coordinates.

## Sampling the later-tree edges

For ranked MST layouts, IMSTE keeps its usual rank schedule at ten trees or
fewer. Above ten, each epoch keeps every rank-one edge and uses a precomputed
batch of later edges with a budget equal to the rank-one edge count. The
batches favor earlier ranks. Sampling reduces coordinate updates and their
associated negative draws, not the cost of building the trees.

- `use_mst_sampling=False` restores the usual rank schedule.
- `mst_sampling_threshold=10` sets the tree count that must be exceeded.
- `mst_later_edge_budget=1.0` is the later budget as a multiple of the first
  tree's size.
- `mst_sampling_mode="trees"` uses whole-tree sampling instead.
  `sampled_msts_per_epoch=5` applies only in that mode.

## Density compaction

Set `density_compaction=False` to skip both compaction and density estimation.

```python
from imste import IteratedMinimumSpanningTreeEmbedder

model = IteratedMinimumSpanningTreeEmbedder(density_compaction_neighbors=3)
xy = model.fit_transform(X)
print(model.density_compaction_candidates_, model.density_compaction_moved_)
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `density_compaction` | `True` | Enable one simultaneous pull in 2D with automatic stopping distance. |
| `density_compaction_neighbors` | `10` | Estimate density from distance to the kth other row in feature space. |

Each point looks at direct links in **all** its spanning trees,
not just edges sampled during fitting. It moves toward the original position of its
densest strictly denser direct neighbor. It stops at the target’s distance to
the nearest distinct position on the original 2D map; exact overlaps are
ignored when measuring that distance. If there is no denser target, no
distinct position, or the point is already within that distance, it stays put.
All distances and targets are computed before any points move.

In Explorer’s **Advanced Parameters**, turn off **Density compaction** to hide
the density-neighbor count. Previously saved maps do not
change; refitting a saved map with compaction enabled uses the automatic stopping distance.

Compaction is skipped for non-2D layouts, when there are fewer than k other
rows, or when no reference features are available. For a sparse distance graph,
supply `fit_graph(graph, init_features=X)` or use
`fit_graph_transform(graph, X=X)` to supply those features.

## Centroid neighbour repair

After a 2D fit and optional density compaction, IMSTE runs one pass to
relocate clear strays. It compares mutual top-k neighbours in the input
feature space with mutual top-k neighbours on the map. A pair is mutual if
both points rank each other in their top k.

| Setting | Default | Meaning |
| --- | --- | --- |
| `neighbor_repair` | `True` | Enable the centroid repair pass. |
| `neighbor_repair_neighbors` | `5` | Number of nearest neighbours in each space. |
| `neighbor_repair_min_mutual` | `2` | Minimum original mutual neighbours, from 2 through k. |

A point moves only if none of its original mutual links survive and its
original mutual neighbours still form one connected group in the map's
mutual-neighbour graph. Its new position is their ordinary 2D centroid.
All moves use the same pre-repair coordinates. There is no second fit or
learned weighting. This rule does not guarantee an improvement for every
point or dataset.

The pass is skipped for non-2D fits and graph-only fits without feature
vectors. Neighbour search is exact in 2D; large dense Euclidean inputs use
approximate candidates in feature space. In Explorer, find these three
controls in **Advanced Parameters**. Existing maps are unchanged.

## Experimental cluster bridges

`use_n_clusters=None` (default) leaves the original graph unchanged. Try
`IteratedMinimumSpanningTreeEmbedder(n_msts=5, use_n_clusters=10)` to find ten
roughly equal groups without class labels. Explorer exposes this as **Cluster
bridges** under **Parameters**; leave it blank to turn it off.

The feature fit estimates local density, links points to earlier (denser) points,
and prefers subtree cuts when those cuts can keep groups near the target size.
When a connected cut cannot meet the size bounds, it splits that part in
depth-first tree order. Consequently, a balanced group need not be connected.
For each point the bridge search finds candidates in other groups rather than
materializing a full distance matrix. The original MSTs remain in place. The
extra trees skip already-used edges, connect different groups only, and start
at the next rank after the last ordinary one. With five ordinary trees this
usually gives ranks 6–10 for the five extra trees.

This option currently requires dense Euclidean features (`fit(X)`, not
`fit_graph()`). If the sparse candidate graph cannot support the requested
number of distinct spanning trees, the fit reports that rather than adding
same-group edges. Try fewer MSTs or a different cluster count. Inspect
`bridge_clusters_` and `bridge_edge_count_` after fitting.
