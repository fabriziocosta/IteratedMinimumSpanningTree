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
| `density_compaction` | `True` | Enable one full, simultaneous jump in 2D. |
| `density_compaction_neighbors` | `10` | Estimate density from distance to the kth other row in feature space. |
| `density_compaction_sparse_fraction` | `0.99` | Consider the least dense 99% of rows. Zero skips the pass. |

Each selected point looks at direct links in **all** its spanning trees,
not just edges sampled during fitting. It jumps to the original position of its
densest strictly denser direct neighbor. If none is denser, it stays put.
The jump runs once; points can land on the same coordinates.

In Explorer’s **Advanced Parameters**, turn off **Density compaction** to hide
the sparse fraction and density-neighbor count. Previously saved maps do not
change; refitting a saved map with compaction enabled uses the new full jump.

Compaction is skipped for non-2D layouts, when there are fewer than k other
rows, or when no reference features are available. For a sparse distance graph,
supply `fit_graph(graph, init_features=X)` or use
`fit_graph_transform(graph, X=X)` to supply those features.
