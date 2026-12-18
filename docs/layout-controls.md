# Layout controls

A new fit builds the spanning trees, initializes the layout, optimizes the
coordinates, and returns them. There is no automatic gravity, mean shift,
or top-ten recall post-pass. Existing Explorer maps retain their coordinates.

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

## Optional density compaction

Compaction is an optional final step for 2D maps. The default
`density_compaction=None` skips it entirely, including density estimation.
To try it:

```python
from imste import IteratedMinimumSpanningTreeEmbedder

model = IteratedMinimumSpanningTreeEmbedder(
    n_msts=15,
    density_compaction=0.90,
    density_compaction_sparse_fraction=0.25,
    random_state=42,
)
xy = model.fit_transform(X)
print(model.density_compaction_candidates_, model.density_compaction_moved_)
```

The two settings play different roles:

| Setting | Default | Meaning |
| --- | --- | --- |
| `density_compaction` | `None` | A strength in `(0, 1]`. At 0.90, a point moves 90% of the way toward its target in 2D. |
| `density_compaction_sparse_fraction` | `0.25` | The fraction of fitted rows to consider, starting with the least dense in the input feature space. Zero skips all moves. |

Input density is ranked by the distance to the tenth feature-space neighbour;
a larger radius means a lower density. Each selected row considers the direct
links in **all** its spanning trees, not just the edges sampled for an epoch.
A row moves toward the densest directly linked row if that row is strictly
denser. There is no additional distance threshold. Moves are simultaneous, so
a row uses its target's pre-compaction coordinates. Compaction is skipped on
datasets too small for a ten-neighbour radius.

In **Explorer → IMSTE parameters**, leave **Compaction strength** blank to
disable it. Set a strength to reveal **Sparse fraction for compaction**.
Previously saved maps do not change. If you refit them, old gravity, mean-shift, and
recall-refinement options are ignored rather than applied.

For a sparse distance graph, enable compaction only when supplying
`fit_graph(graph, init_features=X)` or the reference-feature equivalent through
`fit_graph_transform`. The graph supplies the spanning-tree links; the
features supply density. The usual graph fit works without features when
compaction is off.

A tighter map is not automatically a more faithful one. Large pulls can reduce
nearest-neighbour recall and change visible transitions. Leave it off for a
plain layout, and compare before turning it on in an analysis.
