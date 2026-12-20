# Layout controls

A default fit builds five spanning trees and optimizes the layout for 999
epochs with zero label strength. Coarse ordering runs during multilevel initialization. Existing Explorer maps retain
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

## Coarse ordering

When the default multilevel initializer builds a hierarchy, IMSTE now
refines each coarsened graph before expanding it. The groups come from
the existing ranked MST graph, not a second clustering pass. Group means
shortlist candidate rivals; distances between a small set of actual
members determine which rival is closer in feature space. The loss acts
on the coordinates of the supernodes only. It penalizes reversed
distance orders and leaves already-correct comparisons unpenalized.
A second, label-free term builds an average-linkage reference tree on the
supernode features. Across several cuts, it encourages a node to stay
closer to a member of its own group than to a node in a different group.
It uses a differentiable relative-distance margin as a proxy for the hard
hierarchy preservation score. Clustering is not repeated in the optimizer.
Large coarse graphs use at most 2,048 sampled supernodes for this term.

At full resolution the usual IMSTE optimizer takes over, without the
coarse losses. There is no new setting. Explicit initial
coordinates, a disabled or absent hierarchy, and graph fits without
reference features do not use the coarse loss. It runs for Euclidean and
cosine feature geometry; other metrics retain their previous initializer.

``hierarchy_ordinal_levels_`` records the comparison count and loss before
and after refinement for each level where comparisons are available.
The grouping term additionally logs hierarchy_comparisons, hierarchy_before,
and hierarchy_after in each record.
The old density compaction pass and its settings are retired.
Saved Explorer maps are not re-embedded when opened.

## Centroid neighbour repair

After a 2D fit, IMSTE runs one pass to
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
roughly equal groups without class labels. This is a Python experiment, not an
Explorer fit option. Saved Explorer maps keep their existing cluster colours.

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
