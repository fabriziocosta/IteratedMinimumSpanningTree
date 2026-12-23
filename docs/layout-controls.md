# Layout controls

The default layout fits five MSTs and coarsens once. It places the MST groups
with landmark distances, opens a local 2D chart inside each eligible group,
and optimizes for 2,000 epochs with two negatives per positive, learning rate
0.005 and repulsion weight 0.15. Fading is off. A bounded final pass repairs
false neighbours on eligible 2D landmark feature fits. Saved maps retain their
coordinates and settings.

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

## Coarse grouping

When multilevel initialization builds a hierarchy, the existing MST graph
determines the supernodes. At every coarse level, a label-free
average-linkage reference tree on their pooled features provides groups
at several scales. The loss encourages a supernode to be closer to its
own group than to another group, with a small relative margin. It runs
after the edge-based layout and before expansion, not on the original
points. The reference tree is built once per level on at most 2,048
supernodes, and it does not replace the MST hierarchy.

This has no additional settings. Explicit initial coordinates, a disabled
or absent hierarchy, and graph fits without reference features skip the
coarse loss. It runs with Euclidean and cosine feature geometry.
`hierarchy_grouping_levels_` logs `hierarchy_comparisons`,
`hierarchy_before`, and `hierarchy_after` for each eligible level.
Saved Explorer maps are not re-embedded when opened.

## Centroid neighbour repair

When enabled, IMSTE runs one pass after a 2D fit to
relocate clear strays. It compares mutual top-k neighbours in the input
feature space with mutual top-k neighbours on the map. A pair is mutual if
both points rank each other in their top k.

| Setting | Default | Meaning |
| --- | --- | --- |
| `neighbor_repair` | `False` | Enable the centroid repair pass. |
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
