# What IMSTE optimizes

IMSTE builds and lays out a ranked MST graph. The losses depend on the stage:

| Stage | What moves | What is optimized |
| --- | --- | --- |
| Coarse graph layout | Supernodes | Weighted edge attraction and sampled non-edge repulsion |
| Coarse refinement, before each expansion | Supernodes | Multiscale grouping and a tether to the current layout |
| Full-resolution layout | Original points | Ranked edge attraction and sampled non-edge repulsion |
| Post-fit evaluation | No points move | Evaluation scores do not enter any loss |

## Edge attraction and non-edge repulsion

In the formulas below, `s` is the **squared Euclidean distance in the layout**,
not a distance in the original features.

- **Attraction** charges `log(1 + s + epsilon)` on a graph edge. Its
  weight comes from the tree rank or the total edge weight of a coarse
  connection. Rank scheduling or sampling can approximate the weighting
  by choosing which edges are active. If label or target guidance is on,
  it changes attraction weights, not the repulsion formula.
- **Repulsion** charges `softplus((margin - s) / temperature)` for sampled
  non-neighbours. It pushes very close non-neighbours apart and weakens
  smoothly with distance. No penalty is added when no negatives are
  sampled or eligible.

`lambda_rep` mixes the two normalized terms: attraction gets weight
`1 - lambda_rep`, repulsion gets weight `lambda_rep`. A value of 0.5 is an
equal weight on the *loss terms*, not a promise that their per-point forces
are equal. The optimizer decays its learning rate over the requested epoch
budget, so changing the number of epochs changes the schedule from the start.

## Coarse refinement: multiscale grouping

After the weighted graph layout at each coarse level, IMSTE builds an
average-linkage reference hierarchy on the pooled features of the existing
MST supernodes. At several cuts, it samples an anchor A, a same-group
partner B, and a different-group partner C. It penalizes the map unless B
is closer to A than C by a small relative margin. The reference tree
supplies comparisons; it does not regroup the MST supernodes. Large levels
use at most 2,048 sampled supernodes.

The penalty is a squared hinge on `log(d(A,B) / d(A,C)) + 0.10`,
with a small floor on squared distances. The optimizer minimizes
`0.25 * grouping_loss + 0.35 * mean_squared_displacement` in normalized
layout coordinates. This tether keeps the grouping comparisons from
overwhelming the edge-based layout. The children inherit the resulting
coordinates as an initialization, not as fixed positions.

There is no separate distance-order loss. The grouping loss never runs
on the full-resolution graph, with explicit initial coordinates, without
coarsening, or when reference features are unavailable. Inspect
`hierarchy_grouping_levels_` for per-level counts and before/after losses.

## Scores are not losses

- **Rival-class order** checks which rival class is nearer in 2D. It uses
  labels for evaluation, unlike the label-free coarse grouping loss.
- **Hierarchy preservation** compares hard tree cuts with adjusted Rand
  agreement. Hard membership is not a useful gradient; the coarse
  grouping comparisons above are a differentiable proxy, not direct
  optimization of the reported score.
- **Balanced accuracy** measures separability under a cross-validated
  nearest-neighbour classifier on the fixed map. It is not the layout
  objective.
- **Subgroup readability**, where reported in the gallery, measures display
  separation, footprint and continuity at a fixed canvas size. It is
  exploratory, and neither it nor the gallery’s score sum is optimized.

See [Multilevel initialization](multilevel-initialization.md), [Layout
controls](layout-controls.md), and the [API reference](api.rst).

## Coarse false neighbours

New fits use a small false-neighbour loss on the graph quotients. It mines
nearby mapped supernodes that are farther than three local neighbour radii
in the source space. Unlike the older experimental anti-fold triplets, this
loss only pushes the mined pair apart; it does not pull a third point inward.
During each coarse refinement it freezes the candidate pairs and their local
clearance distances, then minimizes a squared hinge on shortfalls in mapped
distance, with a tether to avoid unnecessary motion. For the one-pass
layout, the penalty runs on the aligned PCA group centres so its shifts are
not overwritten by PCA placement. It does not act in the final pointwise
fit. This is a heuristic and does not guarantee a better final map score.

Set coarse_false_neighbor_weight to 0 to disable it. The default is 0.10.
The source radius multiplier defaults to 3 and is configurable via
coarse_false_neighbor_radius_multiplier. Both are under Advanced Parameters
in Explorer. The penalty is skipped when coarsening is disabled, explicit
starting coordinates are supplied, or source features for Euclidean/cosine
coarse geometry are unavailable.

## Final point repair

The default landmark recipe adds a separate point-level repair after the
normal edge optimizer on eligible 2D Euclidean and cosine fits. At most
80 passes move false contacts past the local safe neighbour radius. Each
pass tethers motion to its input layout. The best result is audited again
with false_neighbor_rate before returning. The map is not accepted with
more false links than it started with, although hierarchy and other scores
can change. This is distinct from the coarse loss and from the optional
centroid neighbour repair.

Set point_false_neighbor_repair=False to skip the pass, or change its
10,000-row limit with point_false_neighbor_max_samples. The general absolute
floor is zero; the Nations example instead uses an explicit 1,000 km floor
with great-circle distances.
