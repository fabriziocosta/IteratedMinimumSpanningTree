# What IMSTE optimizes

IMSTE first builds a ranked MST graph, lays it out, and optionally adjusts
the final 2D display. The losses depend on the stage:

| Stage | What moves | What is optimized |
| --- | --- | --- |
| Coarse graph layout | Supernodes | Weighted edge attraction and sampled non-edge repulsion |
| Coarse refinement, before each expansion | Supernodes | Feature-space distance order, multiscale grouping, and a tether to the current layout |
| Full-resolution layout | Original points | Ranked edge attraction and sampled non-edge repulsion |
| Post-fit display and evaluation | No changes to the fitted estimator | Evaluation scores do not enter any loss; display de-crowding, if enabled, is a separate pass |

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

## Coarse refinement: order and groups

The existing MST hierarchy determines which points become supernodes.
On each eligible coarse level, after its edge-based layout and before
expansion, IMSTE applies two separate comparisons:

1. **Distance order.** From supernode A, if sampled original-feature members
   make B clearly closer than C, penalize the map when C is closer than B.
   Already-correct orders have no penalty. Clearer original-space comparisons
   get more weight, up to a cap.
2. **Multiscale grouping.** Build an average-linkage reference tree on the
   pooled original features of the supernodes. At several cuts of that
   tree, choose a same-group partner B and a different-group partner C
   for A. Penalize the map unless B is closer than C by a small relative
   margin. This tree supplies comparisons; it does not regroup or replace
   the MST supernodes. On large levels, the grouping term builds its
   reference tree on at most 2,048 sampled supernodes.

Both terms use a squared hinge on the log distance ratio. With layout
distances `d(A,B)` and `d(A,C)`, the gap is approximately
`log(d(A,B) / d(A,C))`; the implementation adds a small floor to the
squared distances. Distance order asks for a nonpositive gap, while
grouping allows zero loss only below its margin (`gap + 0.10 <= 0`).
The coarse optimizer minimizes the distance-order loss plus
`0.25 * grouping_loss` and a squared displacement tether
(`0.35 * mean_squared_displacement` in the normalized coordinates).
The tether keeps the new comparisons from overwhelming the settled
coarse layout. These weights are implementation defaults, not Explorer
controls, and are separate from `lambda_rep`.

The full-resolution graph does **not** use these coarse terms. They also do
not run if the hierarchy is disabled or unavailable, or when explicit
initial coordinates are supplied. Feature-free graph fits do not build
feature-space comparisons. The fitted estimator’s
`hierarchy_ordinal_levels_` records counts and before/after losses by level.

## Scores are not losses

- **Rival-class order** checks which rival class is nearer in 2D. It uses
  labels for evaluation, unlike the label-free coarse distance-order term.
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
