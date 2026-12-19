"""Rank strips for labelled embedding comparisons."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from .metrics import ClassRivalOrderResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def plot_class_rival_order(
    results: Mapping[str, ClassRivalOrderResult],
    source_class,
    *,
    title: str | None = None,
    class_colors: Mapping | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot one source class's competing-class order across embeddings.

    Pass a mapping from method names to results of
    :func:`imste.class_rival_order`. All results must have the same reference
    profile. The original order appears first, followed by the methods in
    mapping order. Colors identify rival classes consistently. An equals
    sign between two badges denotes tied ranks, not an inferred order.

    `source_class` is the original label, not a class index. `class_colors`
    optionally maps class labels to Matplotlib colors. Draw into `ax` when
    supplied, otherwise create a new figure. Returns `(figure, axes)`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import FancyBboxPatch

    if not isinstance(results, Mapping) or not results:
        raise ValueError("results must be a nonempty mapping of method names to metric results.")
    if not all(isinstance(r, ClassRivalOrderResult) for r in results.values()):
        raise TypeError("results must contain ClassRivalOrderResult values.")
    ref = next(iter(results.values())).reference
    for r in results.values():
        other = r.reference
        if not (
            np.array_equal(ref.classes, other.classes)
            and np.array_equal(ref.sample_indices, other.sample_indices)
            and np.array_equal(ref.sample_labels, other.sample_labels)
            and ref.aggregation == other.aggregation
            and ref.n_neighbors == other.n_neighbors
            and np.array_equal(ref.ranks, other.ranks, equal_nan=True)
        ):
            raise ValueError("All results must share the same original rank profile.")
    matches = [i for i, label in enumerate(ref.classes) if label == source_class]
    if not matches:
        raise ValueError(f"Unknown source class {source_class!r}; choose from {ref.classes.tolist()}.")
    i = matches[0]
    rows = [("Original space", ref.ranks[i])]
    rows.extend((name, r.embedding.ranks[i]) for name, r in results.items())
    rivals = len(ref.classes) - 1
    if ax is None:
        longest = max(map(lambda label: len(str(label)), ref.classes))
        width = max(7.5, 2 + rivals * max(.78, .10 * longest))
        fig, ax = plt.subplots(
            figsize=(width, max(2.8, .43 * len(rows) + 1.65)), layout="constrained"
        )
    else:
        fig = ax.figure

    palette = plt.get_cmap("tab10" if len(ref.classes) <= 10 else "tab20")
    colors = class_colors or {}
    ax.set(
        xlim=(-.52, rivals - .48), ylim=(len(rows) - .42, -.48),
        title=title if title is not None else f"Rivals to class {source_class}",
        xticks=np.arange(rivals), xticklabels=[str(i+1) for i in range(rivals)],
        yticks=np.arange(len(rows)), yticklabels=[name for name, _ in rows],
    )
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Closest rival → farthest rival")
    ax.tick_params(axis="both", length=0, pad=8)
    for edge in ax.spines.values():
        edge.set_visible(False)

    for row, (_, ranks) in enumerate(rows):
        order = np.argsort(ranks, kind="stable")[:rivals]
        for pos, j in enumerate(order):
            label = ref.classes[j]
            rgb = np.array(to_rgb(colors.get(label, palette(int(j) % palette.N))))
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb+.055)/1.055)**2.4)
            lum = linear @ np.array([.2126, .7152, .0722])
            ax.add_patch(FancyBboxPatch(
                (pos-.335, row-.33), .67, .66,
                boxstyle="round,pad=0.01,rounding_size=.105", facecolor=rgb, edgecolor="none",
            ))
            foreground = "white" if 1.05/(lum+.05) >= (lum+.05)/.05 else "#111111"
            ax.text(pos, row, str(label), color=foreground, ha="center", va="center",
                    fontsize=10, fontweight="bold")
            if pos and np.isclose(ranks[j], ranks[order[pos-1]], atol=1e-9, rtol=0):
                ax.text(pos-.5, row, "=", color="#3f566b", ha="center", va="center", fontsize=9)
    ax.axhline(.5, color="#c7d4e0", linewidth=1)
    ax.get_yticklabels()[0].set_weight("bold")
    return fig, ax
