"""Build native Graphviz diagrams from structured item data, not uploaded DOT."""

from __future__ import annotations

from html import escape
from typing import Any


_PALETTE = {
    "event": ("#f1f5f9", "#64748b"),
    "actor": ("#dbeafe", "#2563eb"),
    "role": ("#ede9fe", "#7c3aed"),
    "resource": ("#dcfce7", "#16a34a"),
    "time_bucket": ("#fef3c7", "#d97706"),
    "transfer_size": ("#f3e8ff", "#9333ea"),
    "access_count": ("#ffedd5", "#ea580c"),
}
_FOCUS = ("#ffedd5", "#ea580c")
_NUMERIC_FIELDS = {
    "bytes_transferred_in": "bytes_in",
    "bytes_transferred_out": "bytes_out",
    "time_delta_seconds": "time_delta_s",
    "requested_duration_seconds": "requested_duration_s",
}


def _text(value: Any, limit: int = 120) -> str:
    """One bounded line of escaped Graphviz HTML-label text."""
    plain = " ".join("".join(c if c.isprintable() else " " for c in str(value)).split())
    if len(plain) > limit:
        half = limit // 2
        plain = plain[:half] + "…" + plain[-half:]
    return escape(plain)


def _provenance(attrs: dict[str, Any]) -> str:
    value = attrs.get("provenance")
    if isinstance(value, str):
        return value.strip()
    entries = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
    keys = list(dict.fromkeys(str(p["source_field"]) for p in entries
                              if isinstance(p, dict) and p.get("source_field")))
    if not keys and attrs.get("source_field"):
        keys = [str(attrs["source_field"])]
    if keys:
        return " / ".join(keys[:2])
    return ""


def _caption(name: Any, attrs: dict[str, Any]) -> str:
    rows = [f"<B>{_text(name) or '—'}</B>"]
    provenance = _provenance(attrs)
    if provenance:
        rows.append(f'<FONT COLOR="#526479" POINT-SIZE="9"><I>prov: {_text(provenance, 85)}</I></FONT>')
    numeric = attrs.get("numeric_features")
    if isinstance(numeric, dict):
        values = [f"{label}={numeric[key]:g}" for key, label in _NUMERIC_FIELDS.items()
                  if isinstance(numeric.get(key), (int, float)) and not isinstance(numeric[key], bool)]
        if values:
            rows.append(f'<FONT POINT-SIZE="9">[{_text(", ".join(values))}]</FONT>')
    return "<" + "<BR/>".join(rows) + ">"


def graphviz_source(payload: dict[str, Any], title: str | None = None) -> str:
    """Render the stored topology and apply the notebook's visual style."""
    directed = bool(payload.get("directed"))
    nodes = [node if isinstance(node, dict) else {"id": node} for node in payload["nodes"]]
    typed = any(node.get("node_type") for node in nodes)
    headline = title or ("Event graph" if typed else "Graph details")
    lines = [
        "digraph G {" if directed else "graph G {",
        'graph [rankdir=LR, bgcolor="white", pad="0.22", nodesep="0.30", ranksep="0.58", '
        f'labelloc=t, label=<<FONT POINT-SIZE="18">{_text(headline)}</FONT>>, fontname="Helvetica"];',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.11,0.07"];',
        'edge [fontname="Helvetica", fontsize=9, arrowsize=0.68, color="#475569"];',
    ]
    ids = {str(node["id"]): f"n{i}" for i, node in enumerate(nodes)}
    for node in nodes:
        node_id = str(node["id"])
        kind = str(node.get("node_type") or "").lower()
        emphasis = node.get("focal") is True or kind == "access_count"
        fill, border = _FOCUS if emphasis else _PALETTE.get(kind, ("#f4f7fb", "#64748b"))
        pen = ", penwidth=2.2" if emphasis else ""
        label = _caption(node.get("label") or node_id, node)
        lines.append(f'{ids[node_id]} [label={label}, fillcolor="{fill}", color="{border}"{pen}];')

    for edge in payload["edges"]:
        a, b = ids.get(str(edge["source"])), ids.get(str(edge["target"]))
        if a is None or b is None:
            continue
        relation = str(edge.get("label") or edge.get("relation") or "")
        parts = [part.strip() for part in relation.split("|")]
        # Older exports join coincident precedence relationships into one label.
        relations = parts if len(parts) > 1 and all(part.startswith("PRECEDES_SHARED_") for part in parts) else [relation]
        for label in relations:
            context = label.startswith("PRECEDES_SHARED_")
            style = ', style=dashed, color="#7c3aed", fontcolor="#6d28d9"' if context else ""
            caption = f' [label={_caption(label, edge)}{style}]' if label else ""
            lines.append(f'{a} {"->" if directed else "--"} {b}{caption};')
    return "\n".join([*lines, "}"])
