"""
Module for building and visualizing computational graphs.

Idea:
    - Graph nodes are divided into types: 'variable', 'parameter', 'op', 'output'.
    - Each node has a label (what to display) and a position (where to draw).
    - Edges define the data flow: from operation inputs to the operation itself.
    - The graph is directed and acyclic (DAG).
"""

from __future__ import annotations

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from typing import Dict, Tuple, Optional


# Color scheme by node types
DEFAULT_COLORS: Dict[str, str] = {
    'variable':  '#4A90D9',  # blue
    'parameter': '#2ECC71',  # green
    'op':        '#F39C12',  # orange
    'output':    '#E74C3C',  # red
}

# Node sizes by types
DEFAULT_SIZES: Dict[str, int] = {
    'variable':  4500,
    'parameter': 4500,
    'op':        4000,
    'output':    5000,
}


class GraphBuilder:
    """Computational graph builder."""

    def __init__(self) -> None:
        self._graph = nx.DiGraph()
        self._counter = 0  # for auto-names, if not specified

    # ------------------------------------------------------------------
    # Adding nodes
    # ------------------------------------------------------------------
    def add_variable(
        self,
        name: str,
        label: Optional[str] = None,
        pos: Tuple[float, float] = (0, 0),
    ) -> str:
        """Adds a variable node (graph input)."""
        return self._add_node(name, 'variable', label or name, pos)

    def add_parameter(
        self,
        name: str,
        label: Optional[str] = None,
        pos: Tuple[float, float] = (0, 0),
    ) -> str:
        """Adds a parameter node (coefficient, constant)."""
        return self._add_node(name, 'parameter', label or name, pos)

    def add_operation(
        self,
        name: str,
        label: str,
        pos: Tuple[float, float] = (0, 0),
    ) -> str:
        """Adds an operation node (+, *, d/dx, ...)."""
        return self._add_node(name, 'op', label, pos)

    def add_output(
        self,
        name: str,
        label: Optional[str] = None,
        pos: Tuple[float, float] = (0, 0),
    ) -> str:
        """Adds an output node (computation result)."""
        return self._add_node(name, 'output', label or name, pos)

    # ------------------------------------------------------------------
    # Adding edges
    # ------------------------------------------------------------------
    def add_edge(self, src: str, dst: str) -> None:
        """Adds an edge: data flows from src to dst."""
        if src not in self._graph:
            raise KeyError(f"Source node not found: {src}")
        if dst not in self._graph:
            raise KeyError(f"Target node not found: {dst}")
        self._graph.add_edge(src, dst)

    def add_edges(self, edges) -> None:
        """Adds several edges: [(src, dst), ...]."""
        for src, dst in edges:
            self.add_edge(src, dst)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _add_node(
        self,
        name: str,
        node_type: str,
        label: str,
        pos: Tuple[float, float],
    ) -> str:
        if name in self._graph:
            raise ValueError(f"A node named '{name}' already exists")
        self._graph.add_node(name, type=node_type, label=label, pos=pos)
        self._counter += 1
        return name

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------
    def build(self) -> nx.DiGraph:
        """Returns the constructed graph."""
        if not nx.is_directed_acyclic_graph(self._graph):
            raise ValueError("The graph contains cycles — it is not a DAG")
        return self._graph

    def summary(self) -> str:
        """Brief statistics on the graph."""
        G = self._graph
        lines = [
            f"Nodes: {G.number_of_nodes()}",
            f"Edges: {G.number_of_edges()}",
            f"DAG: {nx.is_directed_acyclic_graph(G)}",
        ]
        for t in ('variable', 'parameter', 'op', 'output'):
            n = sum(1 for _, d in G.nodes(data=True) if d.get('type') == t)
            lines.append(f"  {t}: {n}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------
def visualize_graph(
    G: nx.DiGraph,
    figsize: Tuple[int, int] = (20, 12),
    title: str = "Computational graph",
    colors: Optional[Dict[str, str]] = None,
    sizes: Optional[Dict[str, int]] = None,
    show_legend: bool = True,
) -> None:
    """Visualizes the graph with color coding by node types.

    The legend is placed to the right of the graph so as not to overlap the nodes.
    Fonts are enlarged for readability.
    """
    colors = colors or DEFAULT_COLORS
    sizes = sizes or DEFAULT_SIZES

    fig, ax = plt.subplots(figsize=figsize)

    # All nodes must have positions
    pos = nx.get_node_attributes(G, 'pos')
    missing = [n for n in G.nodes() if n not in pos]
    if missing:
        raise ValueError(f"Nodes without positions: {missing}")

    node_colors = [
        colors.get(G.nodes[n].get('type', 'op'), '#95A5A6')
        for n in G.nodes()
    ]
    node_sizes = [
        sizes.get(G.nodes[n].get('type', 'op'), 1800)
        for n in G.nodes()
    ]
    labels = {n: G.nodes[n].get('label', n) for n in G.nodes()}

    nx.draw(
        G, pos,
        ax=ax,
        with_labels=True,
        labels=labels,
        node_color=node_colors,
        node_size=node_sizes,
        font_size=24,
        font_weight='bold',
        arrows=True,
        arrowsize=26,
        edge_color='#7F8C8D',
        width=1.8,
        connectionstyle='arc3,rad=0.08',
    )

    if show_legend:
        legend_elements = [
            Patch(facecolor=colors['variable'],  label='Variables (input)'),
            Patch(facecolor=colors['parameter'], label='Parameters (input)'),
            Patch(facecolor=colors['op'],        label='Operations'),
            Patch(facecolor=colors['output'],    label='Output nodes'),
        ]
        ax.legend(
            handles=legend_elements,
            loc='upper left',
            bbox_to_anchor=(1.02, 1.0),  # to the right of the graph
            fontsize=14,
            frameon=True,
            borderaxespad=0.0,
        )

    ax.set_title(title, fontsize=18, pad=20)
    ax.axis('off')

    # Margin on the right for the legend
    plt.subplots_adjust(right=0.85)
    plt.tight_layout()
    plt.show()