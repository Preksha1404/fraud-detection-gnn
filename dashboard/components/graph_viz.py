from typing import Any, Optional

import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network


def render_graph(graph_data: Optional[dict[str, Any]], height: int = 420) -> None:
    if not graph_data or not graph_data.get("node_ids"):
        st.info("Select a transaction to view its neighborhood graph.")
        return

    node_ids = graph_data["node_ids"]
    edge_index = graph_data.get("edge_index", [[], []])
    labels = graph_data.get("labels", [0] * len(node_ids))

    g = nx.DiGraph()
    for idx, node_id in enumerate(node_ids):
        short_id = node_id[:12] + "..." if len(node_id) > 12 else node_id
        label = labels[idx] if idx < len(labels) else 0
        if idx == 0:
            color = "#ffffff"
            title = f"Target: {node_id}"
            size = 28
        elif label == 1:
            color = "#dc2626"
            title = f"Illicit: {node_id}"
            size = 18
        else:
            color = "#06b6d4"
            title = f"Licit: {node_id}"
            size = 18
        g.add_node(idx, label=short_id, color=color, title=title, size=size)

    if len(edge_index) == 2:
        for src, dst in zip(edge_index[0], edge_index[1]):
            if src in g.nodes and dst in g.nodes:
                g.add_edge(src, dst)

    net = Network(
        height=f"{height}px",
        width="100%",
        bgcolor="#0f172a",
        font_color="#e2e8f0",
        directed=True,
    )
    net.from_nx(g)
    net.set_options(
        """
        {
          "physics": {
            "enabled": true,
            "barnesHut": {
              "gravitationalConstant": -8000,
              "springLength": 120,
              "springConstant": 0.04
            },
            "stabilization": { "iterations": 100 }
          },
          "interaction": { "hover": true, "navigationButtons": true }
        }
        """
    )

    html = net.generate_html(notebook=False)
    components.html(html, height=height + 20, scrolling=False)
