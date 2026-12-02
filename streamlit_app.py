"""
streamlit_app.py — visual dashboard for the graph fraud detector.

Pick a node (from the top-flagged list or by pasting a tx id), see its fraud
probability, and see WHY: the GNNExplainer subgraph rendered around it, with
edge width showing how much each connection drove the prediction and node
colour showing ground-truth labels.

The app loads the graph + model directly (no dependency on the API service),
so it works standalone:  streamlit run streamlit_app.py
"""

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
import torch

from common import (ILLICIT, LABEL_NAMES, LICIT, UNKNOWN, build_txid_index,
                    explain_node, load_gnn, load_graph, predict_all)

st.set_page_config(page_title="Graph Fraud Detection", page_icon="🕸️",
                   layout="wide")

NODE_COLOUR = {ILLICIT: "#d03b3b", LICIT: "#0ca30c", UNKNOWN: "#898781"}
SURFACE = "#fcfcfb"
INK, INK_2, EDGE = "#0b0b0b", "#52514e", "#c3c2b7"


@st.cache_resource(show_spinner="Loading graph and model ...")
def load_everything():
    data = load_graph()
    model = load_gnn(in_dim=data.num_features)
    probs = predict_all(model, data)
    return data, model, probs, build_txid_index(data)


@st.cache_data(show_spinner="Running GNNExplainer ...")
def cached_explanation(node_idx: int, top_k: int):
    data, model, _, _ = load_everything()
    return explain_node(model, data, node_idx, top_k=top_k)


def subgraph_figure(result, data, max_edges=40):
    """Same drawing logic as explain.py, tuned for the dashboard."""
    sub = result["_subgraph"]
    edge_index, edge_mask = sub["edge_index"], sub["edge_mask"]
    subset, target = sub["subset"], sub["target_local"]

    keep = torch.argsort(edge_mask, descending=True)[:min(max_edges, edge_mask.numel())]
    g = nx.Graph()
    g.add_node(int(target))
    for e in keep.tolist():
        u, v = int(edge_index[0, e]), int(edge_index[1, e])
        w = float(edge_mask[e])
        if not g.has_edge(u, v) or g[u][v]["w"] < w:
            g.add_edge(u, v, w=w)

    pos = nx.spring_layout(g, seed=7, k=0.6)
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=120)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    weights = [g[u][v]["w"] for u, v in g.edges()]
    wmax = max(weights) if weights else 1.0
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color=EDGE,
                           width=[0.5 + 3.5 * w / wmax for w in weights])
    colours = [NODE_COLOUR[int(data.y[int(subset[n])])] for n in g.nodes()]
    sizes = [700 if n == target else 240 for n in g.nodes()]
    rings = [INK if n == target else SURFACE for n in g.nodes()]
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colours, node_size=sizes,
                           edgecolors=rings,
                           linewidths=[2.5 if n == target else 1 for n in g.nodes()])
    top_idx = {n["node_index"] for n in result["top_neighbours"][:5]}
    labels = {n: str(int(data.tx_id[int(subset[n])])) for n in g.nodes()
              if n == target or int(subset[n]) in top_idx}
    nx.draw_networkx_labels(g, pos, labels, ax=ax, font_size=7, font_color=INK)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
               [("illicit", NODE_COLOUR[ILLICIT]), ("licit", NODE_COLOUR[LICIT]),
                ("unknown", NODE_COLOUR[UNKNOWN])]]
    leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)
    ax.axis("off")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
data, model, probs, txid_index = load_everything()

st.title("🕸️ Graph Fraud Detection — Elliptic Bitcoin")
st.caption("GraphSAGE node classification · explanations by GNNExplainer · "
           "edge width = how much that connection drove the prediction")

# ---- sidebar: node picker --------------------------------------------------
st.sidebar.header("Pick a transaction")
test_idx = data.test_mask.nonzero(as_tuple=True)[0]
order = torch.argsort(probs[test_idx], descending=True)[:25]
flagged = test_idx[order]
options = {
    f"tx {int(data.tx_id[i])} — p={float(probs[i]):.3f} "
    f"({LABEL_NAMES[int(data.y[i])]})": int(i)
    for i in flagged.tolist()
}
choice = st.sidebar.selectbox("Top flagged in test window (steps 35–49)",
                              list(options.keys()))
manual = st.sidebar.text_input("...or paste any Elliptic tx id")
top_k = st.sidebar.slider("Neighbours to show in the explanation", 3, 15, 5)

if manual.strip():
    try:
        node_idx = txid_index[int(manual.strip())]
    except (ValueError, KeyError):
        st.sidebar.error("Not a known tx id.")
        st.stop()
else:
    node_idx = options[choice]

# ---- prediction cards -------------------------------------------------------
p = float(probs[node_idx])
true_label = LABEL_NAMES[int(data.y[node_idx])]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fraud probability", f"{p:.1%}")
c2.metric("Predicted", "🚨 illicit" if p >= 0.5 else "✅ licit")
c3.metric("Ground truth", true_label)
c4.metric("Time step", int(data.time_step[node_idx]))

# ---- explanation ------------------------------------------------------------
result = cached_explanation(node_idx, top_k)

left, right = st.columns([3, 2])
with left:
    st.subheader("Explanation subgraph (2-hop receptive field)")
    st.pyplot(subgraph_figure(result, data), use_container_width=True)
with right:
    st.subheader("Top contributing neighbours")
    if result["top_neighbours"]:
        st.dataframe(
            [{"tx id": n["tx_id"],
              "influence": n["importance"],
              "own fraud prob": n["fraud_probability"],
              "label": n["true_label"],
              "time step": n["time_step"]} for n in result["top_neighbours"]],
            use_container_width=True, hide_index=True)
        best = result["top_neighbours"][0]
        st.markdown(
            f"The strongest signal comes from **tx {best['tx_id']}** "
            f"(label: *{best['true_label']}*, own fraud probability "
            f"{best['fraud_probability']:.1%}). GraphSAGE mixed that "
            f"neighbour's representation into this node's embedding during "
            f"message passing — context a flat tabular model never sees.")
    else:
        st.info("This node has no neighbours — the prediction rests on its "
                "own features alone (the graph can't help isolated nodes).")
    with st.expander("Top input features (anonymised indices)"):
        st.table(result["top_features"])
