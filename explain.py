"""
explain.py — run GNNExplainer on flagged fraud nodes.

For each node this produces:
  * results/explanations/<tx_id>.json — the most influential neighbours
    (with importance scores, their own fraud probability and true label)
    plus the top input features
  * results/explanations/<tx_id>.png  — the explanation subgraph drawn with
    NetworkX: edge width = learned importance, node colour = true label

Usage:
    python explain.py                 # explain the top 5 flagged test frauds
    python explain.py --node 230425980 --node 12345    # specific tx ids
    python explain.py --top 10
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch

from common import (ILLICIT, LICIT, RESULTS_DIR, UNKNOWN, build_txid_index,
                    explain_node, load_gnn, load_graph, predict_all, save_json)

EXPL_DIR = RESULTS_DIR / "explanations"

# status colours (fixed roles, never reused as series colours)
NODE_COLOUR = {ILLICIT: "#d03b3b", LICIT: "#0ca30c", UNKNOWN: "#898781"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"


def draw_explanation(result: dict, data, path, max_nodes: int = 40):
    """Draw the explanation subgraph. Only the strongest edges are shown —
    a 2-hop neighbourhood can contain hundreds of nodes, and the point of
    an explanation is the handful that mattered."""
    sub = result["_subgraph"]
    edge_index, edge_mask = sub["edge_index"], sub["edge_mask"]
    subset, target = sub["subset"], sub["target_local"]

    # keep the strongest edges (and always the target's own edges)
    k = min(max_nodes, edge_mask.numel())
    keep = torch.argsort(edge_mask, descending=True)[:k]

    g = nx.Graph()
    g.add_node(int(target))
    for e in keep.tolist():
        u, v = int(edge_index[0, e]), int(edge_index[1, e])
        w = float(edge_mask[e])
        if g.has_edge(u, v):
            g[u][v]["w"] = max(g[u][v]["w"], w)
        else:
            g.add_edge(u, v, w=w)

    pos = nx.spring_layout(g, seed=7, k=0.6)
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    weights = [g[u][v]["w"] for u, v in g.edges()]
    wmax = max(weights) if weights else 1.0
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#c3c2b7",
                           width=[0.5 + 3.5 * w / wmax for w in weights])

    colours, sizes, borders = [], [], []
    for n in g.nodes():
        lab = int(data.y[int(subset[n])])
        colours.append(NODE_COLOUR[lab])
        sizes.append(650 if n == target else 220)
        borders.append(INK if n == target else SURFACE)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colours, node_size=sizes,
                           edgecolors=borders, linewidths=[2.5 if n == target else 1
                                                           for n in g.nodes()])
    # label only the target and its top neighbours — selective direct labels
    top_idx = {n["node_index"] for n in result["top_neighbours"][:5]}
    labels = {n: str(int(data.tx_id[int(subset[n])]))
              for n in g.nodes()
              if n == target or int(subset[n]) in top_idx}
    nx.draw_networkx_labels(g, pos, labels, ax=ax, font_size=7, font_color=INK)

    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
               [("illicit", NODE_COLOUR[ILLICIT]), ("licit", NODE_COLOUR[LICIT]),
                ("unknown", NODE_COLOUR[UNKNOWN])]]
    leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(INK_2)
    ax.set_title(f"Why tx {result['tx_id']} was flagged "
                 f"(p_fraud = {result['fraud_probability']:.3f}) — "
                 f"edge width = influence on the prediction",
                 fontsize=10, color=INK)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", type=int, action="append", default=None,
                    help="Elliptic tx id to explain (repeatable)")
    ap.add_argument("--top", type=int, default=5,
                    help="if no --node: explain the TOP highest-probability "
                         "true frauds from the test set")
    args = ap.parse_args()

    data = load_graph()
    model = load_gnn(in_dim=data.num_features)
    probs = predict_all(model, data)
    txid_index = build_txid_index(data)

    if args.node:
        node_indices = [txid_index[t] for t in args.node]
    else:
        # correctly-flagged frauds in the test window, most confident first
        cand = (data.test_mask & (data.y == ILLICIT)).nonzero(as_tuple=True)[0]
        order = torch.argsort(probs[cand], descending=True)
        node_indices = cand[order[:args.top]].tolist()

    EXPL_DIR.mkdir(parents=True, exist_ok=True)
    for idx in node_indices:
        result = explain_node(model, data, idx)
        tx = result["tx_id"]
        print(f"tx {tx}  p_fraud={result['fraud_probability']:.3f}  "
              f"label={result['true_label']}  "
              f"top neighbour={result['top_neighbours'][0]['tx_id'] if result['top_neighbours'] else '-'}")
        draw_explanation(result, data, EXPL_DIR / f"{tx}.png")
        result.pop("_subgraph")          # tensors — not JSON-serialisable
        save_json(result, EXPL_DIR / f"{tx}.json")
    print(f"wrote explanations to {EXPL_DIR}")


if __name__ == "__main__":
    main()
