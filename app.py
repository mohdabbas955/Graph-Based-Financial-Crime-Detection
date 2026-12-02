"""
app.py — FastAPI serving layer.

    GET /health                    liveness probe (used by docker-compose)
    GET /nodes/flagged?limit=10    highest-probability fraud nodes (test window)
    GET /predict/{node_id}         fraud probability + GNNExplainer explanation

`node_id` is an Elliptic transaction id (e.g. 230425980); plain node indices
(0..203768) are also accepted as a fallback for anything that is not a known
tx id.

The graph and model are loaded once at startup, and one full-graph forward
pass pre-computes every node's fraud probability — so /predict answers the
probability instantly and only spends time (~1-2 s) on the on-demand
GNNExplainer run for the explanation.

Run locally:  uvicorn app:app --port 8000
"""

from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Query

from common import (ILLICIT, LABEL_NAMES, build_txid_index, explain_node,
                    load_gnn, load_graph, predict_all)

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    data = load_graph()
    model = load_gnn(in_dim=data.num_features)
    state.update(
        data=data,
        model=model,
        probs=predict_all(model, data),   # pre-computed for all 204k nodes
        txid_index=build_txid_index(data),
    )
    yield
    state.clear()


app = FastAPI(
    title="Graph Fraud Detection API",
    description="GraphSAGE node classification on the Elliptic Bitcoin graph, "
                "with GNNExplainer-backed explanations.",
    lifespan=lifespan,
)


def resolve(node_id: int) -> int:
    """tx id -> node index; falls back to treating small ints as raw indices."""
    if node_id in state["txid_index"]:
        return state["txid_index"][node_id]
    if 0 <= node_id < state["data"].num_nodes:
        return node_id
    raise HTTPException(404, f"{node_id} is neither a known tx id nor a node index")


@app.get("/health")
def health():
    return {"status": "ok", "nodes": int(state["data"].num_nodes)}


@app.get("/nodes/flagged")
def flagged(limit: int = Query(10, ge=1, le=100)):
    """Top predicted frauds in the test window — handy for demos and for
    picking a node to inspect in the dashboard."""
    data, probs = state["data"], state["probs"]
    test_idx = data.test_mask.nonzero(as_tuple=True)[0]
    order = torch.argsort(probs[test_idx], descending=True)[:limit]
    return [{
        "tx_id": int(data.tx_id[i]),
        "node_index": int(i),
        "fraud_probability": round(float(probs[i]), 4),
        "true_label": LABEL_NAMES[int(data.y[i])],
        "time_step": int(data.time_step[i]),
    } for i in test_idx[order].tolist()]


@app.get("/predict/{node_id}")
def predict(node_id: int,
            explain: bool = Query(True, description="run GNNExplainer (~1-2 s)"),
            top_k: int = Query(5, ge=1, le=25)):
    data, probs = state["data"], state["probs"]
    idx = resolve(node_id)

    p = float(probs[idx])
    response = {
        "tx_id": int(data.tx_id[idx]),
        "node_index": idx,
        "time_step": int(data.time_step[idx]),
        "fraud_probability": round(p, 4),
        "predicted_label": "illicit" if p >= 0.5 else "licit",
        "true_label": LABEL_NAMES[int(data.y[idx])],
    }
    if explain:
        result = explain_node(state["model"], data, idx, top_k=top_k)
        response["explanation"] = {
            "method": "GNNExplainer on the node's 2-hop receptive field",
            "top_contributing_neighbours": result["top_neighbours"],
            "top_features": result["top_features"],
        }
    return response
