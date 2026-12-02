"""
common.py — shared code for the fraud-detection GNN project.

Everything that more than one script needs lives here:
  * the GraphSAGE model definition (train_gnn.py, explain.py, app.py, streamlit_app.py)
  * graph / model loading helpers
  * the k-hop-subgraph GNNExplainer wrapper
  * metric computation used by both the GNN and the XGBoost baseline

Keeping the model definition in ONE place matters: the serving layer must build
the exact same architecture as training before loading the state dict.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import k_hop_subgraph

# ---------------------------------------------------------------------------
# Paths (everything is relative to the project root so Docker volumes line up)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

GRAPH_PATH = DATA_DIR / "graph.pt"
GNN_MODEL_PATH = MODEL_DIR / "gnn_graphsage.pt"
XGB_MODEL_PATH = MODEL_DIR / "xgb_baseline.json"

# Label conventions used throughout the project
LICIT, ILLICIT, UNKNOWN = 0, 1, 2
LABEL_NAMES = {LICIT: "licit", ILLICIT: "illicit", UNKNOWN: "unknown"}

# How many message-passing layers the model has == the radius of its
# receptive field. Used by the explainer to cut out exactly the subgraph
# that can influence a prediction.
NUM_HOPS = 2


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class FraudGraphSAGE(torch.nn.Module):
    """2-layer GraphSAGE for node classification (licit vs illicit).

    GraphSAGE ("SAmple and aggreGatE") learns a function that builds a node's
    embedding from (a) the node's own features and (b) an AGGREGATION (here:
    mean) of its neighbours' embeddings. This is "message passing": at each
    layer every node receives messages from its direct neighbours, so after
    2 layers a node's representation summarises its entire 2-hop
    neighbourhood. That is exactly the signal we want for fraud — an illicit
    transaction sitting inside a cluster of other illicit transactions gets
    that context mixed into its embedding, which a flat tabular model can
    never see.

    Unlike vanilla GCN, GraphSAGE's aggregator does not depend on the global
    graph Laplacian, so it is *inductive*: the same trained weights work on
    nodes/subgraphs that were never seen at training time (important for a
    real fraud system where new transactions keep arriving).

    On the full Elliptic graph (~204k nodes) we can afford full-batch
    training on CPU, so we do not use PyG's NeighborLoader sampling here —
    but the architecture is the sampling-friendly one, so scaling up later
    means swapping the loader, not the model.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)   # hop 1: node + direct neighbours
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)  # hop 2: neighbours-of-neighbours
        self.head = torch.nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Layer 1: each node aggregates messages from its 1-hop neighbours.
        h = self.conv1(x, edge_index).relu()
        h = F.dropout(h, p=self.dropout, training=self.training)
        # Layer 2: aggregating again extends the receptive field to 2 hops.
        h = self.conv2(h, edge_index).relu()
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h)  # raw logits; softmax happens in the loss / at predict time


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def load_graph():
    """Load the PyG Data object produced by build_graph.py."""
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"{GRAPH_PATH} not found — run `python build_graph.py` first.")
    # weights_only=False because we are loading a full PyG Data object,
    # not just tensors (safe: the file is produced by our own build step).
    return torch.load(GRAPH_PATH, weights_only=False)


def load_gnn(in_dim: int) -> FraudGraphSAGE:
    """Rebuild the architecture and load trained weights."""
    if not GNN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{GNN_MODEL_PATH} not found — run `python train_gnn.py` first.")
    ckpt = torch.load(GNN_MODEL_PATH, weights_only=False)
    model = FraudGraphSAGE(in_dim=in_dim,
                           hidden_dim=ckpt["hidden_dim"],
                           dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_all(model: FraudGraphSAGE, data) -> torch.Tensor:
    """One full-graph forward pass -> fraud probability for every node."""
    model.eval()
    logits = model(data.x, data.edge_index)
    return F.softmax(logits, dim=1)[:, ILLICIT]


def build_txid_index(data) -> dict[int, int]:
    """Map the original Elliptic transaction id -> our node index."""
    return {int(t): i for i, t in enumerate(data.tx_id.tolist())}


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
def explain_node(model: FraudGraphSAGE, data, node_idx: int,
                 epochs: int = 100, top_k: int = 8) -> dict:
    """Run GNNExplainer on ONE node and summarise which neighbours mattered.

    GNNExplainer works by learning a soft mask over edges (and features):
    it asks "which edges can I drop while keeping the model's prediction for
    this node unchanged?" Edges that survive with a high mask value are the
    ones the prediction actually depends on.

    Trick for speed *and* correctness: a 2-layer GNN's prediction for node v
    can only depend on nodes within 2 hops of v (its receptive field), so we
    first cut out the 2-hop subgraph with k_hop_subgraph() and explain on
    that. The explanation is mathematically identical to explaining on the
    full 204k-node graph, but runs in well under a second.
    """
    # --- 1. Cut out the receptive field --------------------------------
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        int(node_idx), NUM_HOPS, data.edge_index,
        relabel_nodes=True, num_nodes=data.num_nodes)
    sub_x = data.x[subset]
    target_local = int(mapping[0])  # index of our node inside the subgraph

    # --- 2. Learn the edge mask ----------------------------------------
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",          # explain the model's own prediction
        node_mask_type="attributes",       # also learn a feature mask
        edge_mask_type="object",           # one importance score per edge
        model_config=dict(mode="multiclass_classification",
                          task_level="node",
                          return_type="raw"),  # our forward() returns logits
    )
    explanation = explainer(sub_x, sub_edge_index, index=target_local)
    edge_mask = explanation.edge_mask.detach()

    # --- 3. Aggregate edge importance up to neighbour nodes -------------
    # A neighbour's influence = the total mask weight on edges touching it.
    node_score = torch.zeros(subset.size(0))
    src, dst = sub_edge_index
    node_score.scatter_add_(0, src, edge_mask)
    node_score.scatter_add_(0, dst, edge_mask)
    node_score[target_local] = -1.0  # exclude the target itself from ranking

    probs = predict_all(model, data)
    order = torch.argsort(node_score, descending=True)

    neighbours = []
    for local in order[:top_k].tolist():
        if node_score[local] <= 0:
            break
        global_idx = int(subset[local])
        neighbours.append({
            "node_index": global_idx,
            "tx_id": int(data.tx_id[global_idx]),
            "importance": round(float(node_score[local]), 4),
            "fraud_probability": round(float(probs[global_idx]), 4),
            "true_label": LABEL_NAMES[int(data.y[global_idx])],
            "time_step": int(data.time_step[global_idx]),
        })

    # Top contributing input features (Elliptic features are anonymised, so
    # we can only report indices — still useful to see feature vs structure).
    feat_mask = explanation.node_mask.detach()
    feat_score = feat_mask[target_local].abs()
    top_feats = torch.argsort(feat_score, descending=True)[:5]
    top_features = [{"feature_index": int(i), "importance": round(float(feat_score[i]), 4)}
                    for i in top_feats]

    return {
        "node_index": int(node_idx),
        "tx_id": int(data.tx_id[node_idx]),
        "fraud_probability": round(float(probs[node_idx]), 4),
        "true_label": LABEL_NAMES[int(data.y[node_idx])],
        "time_step": int(data.time_step[node_idx]),
        "top_neighbours": neighbours,
        "top_features": top_features,
        # raw pieces for the dashboard's subgraph drawing
        "_subgraph": {
            "subset": subset,            # global node indices in the subgraph
            "edge_index": sub_edge_index,  # local (relabelled) edges
            "edge_mask": edge_mask,
            "target_local": target_local,
        },
    }


# ---------------------------------------------------------------------------
# Metrics (identical for both models -> apples-to-apples comparison)
# ---------------------------------------------------------------------------
def fraud_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                  threshold: float = 0.5) -> dict:
    """Precision / recall / F1 / AUC-PR / ROC-AUC with ILLICIT as positive.

    Accuracy is deliberately absent: with ~90% licit nodes, always answering
    "licit" scores ~90% accuracy while catching zero fraud. AUC-PR is the
    headline number because it summarises the precision/recall trade-off on
    the minority (fraud) class across all thresholds.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc_pr": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "threshold": threshold,
        "n_test": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
    }


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
