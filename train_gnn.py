"""
train_gnn.py — train the GraphSAGE node classifier.

Semi-supervised node classification: the loss is computed only on the
~29k labelled training nodes, but ALL 204k nodes (including the 157k
"unknown" ones) participate in message passing. Unlabelled neighbours
still carry feature information, so the model benefits from the whole
graph even though most of it has no label — one of the quiet superpowers
of GNNs over tabular models, which would have to throw those rows away.

Full-batch training: the entire graph fits comfortably in CPU memory
(204k x 165 floats ≈ 135 MB), so every epoch is one forward/backward pass
over the whole graph. No GPU required. On bigger graphs you would switch
to NeighborLoader mini-batching (GraphSAGE's neighbour *sampling*: for each
seed node, sample e.g. 25 neighbours at hop 1 and 10 at hop 2 instead of
aggregating all of them) — the model code would not change.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (GNN_MODEL_PATH, ILLICIT, RESULTS_DIR, FraudGraphSAGE,
                    fraud_metrics, load_graph, save_json)

HIDDEN_DIM = 128
DROPOUT = 0.3
LR = 0.005
WEIGHT_DECAY = 5e-4
MAX_EPOCHS = 400
PATIENCE = 40          # early-stopping patience on validation AUC-PR
SEED = 42


@torch.no_grad()
def fraud_probs(model, data) -> torch.Tensor:
    model.eval()
    return F.softmax(model(data.x, data.edge_index), dim=1)[:, ILLICIT]


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data = load_graph()
    y_bin = (data.y == ILLICIT).long()   # 0/1 target (UNKNOWN rows never enter the loss)

    # Class weights mirror the baseline's scale_pos_weight: mistakes on the
    # rare fraud class cost ~9x more, so the model can't win by predicting
    # "licit" everywhere.
    tr = data.train_mask
    n_pos = int(y_bin[tr].sum())
    n_neg = int(tr.sum()) - n_pos
    class_weight = torch.tensor([1.0, n_neg / n_pos])
    print(f"train nodes={int(tr.sum()):,} (fraud={n_pos:,})  "
          f"class weight for fraud={class_weight[1]:.2f}")

    model = FraudGraphSAGE(in_dim=data.num_features,
                           hidden_dim=HIDDEN_DIM, dropout=DROPOUT)
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val, best_state, best_epoch = -1.0, None, -1
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        # ---- one full-batch training step --------------------------------
        model.train()
        optim.zero_grad()
        logits = model(data.x, data.edge_index)          # messages flow over ALL nodes
        loss = F.cross_entropy(logits[tr], y_bin[tr],    # ...loss only on labelled train
                               weight=class_weight)
        loss.backward()
        optim.step()

        # ---- validation: AUC-PR on the held-out (later-in-time) steps ----
        probs = fraud_probs(model, data)
        val = fraud_metrics(y_bin[data.val_mask].numpy(),
                            probs[data.val_mask].numpy())["auc_pr"]
        if val > best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 20 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss={loss.item():.4f}  "
                  f"val AUC-PR={val:.4f}  (best {best_val:.4f} @ {best_epoch})")
        if epoch - best_epoch >= PATIENCE:
            print(f"early stop at epoch {epoch} (no val improvement for {PATIENCE})")
            break
    print(f"training took {time.time() - t0:.0f}s; best epoch {best_epoch}")

    # ---- restore best weights and evaluate on the future test steps ------
    model.load_state_dict(best_state)
    probs = fraud_probs(model, data)
    te = data.test_mask
    metrics = fraud_metrics(y_bin[te].numpy(), probs[te].numpy())
    metrics["best_epoch"] = best_epoch
    metrics["val_auc_pr"] = round(best_val, 4)
    print("GraphSAGE test metrics:")
    for k in ("precision", "recall", "f1", "auc_pr", "roc_auc"):
        print(f"  {k:10s} {metrics[k]:.4f}")

    GNN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "hidden_dim": HIDDEN_DIM,
                "dropout": DROPOUT,
                "in_dim": data.num_features}, GNN_MODEL_PATH)
    save_json(metrics, RESULTS_DIR / "metrics_gnn.json")
    np.savez(RESULTS_DIR / "preds_gnn.npz",
             y_true=y_bin[te].numpy(), y_prob=probs[te].numpy(),
             node_index=np.nonzero(te.numpy())[0])
    print(f"Saved model -> {GNN_MODEL_PATH}\nSaved metrics/preds -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
