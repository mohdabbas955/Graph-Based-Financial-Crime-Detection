"""
baseline.py — flat XGBoost baseline that IGNORES the graph structure.

This is the control experiment. It sees the exact same 165 node features,
the exact same temporal train/val/test split, and is tuned with the same
imbalance handling — the ONLY thing it cannot see is the edges. Any test
improvement the GNN shows over this model is therefore attributable to the
graph structure, not to different features or a different split.

(Same approach as the churn project's tabular pipeline: gradient-boosted
trees on a feature matrix, early-stopped on a validation set.)
"""

import numpy as np
from xgboost import XGBClassifier

from common import (ILLICIT, RESULTS_DIR, XGB_MODEL_PATH, fraud_metrics,
                    load_graph, save_json)


def main():
    data = load_graph()

    # Node features -> plain numpy matrix; each row is now an independent
    # sample, exactly like a row in a churn table. Edges are simply dropped.
    X = data.x.numpy()
    y = (data.y == ILLICIT).numpy().astype(int)  # 1 = fraud, 0 = licit

    tr = data.train_mask.numpy()
    va = data.val_mask.numpy()
    te = data.test_mask.numpy()

    # Class imbalance: ~1 illicit per ~9 licit in train. scale_pos_weight
    # multiplies the loss on positive (fraud) examples so the trees don't
    # just learn to say "licit".
    spw = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
    print(f"train={tr.sum():,}  val={va.sum():,}  test={te.sum():,}  "
          f"scale_pos_weight={spw:.2f}")

    model = XGBClassifier(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=spw,
        eval_metric="aucpr",          # early-stop on the metric we care about
        early_stopping_rounds=40,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    print(f"best iteration: {model.best_iteration}")

    # ---- evaluate on the held-out FUTURE time steps ----------------------
    prob_test = model.predict_proba(X[te])[:, 1]
    metrics = fraud_metrics(y[te], prob_test)
    print("XGBoost (no graph) test metrics:")
    for k in ("precision", "recall", "f1", "auc_pr", "roc_auc"):
        print(f"  {k:10s} {metrics[k]:.4f}")

    XGB_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(XGB_MODEL_PATH)
    save_json(metrics, RESULTS_DIR / "metrics_xgb.json")

    # Save raw test probabilities so evaluate.py can draw both models'
    # PR/ROC curves on the same axes.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS_DIR / "preds_xgb.npz", y_true=y[te], y_prob=prob_test,
             node_index=np.nonzero(te)[0])
    print(f"Saved model -> {XGB_MODEL_PATH}\nSaved metrics/preds -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
