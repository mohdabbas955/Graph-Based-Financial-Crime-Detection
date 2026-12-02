"""
evaluate.py — side-by-side comparison of GraphSAGE vs the XGBoost baseline.

Loads the raw test-set probabilities both training scripts saved (same
nodes, same order, same labels) and produces:
    results/pr_curves.png          precision-recall curves, both models
    results/roc_curves.png         ROC curves, both models
    results/confusion_matrices.png both confusion matrices at threshold 0.5
    results/comparison.json        metric table used by results.md
and prints a markdown table you can paste anywhere.
"""

import json

import matplotlib
matplotlib.use("Agg")  # headless — we only write PNGs
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from common import RESULTS_DIR, fraud_metrics, save_json

# Palette (validated categorical slots 1+2, status + chrome tokens)
C_GNN = "#2a78d6"      # blue — series 1
C_XGB = "#1baf7a"      # aqua — series 2
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
SURFACE = "#fcfcfb"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def curve_figure(kind, gnn, xgb, m_gnn, m_xgb, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    if kind == "pr":
        p, r, _ = precision_recall_curve(gnn["y_true"], gnn["y_prob"])
        ax.plot(r, p, color=C_GNN, linewidth=2,
                label=f"GraphSAGE (AUC-PR {m_gnn['auc_pr']:.3f})")
        p, r, _ = precision_recall_curve(xgb["y_true"], xgb["y_prob"])
        ax.plot(r, p, color=C_XGB, linewidth=2,
                label=f"XGBoost, no graph (AUC-PR {m_xgb['auc_pr']:.3f})")
        # chance level for PR = positive prevalence
        prev = gnn["y_true"].mean()
        ax.axhline(prev, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
        ax.annotate(f"chance = {prev:.3f}", xy=(0.02, prev), xytext=(0.02, prev + 0.03),
                    color=MUTED, fontsize=8)
        ax.set_xlabel("Recall (share of fraud caught)")
        ax.set_ylabel("Precision (share of flags that are fraud)")
        ax.set_title("Precision–Recall on future time steps (35–49)", fontsize=11)
    else:
        fpr, tpr, _ = roc_curve(gnn["y_true"], gnn["y_prob"])
        ax.plot(fpr, tpr, color=C_GNN, linewidth=2,
                label=f"GraphSAGE (ROC-AUC {m_gnn['roc_auc']:.3f})")
        fpr, tpr, _ = roc_curve(xgb["y_true"], xgb["y_prob"])
        ax.plot(fpr, tpr, color=C_XGB, linewidth=2,
                label=f"XGBoost, no graph (ROC-AUC {m_xgb['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC on future time steps (35–49)", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    style_axes(ax)
    leg = ax.legend(loc="lower left" if kind == "roc" else "upper right",
                    frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def confusion_figure(m_gnn, m_xgb, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for ax, m, name in ((axes[0], m_gnn, "GraphSAGE"),
                        (axes[1], m_xgb, "XGBoost (no graph)")):
        cm = np.array(m["confusion_matrix"])
        # one-hue sequential fill scaled per cell share of its true class,
        # so the rare fraud row is still readable
        row_share = cm / cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                shade = BLUES[min(int(row_share[i, j] * (len(BLUES) - 1) + 0.5),
                                  len(BLUES) - 1)]
                ax.add_patch(plt.Rectangle((j, 1 - i), 0.96, 0.96, fc=shade,
                                           ec=SURFACE, lw=2))
                dark = row_share[i, j] > 0.55
                ax.text(j + 0.48, 1 - i + 0.55, f"{cm[i, j]:,}",
                        ha="center", va="center", fontsize=13, fontweight="bold",
                        color=SURFACE if dark else INK)
                ax.text(j + 0.48, 1 - i + 0.30, f"{row_share[i, j]:.1%} of actual",
                        ha="center", va="center", fontsize=8,
                        color=SURFACE if dark else INK_2)
        ax.set_xlim(-0.05, 2.0)
        ax.set_ylim(-0.05, 2.0)
        ax.set_xticks([0.48, 1.48], ["predicted licit", "predicted fraud"],
                      fontsize=9, color=INK_2)
        ax.set_yticks([1.48, 0.48], ["actual licit", "actual fraud"],
                      fontsize=9, color=INK_2)
        ax.set_title(name, fontsize=11, color=INK)
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_facecolor(SURFACE)
    fig.suptitle("Confusion matrices at threshold 0.5 — test steps 35–49",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    gnn = np.load(RESULTS_DIR / "preds_gnn.npz")
    xgb = np.load(RESULTS_DIR / "preds_xgb.npz")
    assert np.array_equal(gnn["node_index"], xgb["node_index"]), \
        "both models must be evaluated on identical test nodes"

    m_gnn = fraud_metrics(gnn["y_true"], gnn["y_prob"])
    m_xgb = fraud_metrics(xgb["y_true"], xgb["y_prob"])

    curve_figure("pr", gnn, xgb, m_gnn, m_xgb, RESULTS_DIR / "pr_curves.png")
    curve_figure("roc", gnn, xgb, m_gnn, m_xgb, RESULTS_DIR / "roc_curves.png")
    confusion_figure(m_gnn, m_xgb, RESULTS_DIR / "confusion_matrices.png")

    save_json({"graphsage": m_gnn, "xgboost_no_graph": m_xgb},
              RESULTS_DIR / "comparison.json")

    rows = ["| Metric (illicit = positive) | GraphSAGE | XGBoost (no graph) | Δ |",
            "|---|---|---|---|"]
    for k in ("precision", "recall", "f1", "auc_pr", "roc_auc"):
        d = m_gnn[k] - m_xgb[k]
        rows.append(f"| {k.replace('_', '-').upper()} | {m_gnn[k]:.4f} "
                    f"| {m_xgb[k]:.4f} | {d:+.4f} |")
    table = "\n".join(rows)
    print("\n" + table)
    (RESULTS_DIR / "comparison_table.md").write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
