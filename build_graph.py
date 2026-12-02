"""
build_graph.py — download the Elliptic Bitcoin dataset and build the graph.

Dataset choice (also explained in the README): the Elliptic dataset is
*graph-native* — 203,769 Bitcoin transactions are the NODES and 234,355
directed payment flows between them are the EDGES. ~2% of nodes are labelled
illicit, ~21% licit, and the rest unknown. Each node carries 165 anonymised
features and a time step 1..49 (each step ≈ two weeks of real time).

We use torch_geometric's built-in downloader (free mirror at data.pyg.org —
no Kaggle account or API key needed), but we deliberately re-process the raw
CSVs ourselves instead of using PyG's pre-baked Data object, because we need
things it throws away: the original transaction ids (for the API), the time
step per node (for a leakage-free temporal split), and a validation mask.

Output: data/graph.pt — a single torch_geometric.data.Data with
    x          [N, 165]  standardised node features
    edge_index [2, 2E]   undirected edges for message passing
    directed_edge_index [2, E] original flow direction (for visualisation)
    y          [N]       0 licit / 1 illicit / 2 unknown
    time_step  [N]       1..49
    tx_id      [N]       original Elliptic transaction id
    train/val/test_mask  temporal split over the *labelled* nodes
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.utils import to_undirected

from common import DATA_DIR, GRAPH_PATH, ILLICIT, LICIT, UNKNOWN

# Temporal split boundaries (time steps).
# WHY NOT A RANDOM NODE SPLIT: in a graph, information leaks across edges.
# With a random split, a test node's direct neighbours are in the training
# set, and message passing hands the model those neighbours' (train-time)
# representations — the test score would measure interpolation, not the
# real task of scoring *future* transactions. Splitting on time mimics
# production: train on the past, validate on the near past, test strictly
# on the future. (Time steps 1-34 vs 35-49 is the split used in the
# original Elliptic paper; we carve validation out of the end of train.)
TRAIN_END = 30   # train: steps 1-30
VAL_END = 34     # val:   steps 31-34
                 # test:  steps 35-49


def main():
    raw_dir = DATA_DIR / "elliptic"
    print("Downloading Elliptic dataset (~180 MB zipped) if not cached ...")
    # Instantiating the PyG dataset class downloads + extracts the raw CSVs.
    EllipticBitcoinDataset(root=str(raw_dir))

    print("Reading raw CSVs ...")
    # 167 columns: txId, time_step, then 165 anonymised features
    # (93 "local" per-transaction features + 72 one-hop aggregate statistics).
    feats = pd.read_csv(raw_dir / "raw" / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(raw_dir / "raw" / "elliptic_txs_classes.csv")
    edges = pd.read_csv(raw_dir / "raw" / "elliptic_txs_edgelist.csv")

    tx_ids = feats[0].to_numpy(dtype=np.int64)
    time_step = feats[1].to_numpy(dtype=np.int64)
    x = feats.iloc[:, 2:].to_numpy(dtype=np.float32)
    n = len(tx_ids)
    print(f"  {n:,} nodes, {len(edges):,} directed edges, {x.shape[1]} features")

    # ---- labels: '1' = illicit, '2' = licit, 'unknown' = unlabelled -----
    label_map = {"1": ILLICIT, "2": LICIT, "unknown": UNKNOWN}
    classes = classes.set_index("txId").loc[tx_ids]  # align to feature order
    y = classes["class"].astype(str).map(label_map).to_numpy(dtype=np.int64)

    # ---- edges: map txId -> contiguous node index ------------------------
    idx_of = {t: i for i, t in enumerate(tx_ids)}
    src = edges["txId1"].map(idx_of).to_numpy(dtype=np.int64)
    dst = edges["txId2"].map(idx_of).to_numpy(dtype=np.int64)
    directed_edge_index = torch.from_numpy(np.stack([src, dst]))

    # Money flows are directed, but suspicion is not: being paid BY a known
    # launderer is as informative as paying one. We therefore let messages
    # travel both ways by adding reverse edges. The directed copy is kept
    # for drawing arrows in the dashboard.
    edge_index = to_undirected(directed_edge_index)

    # ---- feature standardisation (fit on the PAST only) ------------------
    # Scaling helps GNN optimisation. To avoid even distributional leakage
    # from the future, mean/std come from train-period nodes only (all nodes
    # in steps 1-30, labelled or not), then apply to everything. XGBoost is
    # scale-invariant, so both models can share this exact matrix.
    train_period = time_step <= TRAIN_END
    mu = x[train_period].mean(axis=0)
    sigma = x[train_period].std(axis=0)
    sigma[sigma < 1e-6] = 1.0  # guard constant columns
    x = (x - mu) / sigma

    # ---- temporal masks over labelled nodes only -------------------------
    labelled = y != UNKNOWN
    train_mask = torch.from_numpy(labelled & (time_step <= TRAIN_END))
    val_mask = torch.from_numpy(labelled & (time_step > TRAIN_END) & (time_step <= VAL_END))
    test_mask = torch.from_numpy(labelled & (time_step > VAL_END))

    data = Data(
        x=torch.from_numpy(x),
        edge_index=edge_index,
        directed_edge_index=directed_edge_index,
        y=torch.from_numpy(y),
        time_step=torch.from_numpy(time_step),
        tx_id=torch.from_numpy(tx_ids),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    data.validate()

    def frauds(mask):
        m = mask.numpy()
        return f"{int(m.sum()):,} labelled ({int((y[m] == ILLICIT).sum()):,} illicit)"

    print(f"  train (steps 1-{TRAIN_END}):  {frauds(train_mask)}")
    print(f"  val   (steps {TRAIN_END+1}-{VAL_END}): {frauds(val_mask)}")
    print(f"  test  (steps {VAL_END+1}-49): {frauds(test_mask)}")

    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, GRAPH_PATH)
    print(f"Saved graph to {GRAPH_PATH}")


if __name__ == "__main__":
    main()
