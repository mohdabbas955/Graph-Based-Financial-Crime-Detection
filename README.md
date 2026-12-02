<div align="center">

<img src="assets/financial-crime-detection-banner.png" alt="Graph-Based Financial Crime Detection — transaction network, GraphSAGE, explainability and deployment" width="100%">

# Graph-Based Financial Crime Detection

### Graph Neural Networks · Transaction Intelligence · Explainable AI

**Detect suspicious transaction patterns by learning not only from transaction attributes, but also from the relationships between transactions.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/GNN-GraphSAGE-6D5AE6" alt="GraphSAGE">
  <img src="https://img.shields.io/badge/Explainability-GNNExplainer-0F766E" alt="GNNExplainer">
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
</p>

[Overview](#-overview) · [Why Graphs](#-why-use-a-graph-neural-network) · [Workflow](#-end-to-end-workflow) · [Architecture](#-system-architecture) · [Setup](#-getting-started) · [Evaluation](#-evaluation) · [Roadmap](#-roadmap)

</div>

---

## 🔎 Overview

**Graph-Based Financial Crime Detection** is an end-to-end machine learning project that uses a Graph Neural Network (GNN) to identify transactions associated with illicit activity in a cryptocurrency transaction network.

The project uses the **Elliptic Bitcoin transaction dataset**. Each transaction is represented as a node, and a flow of Bitcoin between transactions is represented as an edge. A GraphSAGE model learns from both the attributes of a transaction and information passed from its graph neighbours.

The system compares graph-based learning with a conventional XGBoost model, explains selected predictions using GNNExplainer, and exposes predictions through a FastAPI service and a Streamlit dashboard.

> **Scope note:** The benchmark identifies illicit versus licit-labelled Bitcoin transactions in the Elliptic dataset. It is not a general-purpose bank-card fraud detector, and model predictions should not be treated as proof of criminal activity.

## 💡 Why use a Graph Neural Network?

A traditional machine learning model usually analyses each transaction as an independent row in a table. It can learn from features such as transaction attributes, but it does not naturally represent the relationships between transactions.

Financial crime can involve connected activity: funds may move through several transactions, split into different paths, or converge on another address.

A graph represents these relationships explicitly:

- **Nodes:** transactions.
- **Edges:** flows of funds between transactions.
- **Node features:** anonymised transaction attributes.
- **Labels:** licit, illicit, or unknown (where available).

A Graph Neural Network uses message passing to combine information from a node and its neighbours. This allows the model to learn patterns that a flat tabular model cannot directly observe.

<img src="assets/illustrative-transaction-network.svg" alt="Illustrative graph showing connected transaction nodes and a suspicious subgraph" width="100%">

*Illustrative network only. Node colours are explanatory and do not represent actual predictions or dataset labels.*

## 🎯 Project objectives

1. Build a transaction graph from the Elliptic dataset.
2. Train a GraphSAGE model for node classification.
3. Train an XGBoost baseline using the same node features.
4. Evaluate both models using a time-based train, validation, and test split.
5. Explain selected model predictions using GNNExplainer.
6. Serve prediction and explanation results through an API and dashboard.

## 🔄 End-to-end workflow

<img src="assets/transaction-graph-workflow.svg" alt="End-to-end graph-based financial crime detection workflow" width="100%">

### Step-by-step explanation

| Stage | What happens | Output |
|---|---|---|
| 1. Data preparation | Load transaction features, classes, and edge list | Clean graph inputs |
| 2. Graph construction | Convert transactions into nodes and fund flows into edges | PyTorch Geometric graph |
| 3. Baseline model | Train XGBoost without graph edges | Tabular benchmark |
| 4. GNN training | Train GraphSAGE using graph connectivity | Node risk predictions |
| 5. Evaluation | Compare models on the same future time periods | Metrics and plots |
| 6. Explainability | Apply GNNExplainer to selected node neighbourhoods | Important neighbours and edges |
| 7. Serving | Expose predictions and visualise subgraphs | FastAPI and Streamlit |

## 📚 Dataset: Elliptic Bitcoin Transaction Dataset

The project uses the Elliptic dataset, a graph-based cryptocurrency transaction benchmark.

According to the upstream project documentation, the graph contains:

| Dataset property | Description |
|---|---|
| Nodes | 203,769 Bitcoin transactions |
| Edges | 234,355 flows of funds |
| Node features | 166 columns in the supplied representation, including the transaction ID and time step; 165 anonymised features |
| Time steps | 49 |
| Labels | Licit, illicit, and unknown |
| Class distribution | Strongly imbalanced, with illicit-labelled nodes forming a small minority |

The original data contains a large unknown-label group. Unknown labels should not be casually treated as legitimate transactions.

The upstream project downloads the dataset from a public PyTorch Geometric mirror. Check the upstream data source and its terms before redistributing any dataset files.

## 🧠 Model: GraphSAGE

GraphSAGE is a Graph Neural Network architecture that learns node representations by aggregating information from neighbouring nodes.

In this project, a two-layer GraphSAGE model is used. This allows information to flow across a node's local neighbourhood, including nodes up to two hops away.

### Simplified message-passing idea

```mermaid
flowchart LR
    A["Neighbour nodes"] --> B["Aggregate neighbour information"]
    C["Target transaction features"] --> D["Combine target and neighbour information"]
    B --> D
    D --> E["GraphSAGE layers"]
    E --> F["Node representation"]
    F --> G["Licit / Illicit prediction"]
```

### Why GraphSAGE?

- Learns from node features and graph structure.
- Aggregates information from neighbouring transactions.
- Provides a practical GNN baseline for node classification.
- Can be compared against a tabular model using the same node attributes.

## ⚖️ Baseline comparison: GraphSAGE vs. XGBoost

A key part of the project is to test whether graph relationships add useful information.

| Model | Input | Can use transaction edges? |
|---|---|---|
| XGBoost | Anonymised transaction features | No |
| GraphSAGE | Transaction features and graph connectivity | Yes |

Both models should use the same temporal split and comparable feature preprocessing. This makes the comparison more meaningful: it tests the value of graph structure rather than giving one model an easier evaluation setup.

### Evaluation metrics

Fraud and illicit-activity datasets are usually highly imbalanced. Accuracy alone can be misleading.

The project reports or is designed to report:

- **Precision:** Of the transactions flagged as illicit, how many are labelled illicit?
- **Recall:** Of the illicit-labelled transactions, how many did the model identify?
- **F1-score:** Harmonic mean of precision and recall.
- **PR-AUC:** Precision-recall area under the curve; especially useful for imbalanced classification.
- **ROC-AUC:** Ranking performance across classification thresholds.
- **Confusion matrix:** Counts of true positives, false positives, true negatives, and false negatives.

Use the results generated by your own run when reporting model performance. Do not copy numbers from another machine or run without reproducing them.

## 🔍 Explainability with GNNExplainer

A model prediction is more useful when an analyst can inspect why a transaction was flagged.

GNNExplainer identifies parts of a graph neighbourhood and node features that are important to a model's prediction.

For a selected transaction, the explanation workflow can surface:

- The target transaction.
- Influential neighbouring transactions.
- Important connecting edges.
- Feature importance signals.
- The model's predicted illicit probability.

**Important:** An explanation describes what influenced the model. It does not establish causality or prove wrongdoing.

## 🏗️ System architecture

```mermaid
flowchart TD
    A["Elliptic dataset"] --> B["build_graph.py"]
    B --> C["PyTorch Geometric graph"]
    C --> D["baseline.py — XGBoost"]
    C --> E["train_gnn.py — GraphSAGE"]
    D --> F["evaluate.py"]
    E --> F
    E --> G["explain.py — GNNExplainer"]
    E --> H["app.py — FastAPI"]
    G --> I["Explanation subgraphs"]
    H --> J["Prediction API"]
    I --> K["streamlit_app.py"]
    J --> K
    F --> L["Metrics and evaluation plots"]
```

## 🖥️ Application interface

The project includes two serving components:

| Component | Purpose |
|---|---|
| FastAPI | Exposes health, flagged-node, and prediction endpoints |
| Streamlit | Provides an interactive view of selected predictions and explanation subgraphs |

Example API endpoints:

```text
GET /health
GET /nodes/flagged?limit=5
GET /predict/{tx_id}
```

A prediction response can include a transaction identifier, predicted class, estimated probability, and explanation information where available.

## 🧰 Technology stack

| Technology | Role |
|---|---|
| Python | Project implementation |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph data and GNN layers |
| GraphSAGE | Graph-based node classification |
| XGBoost | Tabular baseline |
| GNNExplainer | Model explanation |
| Scikit-learn | Metrics and preprocessing utilities |
| FastAPI | Prediction API |
| Streamlit | Interactive dashboard |
| Docker | Optional containerised services |

The upstream implementation is designed to run with a CPU-only PyTorch setup and does not require paid APIs.

## 📁 Repository structure

The upstream repository contains the following main components:

```text
fraud-detection-gnn/
│
├── build_graph.py       # Download data and build the graph
├── baseline.py         # XGBoost baseline without graph edges
├── train_gnn.py        # GraphSAGE training
├── evaluate.py         # Model comparison and evaluation plots
├── explain.py          # GNNExplainer explanations
├── common.py           # Shared model and utility functions
├── app.py              # FastAPI application
├── streamlit_app.py    # Interactive dashboard
├── requirements.txt
├── results.md
├── results/
├── docker/
├── docker-compose.yml
└── README.md
```

## ⚙️ Getting started

### Prerequisites

- Python 3.10 or a version supported by the pinned dependencies
- Git
- A CPU-capable machine; a GPU is not required for the upstream workflow
- Internet access for the initial dataset download

### 1. Clone the original starter repository

```bash
git clone https://github.com/markasame/fraud-detection-gnn.git
cd fraud-detection-gnn
```

If you fork and rename the project under your own GitHub account, replace the clone URL with your repository URL.

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If PyTorch or PyTorch Geometric installation fails, follow the official installation instructions for the versions of Python, PyTorch, and CPU/CUDA available on your machine.

### 4. Build the graph

```bash
python build_graph.py
```

This downloads the dataset and prepares the graph data used by the models.

### 5. Train and evaluate

```bash
python baseline.py
python train_gnn.py
python evaluate.py
python explain.py
```

### 6. Run the API and dashboard

Start the API:

```bash
uvicorn app:app --port 8000
```

In another terminal, start the dashboard:

```bash
streamlit run streamlit_app.py
```

The upstream README also documents a Docker Compose option. Follow its instructions after completing the required data and model preparation steps.

## 🧪 Suggested experiments to make this your own

To move beyond simply reproducing the upstream repository, build and document a few focused experiments.

| Experiment | What to investigate | Evaluation |
|---|---|---|
| Temporal generalisation | How does performance change across later time steps? | PR-AUC, recall, precision |
| Class imbalance | How do class weights or sampling strategies affect detection? | PR-AUC, F1, recall |
| Graph contribution | Does graph connectivity improve on the same feature set? | XGBoost vs GraphSAGE |
| Neighbourhood analysis | Which neighbours influence selected predictions? | Explanation review |
| Threshold selection | How does the alert threshold affect false alarms? | Precision-recall trade-off |
| Feature ablation | Which feature groups matter most? | Change in PR-AUC / F1 |

### Example research question

> Does incorporating transaction-network relationships improve the detection of illicit activity compared with a feature-only machine learning model under a strictly temporal evaluation?

This creates a clear, testable project question and gives you a defensible reason to use a GNN.

## 🗺️ Roadmap

Update the checkboxes to reflect the work you personally complete.

- [x] Build transaction graph from Elliptic data
- [x] Train GraphSAGE node classifier
- [x] Establish XGBoost feature-only baseline
- [x] Evaluate on a temporal holdout
- [x] Generate GNNExplainer explanations
- [x] Expose prediction endpoints with FastAPI
- [x] Visualise selected subgraphs with Streamlit
- [ ] Add a reproducible experiment notebook
- [ ] Add threshold selection based on an operational alert budget
- [ ] Add systematic feature and edge ablation studies
- [ ] Add model calibration analysis
- [ ] Add a more detailed analyst feedback workflow

The checked items describe functionality documented in the upstream repository. Verify each item against the version you fork and publish.

## ⚠️ Limitations and responsible use

- The Elliptic benchmark concerns Bitcoin transaction activity; it does not represent every form of financial fraud.
- The dataset's features are anonymised, limiting direct business interpretation.
- Unknown labels are not equivalent to legitimate labels.
- The dataset is highly imbalanced, so accuracy alone is not an adequate metric.
- A predicted illicit label is a model output, not a legal conclusion.
- GNN explanations indicate influential model inputs, not causal proof.
- A benchmark result does not guarantee performance on live financial data.
- Use authorised data only and follow applicable privacy, security, and regulatory requirements.

## 📚 Acknowledgements

This project is adapted from the open-source work:

[markasame/fraud-detection-gnn](https://github.com/markasame/fraud-detection-gnn)

The upstream project provides the Elliptic graph workflow, GraphSAGE model, XGBoost comparison, GNNExplainer workflow, FastAPI service, and Streamlit dashboard.

If you fork or adapt the repository, retain the original author's attribution and applicable licence notices. Clearly document your own experiments and modifications. Do not present inherited code as entirely original work.

## 📄 License

The upstream repository indicates an MIT licence. Preserve its copyright and licence notices when redistributing modified code, and review the licence file in the exact version you fork.

---

<div align="center">

### Learn the network. Detect suspicious patterns. Explain the prediction.

**Graph-Based Financial Crime Detection**

</div>
