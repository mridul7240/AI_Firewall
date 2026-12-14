# AI Firewall — Developer Briefing Notes

Use these notes to explain the project to anyone (interviews, reviews, walkthroughs).

## 1. What the project is (one-liner)
**AI Firewall Dashboard** — a Streamlit web app that analyzes network traffic records from the **UNSW-NB15 dataset** and decides **ALLOW/BLOCK** using a **DQN (reinforcement learning)** model, plus a **GNN (Graph Neural Network)** that classifies traffic as normal/attack and predicts the **attack category** (e.g., Fuzzers, DoS, Exploits, etc).

** it is a *dataset-based prototype* — it does NOT monitor live traffic or filter real packets.

## 2. Tech stack (requirements.txt)
- **Streamlit** — dashboard UI
- **pandas / numpy** — data handling
- **scikit-learn** — preprocessing (scaling, one-hot encoding)
- **PyTorch** — GNN model
- **stable-baselines3 + gymnasium** — DQN agent & RL environment
- **plotly** — interactive charts (confusion matrices, ROC, PR curves)
- **joblib** — saving/loading scalers & preprocessors

## 3. Project structure
```
AI_Firewall/
├── app.py                  # Main Streamlit dashboard (4 pages: Home, Traffic analysis, Evaluation & analytics, About models)
├── main.py                 # CLI entry point to train the GNN (python main.py)
├── requirements.txt        # Dependencies
├── Dockerfile              # Docker deployment (port 8501)
├── README.md               # Project docs
├── data/                   # UNSW_NB15_training-set.csv (~32 MB) & testing-set.csv (~15 MB)
├── models/                 # Saved artifacts:
│   ├── dqn_firewall.zip    # Trained DQN agent (ALLOW/BLOCK)
│   ├── gnn_binary.pt       # GNN: normal vs attack
│   ├── gnn_attack_cat.pt   # GNN: multi-class attack category
│   ├── *_scaler.pkl        # StandardScalers + one-hot column metadata
│   └── preprocessor.pkl    # DQN feature preprocessor
├── results/                # gnn_firewall_metrics.json
├── src/
│   ├── gnn.py              # GNN used by dashboard (GraphConv, build_graph, TrafficGNN)
│   ├── gnn_model.py        # GNN pipeline (cosine-similarity KNN graph, run_gnn_pipeline)
│   ├── environment.py      # AIFirewallEnv — Gymnasium env for DQN (reward +1 correct, 0 wrong)
│   ├── preprocessing.py    # ColumnTransformer: scale numerics + one-hot categoricals (DQN path)
│   ├── train.py            # Trains the DQN
│   ├── evaluate.py         # DQN metrics: accuracy, precision, recall, F1, FPR, FNR, confusion matrix
│   ├── data_loader.py      # Loads train/test CSVs
│   ├── test.py             # Legacy interactive single-row prediction script
│   └── dashboard_tests.py  # Automated unittest suite (python -m unittest src.dashboard_tests)
└── tests/, .venv/
```

## 4. How the two models work (key talking point)
- **DQN (decision maker):** Deep Q-Network from stable-baselines3, trained in a custom Gym environment where each traffic record is a state and the two actions are **ALLOW or BLOCK**. Reward = +1 for a correct decision, 0 otherwise. It decides — it does **not** classify attack types.
- **GNN (context/classifier):** Each traffic record becomes a **graph node** (scaled numeric features + one-hot `proto` and `state`). **Edges** connect nearby records sharing the same protocol and state (undirected). Two GNNs:
  1. **Binary** — normal vs attack
  2. **Multi-class** — predicts `attack_cat` (Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms, Normal)
- **Architecture:** hand-rolled `GraphConv` using **mean-neighborhood aggregation** (2 layers, hidden dim 32, dropout 0.2) — deliberately avoids requiring PyTorch Geometric.
- **No label leakage (critical):** `label` and `attack_cat` are **ground truth only** — never used in node features or graph construction. Automated tests explicitly verify this.
- **Ensemble:** an **OR-rule** comparison of DQN and GNN predictions is shown on the dashboard.

## 5. Dashboard features (app.py)
- **Home:** summary metrics of both models.
- **Traffic analysis:** built-in testing CSV or CSV upload (validated against 16 required columns: `dur, proto, state, spkts, dpkts, sbytes, dbytes, rate, sttl, dttl, sload, dload, sloss, dloss, sinpkt, dinpkt`), a row-count slider, **simulated live streaming** (replays CSV rows in configurable batches — not real packet capture), confusion matrix plots, filters, record drill-down.
- **Evaluation & analytics:** ROC & precision-recall curves with AUC/AP, interactive GNN decision-threshold slider, per-attack-category precision/recall/F1, DQN vs GNN vs OR-ensemble comparison, `Stime`/`Ltime` timeline.
- **Explainability:** local explanations via **perturbation sensitivity** (jitter features, see how predictions change) — NOT SHAP or learned attention. Be honest about that.
- **Limits:** large inputs are deterministically capped at **12,000 records** for graph scoring.

## 6. Training (main.py)
`python main.py` runs the GNN pipeline with defaults: max 4,000 samples per split, 25 epochs, LR 1e-3, hidden dim 64. Metrics printed; artifacts saved to `models/` and `results/`. DQN training lives in `src/train.py` (already-trained model ships in `models/`; the app loads it, doesn't retrain).

## 7. Running it
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py        # dashboard on http://localhost:8501
.\.venv\Scripts\python.exe main.py                        # train GNN
python -m unittest src.dashboard_tests                    # run tests
```

## 8. Docker deployment
```powershell
docker build -t ai-firewall-dashboard .
docker run --rm -p 8501:8501 -v "${PWD}/data:/app/data:ro" -v "${PWD}/models:/app/models" ai-firewall-dashboard
```
Data mounted **read-only**, models folder read-write (graph artifacts get cached there). Open `http://localhost:8501`.

## 9. Scope & honest limitations (always state these)
- Dataset-based predictions, **no live firewall enforcement / packet filtering**
- Simulated streaming only replays CSV rows
- Explanations are perturbation estimates, not SHAP
- GNN trains only on the training CSV; test inputs form their own separate graph
- Works only with UNSW-NB15-compatible column schemas

## 10. Tests (what's covered)
`src/dashboard_tests.py` covers: GNN inference returns proper probabilities, labels/attack categories are excluded from features & edges, artifact cache loading works, and CSV upload validation rejects bad schemas. Legacy manual script: `src/test.py`.

---

## Elevator pitch
*"It's an AI-based firewall prototype on the UNSW-NB15 benchmark. A reinforcement-learning DQN agent makes ALLOW/BLOCK decisions, while a custom graph neural network — built with mean-neighborhood aggregation on PyTorch — classifies traffic as normal or attack and identifies the attack category, all visualized through a Streamlit dashboard with ROC/PR analytics, an ensemble comparison, and perturbation-based explainability. It's designed for evaluation on datasets, not live deployment, with strict label-leakage prevention enforced by automated tests."*





1. "Records to analyze (first N rows)" = 1000
The app takes the first 1000 rows of your selected dataset (the built-in UNSW-NB15 testing CSV, since no upload is active).

2. "Simulated live mode" is checked ✔️
Instead of processing all 1000 rows at once, the app enters streaming mode — but it's a simulation:

It does not capture real network packets. It just replays the CSV rows as if they were arriving live from a network sensor.
This is the key point to remember when explaining your project: no live traffic monitoring, only replay of stored dataset rows.
3. "Rows per simulated batch" = 500
The 1000 rows get split into batches of 500:

Batch 1: rows 1–500
Batch 2: rows 501–1000
4. "Seconds between batches" = 1.0
After displaying batch 1 and its results, the app pauses 1 second before showing batch 2 — mimicking real-time traffic arrival. A progress bar tracks how much of the stream has been processed.

5. "Models" — all three selected
Each batch's rows get scored by:

DQN firewall action → ALLOW/BLOCK decision per record
GNN attack detection → probability the record is an attack (binary normal vs attack)
Attack-category classifier → which UNSW-NB15 category it looks like (Fuzzers, DoS, Exploits, etc.)
6. Click "Analyze selected records"
Each batch is scored by all three models.
The Prediction results table below updates to show the latest batch (the tail(500) of everything processed so far) — so you see the stream "moving."
When it finishes, results for all 1000 rows (2 batches × 500) have been processed, with a 1-second delay between them. Total runtime ≈ 2 seconds of streaming + model inference time.
Quick caveats (worth mentioning if asked)
DQN/GNN probabilities have confusion-matrix and threshold analytics available on the Evaluation & analytics page, not here.
If you raised batch size to 1000, everything processes in one shot; if you set it to 100, you'd get 10 batches with 1-second gaps.
Graph scoring is capped at 12,000 records — with 1000 rows you're well under that limit, so no capping occurs.