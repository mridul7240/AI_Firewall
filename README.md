# AI Firewall Dashboard
Dataset-based UNSW-NB15 prototype combining the existing DQN policy with a graph neural network (GNN). It does not monitor live traffic or filter packets.

## Run
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app uses `data/UNSW_NB15_testing-set.csv`, `models/dqn_firewall.zip`, and `models/preprocessor.pkl`. Existing DQN files and training pipeline are preserved; missing DQN assets are reported, not retrained.

## Graph and learning
`src/gnn.py` represents each traffic record as a node. Features are scaled numerical traffic fields plus one-hot `proto` and `state`. Undirected edges connect nearby rows sharing protocol and state. Neither `label` nor `attack_cat` is used in node features or graph construction. Binary and multi-class GNNs train exclusively on `UNSW_NB15_training-set.csv`; test inputs form their own graph. Large inputs are deterministically capped at 12,000 records. The implementation uses PyTorch mean-neighborhood aggregation and does not require PyTorch Geometric.

The DQN chooses ALLOW/BLOCK; it does not classify attack types. A separate GNN classifier predicts `attack_cat`. GNN training and artifacts are cached/saved under `models/`.

## Dashboard additions
- ROC/precision-recall plots with AUC/AP, interactive GNN threshold evaluation, and an OR-rule DQN/GNN ensemble comparison.
- Per-attack-category precision/recall/F1, protocol/category/probability filters, record drill-down, local perturbation sensitivity explanations, a dataset-batch simulated stream, and Stime/Ltime aggregation timeline.
- The local explanation is a perturbation sensitivity estimate, not SHAP or learned attention. Simulated streaming replays CSV rows; it is not live packet monitoring.

## Tests
Run the automated checks with `python -m unittest src.dashboard_tests`. These cover GNN inference probability output, label/attack-category feature-and-edge exclusion, artifact cache loading, and CSV upload validation. The legacy interactive row-prediction script remains at `src/test.py`.

## Docker deployment
Build and run from the project root (the model and dataset paths are mounted read-only/read-write as appropriate):

```powershell
docker build -t ai-firewall-dashboard .
docker run --rm -p 8501:8501 -v "${PWD}/data:/app/data:ro" -v "${PWD}/models:/app/models" ai-firewall-dashboard
```
Open `http://localhost:8501`. Place the UNSW-NB15 training/testing CSVs in `data/`; supply existing DQN assets in `models/` if DQN scoring is needed. Graph artifacts are cached under `models/`.

## Scope
This prototype produces dataset-based predictions, not live firewall enforcement. Uploaded CSVs must include compatible UNSW-NB15 traffic feature columns. Optional `label` and `attack_cat` fields are ground truth only and are excluded from GNN features and graph construction.
