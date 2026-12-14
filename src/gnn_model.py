from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

IGNORED_COLUMNS = {"id", "attack_cat", "label"}
CATEGORICAL_COLUMNS = ["proto", "service", "state"]


def get_numeric_columns(frame: pd.DataFrame) -> List[str]:
    numeric_columns = []
    for column in frame.columns:
        if column in IGNORED_COLUMNS:
            continue
        if column in CATEGORICAL_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            numeric_columns.append(column)
    return numeric_columns


def get_feature_columns(frame: pd.DataFrame) -> List[str]:
    columns = get_numeric_columns(frame) + CATEGORICAL_COLUMNS
    return [column for column in columns if column in frame.columns]


def build_preprocessor(train_frame: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = get_numeric_columns(train_frame)
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in train_frame.columns]

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
        ]
    )

    transformer.fit(train_frame[numeric_columns + categorical_columns])
    return transformer


def prepare_dataset(frame: pd.DataFrame, preprocessor: ColumnTransformer | None = None):
    columns = get_feature_columns(frame)
    feature_frame = frame[columns]

    if preprocessor is None:
        preprocessor = build_preprocessor(frame)

    processed = preprocessor.transform(feature_frame)
    labels = frame["label"].to_numpy(dtype=np.float32)
    return processed, labels, preprocessor


def build_knn_graph(features: np.ndarray, k_neighbors: int = 12) -> np.ndarray:
    if features.shape[0] == 0:
        raise ValueError("Graph features cannot be empty.")

    similarity = cosine_similarity(features)
    np.fill_diagonal(similarity, 0.0)

    adjacency = np.zeros((features.shape[0], features.shape[0]), dtype=np.float32)
    neighbor_count = min(k_neighbors, features.shape[0] - 1)

    for row_index in range(features.shape[0]):
        nearest = np.argsort(similarity[row_index])[::-1][:neighbor_count]
        adjacency[row_index, nearest] = 1.0
        adjacency[nearest, row_index] = 1.0

    adjacency += np.eye(features.shape[0], dtype=np.float32)
    return adjacency


class TrafficGNN(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64):
        super().__init__()
        self.input_layer = nn.Linear(in_features, hidden_dim)
        self.hidden_layer = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.input_layer(node_features))
        mixed = adjacency @ hidden
        hidden = F.relu(self.hidden_layer(mixed + hidden))
        return self.output_layer(hidden).squeeze(-1)


def _train_epoch(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, adjacency: torch.Tensor, optimizer: torch.optim.Optimizer):
    model.train()
    optimizer.zero_grad()
    logits = model(features, adjacency)
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_gnn(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    hidden_dim: int = 64,
    device: str | None = None,
) -> Tuple[nn.Module, Dict[str, float], np.ndarray]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    features_tensor = torch.tensor(features, dtype=torch.float32, device=device)
    labels_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
    adjacency = torch.tensor(build_knn_graph(features), dtype=torch.float32, device=device)

    model = TrafficGNN(features.shape[1], hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: List[float] = []
    for _ in range(epochs):
        batch_loss = _train_epoch(model, features_tensor, labels_tensor, adjacency, optimizer)
        history.append(batch_loss)

    with torch.no_grad():
        logits = model(features_tensor, adjacency)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).cpu().numpy().astype(int)

    metrics = {
        "loss": float(history[-1]),
        "accuracy": float(accuracy_score(labels.astype(int), predictions)),
        "precision": float(precision_score(labels.astype(int), predictions, zero_division=0)),
        "recall": float(recall_score(labels.astype(int), predictions, zero_division=0)),
        "f1": float(f1_score(labels.astype(int), predictions, zero_division=0)),
    }
    return model, metrics, predictions


def evaluate_gnn(model: nn.Module, features: np.ndarray, labels: np.ndarray, *, device: str | None = None) -> Dict[str, float]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    features_tensor = torch.tensor(features, dtype=torch.float32, device=device)
    adjacency = torch.tensor(build_knn_graph(features), dtype=torch.float32, device=device)
    model.to(device)
    model.eval()

    with torch.no_grad():
        logits = model(features_tensor, adjacency)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).cpu().numpy().astype(int)

    labels_int = labels.astype(int)
    return {
        "accuracy": float(accuracy_score(labels_int, predictions)),
        "precision": float(precision_score(labels_int, predictions, zero_division=0)),
        "recall": float(recall_score(labels_int, predictions, zero_division=0)),
        "f1": float(f1_score(labels_int, predictions, zero_division=0)),
    }


def run_gnn_pipeline(
    train_path: str | Path = DATA_DIR / "UNSW_NB15_training-set.csv",
    test_path: str | Path = DATA_DIR / "UNSW_NB15_testing-set.csv",
    *,
    max_samples: int = 4000,
    epochs: int = 25,
    learning_rate: float = 1e-3,
    hidden_dim: int = 64,
    random_state: int = 42,
):
    train_frame = pd.read_csv(train_path)
    test_frame = pd.read_csv(test_path)

    train_frame = train_frame.sample(min(len(train_frame), max_samples), random_state=random_state).reset_index(drop=True)
    test_frame = test_frame.sample(min(len(test_frame), max_samples), random_state=random_state).reset_index(drop=True)

    preprocessor = build_preprocessor(train_frame)
    train_features, train_labels, _ = prepare_dataset(train_frame, preprocessor)
    test_features, test_labels, _ = prepare_dataset(test_frame, preprocessor)

    model, train_metrics, _ = train_gnn(
        train_features,
        train_labels,
        epochs=epochs,
        learning_rate=learning_rate,
        hidden_dim=hidden_dim,
    )
    test_metrics = evaluate_gnn(model, test_features, test_labels)

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    torch.save(model.state_dict(), MODELS_DIR / "gnn_firewall.pt")
    with open(MODELS_DIR / "gnn_preprocessor.pkl", "wb") as handle:
        import pickle

        pickle.dump(preprocessor, handle)

    payload = {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "max_samples": max_samples,
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "random_state": random_state,
    }
    with open(RESULTS_DIR / "gnn_firewall_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "preprocessor": preprocessor,
        "model": model,
    }


if __name__ == "__main__":
    run_gnn_pipeline()
