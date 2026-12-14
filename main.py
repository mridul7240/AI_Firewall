from __future__ import annotations

import argparse
from pathlib import Path

from src.gnn_model import run_gnn_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run AI Firewall models on the UNSW dataset.")
    parser.add_argument("--model", choices=["gnn"], default="gnn", help="Model family to train. DQN remains in src/train.py.")
    parser.add_argument("--train-path", type=str, default="data/UNSW_NB15_training-set.csv", help="Training dataset CSV.")
    parser.add_argument("--test-path", type=str, default="data/UNSW_NB15_testing-set.csv", help="Evaluation dataset CSV.")
    parser.add_argument("--max-samples", type=int, default=4000, help="Cap the number of rows used per split for tractable GNN training.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension of the GNN layer.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.model == "gnn":
        print("Starting GNN training on the UNSW dataset...")
        result = run_gnn_pipeline(
            train_path=Path(args.train_path),
            test_path=Path(args.test_path),
            max_samples=args.max_samples,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            hidden_dim=args.hidden_dim,
        )
        print("Train metrics:", result["train_metrics"])
        print("Test metrics:", result["test_metrics"])
        print("Model and preprocessor saved under models/ and results/.")
        return

    raise ValueError(f"Unsupported model option: {args.model}")


if __name__ == "__main__":
    main()
