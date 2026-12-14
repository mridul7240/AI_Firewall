"Automated dashboard/model checks; run `python -m unittest src.dashboard_tests`."
import unittest
from unittest.mock import patch
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from gnn import TrafficGNN, build_graph, predict_gnn
class DashboardModelTests(unittest.TestCase):
    def _frame(self, include_labels=True):
        rows = []
        for i in range(6):
            row = {"proto": "tcp" if i % 2 else "udp", "state": "FIN" if i % 2 else "CON",
                   "dur": float(i), "spkts": i + 1, "dpkts": i + 2, "sbytes": (i + 1) * 10,
                   "dbytes": (i + 2) * 10, "rate": i + .5, "sttl": 64, "dttl": 64,
                   "sload": i + 1, "dload": i + 2, "sloss": 0, "dloss": 0,
                   "sinpkt": .1, "dinpkt": .2}
            if include_labels:
                row.update(label=i % 2, attack_cat="Normal" if i % 2 == 0 else "DoS")
            rows.append(row)
        return pd.DataFrame(rows)

    def test_predict_gnn_probabilities(self):
        frame = self._frame()
        graph, scaler = build_graph(frame, fit_scaler=True)
        model = TrafficGNN(graph.x.shape[1], 2)
        indices, probabilities = predict_gnn(model, frame.drop(columns=["label", "attack_cat"]), scaler)
        self.assertEqual(indices.tolist(), list(range(len(frame))))
        self.assertEqual(probabilities.shape, (len(frame), 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)

    def test_ground_truth_does_not_change_features_or_graph(self):
        frame = self._frame()
        first, scaler = build_graph(frame, fit_scaler=True)
        changed = frame.copy()
        changed["label"] = 1 - changed["label"]
        changed["attack_cat"] = "changed"
        second, _ = build_graph(changed, scaler=scaler)
        torch.testing.assert_close(first.x, second.x)
        torch.testing.assert_close(first.edge_index, second.edge_index)

    def test_cached_model_artifacts_skip_training(self):
        import app
        from pathlib import Path
        frame = self._frame()
        graph, scaler = build_graph(frame, fit_scaler=True)
        binary, category = TrafficGNN(graph.x.shape[1], 2), TrafficGNN(graph.x.shape[1], 2)
        names = ["gnn_binary.pt", "gnn_binary_scaler.pkl", "gnn_attack_cat.pt", "gnn_attack_cat_scaler.pkl", "gnn_attack_cat_meta.pkl"]
        paths = [Path("models") / ("test_" + name) for name in names]
        original_dir = app.MODEL_DIR
        try:
            for path in paths:
                path.parent.mkdir(exist_ok=True)
            torch.save(binary.state_dict(), paths[0]); app.joblib.dump(scaler, paths[1])
            torch.save(category.state_dict(), paths[2]); app.joblib.dump(scaler, paths[3])
            app.joblib.dump({"encoder": None, "classes": ["DoS", "Normal"], "binary_input_dim": binary.input_dim, "category_input_dim": category.input_dim}, paths[4])
            app.MODEL_DIR = Path("models")
            # Point loader at the isolated test artifacts through path-name mapping.
            with patch.object(app, "MODEL_DIR") as model_dir:
                model_dir.__truediv__.side_effect = lambda name: paths[names.index(name)]
                app.get_gnn.clear()
                with patch.object(app, "train_gnn", side_effect=AssertionError("cache missed")):
                    loaded = app.get_gnn()
                self.assertEqual(loaded[0].input_dim, binary.input_dim)
        finally:
            app.MODEL_DIR = original_dir
            app.get_gnn.clear()
            for path in paths:
                path.unlink(missing_ok=True)

    def test_upload_validation(self):
        import app
        valid = self._frame(include_labels=False)
        self.assertIs(app.validate_upload(valid), valid)
        with self.assertRaisesRegex(ValueError, "Required features missing"):
            app.validate_upload(pd.DataFrame({"proto": ["tcp"]}))
        with self.assertRaisesRegex(ValueError, "Dataset is empty"):
            app.validate_upload(valid.iloc[:0])

if __name__ == "__main__":
    unittest.main()
