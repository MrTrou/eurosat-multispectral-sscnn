import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_multispectral import BAND_GROUPS
from run_experiments import (
    aggregate,
    attention_analysis,
    band_group_ablation,
    classification_report,
    train_one,
)


def tiny_data(n_per_class: int = 4):
    generator = torch.Generator().manual_seed(0)
    y = torch.arange(10).repeat(n_per_class)
    x = torch.randn(10 * n_per_class, 13, 64, 64, generator=generator)
    x[:, 4] += y[:, None, None].float() * 2.0
    return {"train": (x, y), "validation": (x[:20], y[:20]), "test": (x, y)}


class ClassificationReportTest(unittest.TestCase):
    def test_perfect_prediction_gives_unit_metrics(self):
        y = np.repeat(np.arange(10), 3)
        report = classification_report(y, y)
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["macro_f1"], 1.0)
        self.assertEqual(np.trace(np.array(report["confusion"])), 30)

    def test_confusion_matrix_counts_every_sample(self):
        rng = np.random.RandomState(0)
        y_true, y_pred = rng.randint(0, 10, 200), rng.randint(0, 10, 200)
        report = classification_report(y_true, y_pred)
        self.assertEqual(int(np.array(report["confusion"]).sum()), 200)
        self.assertAlmostEqual(report["accuracy"], float((y_true == y_pred).mean()))


class TrainingLoopTest(unittest.TestCase):
    def setUp(self):
        self.data = tiny_data()
        self.device = torch.device("cpu")

    def test_one_epoch_returns_complete_run_record(self):
        run, model = train_one("sscnn_full", 42, self.data, self.device, epochs=1, batch_size=8, lr=1e-3)
        self.assertEqual(run["seed"], 42)
        self.assertEqual(len(run["history"]["val_acc"]), 1)
        self.assertEqual(run["best_epoch"], 1)
        self.assertEqual(int(np.array(run["test"]["confusion"]).sum()), 40)
        self.assertGreater(run["parameters"], 0)
        json.dumps(run)

    def test_same_seed_gives_same_loss_curve(self):
        first, _ = train_one("baseline_2d_rgb", 7, self.data, self.device, epochs=2, batch_size=8, lr=1e-3)
        second, _ = train_one("baseline_2d_rgb", 7, self.data, self.device, epochs=2, batch_size=8, lr=1e-3)
        np.testing.assert_allclose(first["history"]["train_loss"], second["history"]["train_loss"], rtol=1e-5)

    def test_attention_and_group_ablation_cover_all_bands_and_groups(self):
        _, model = train_one("sscnn_full", 1, self.data, self.device, epochs=1, batch_size=8, lr=1e-3)
        x, y = self.data["test"]
        attention = attention_analysis(model, x, y)
        self.assertEqual(len(attention["mean"]), 13)
        self.assertEqual(len(attention["per_class"]), 10)
        ablation = band_group_ablation(model, x, y)
        self.assertEqual(set(ablation), {"baseline", *BAND_GROUPS})

    def test_aggregate_reads_run_files(self):
        run, _ = train_one("baseline_2d_rgb", 42, self.data, self.device, epochs=1, batch_size=8, lr=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            (results / "runs").mkdir()
            (results / "runs" / "baseline_2d_rgb_s42.json").write_text(json.dumps(run))
            summary = aggregate(results, {"epochs": 1})
        model = summary["models"]["baseline_2d_rgb"]
        self.assertAlmostEqual(model["accuracy_mean"], run["test"]["accuracy"])
        self.assertEqual(model["accuracy_std"], 0.0)
        self.assertNotIn("sscnn_full", summary["models"])


if __name__ == "__main__":
    unittest.main()
