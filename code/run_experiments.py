#!/usr/bin/env python3
"""Train the compared models on EuroSAT_MS, run the extra analyses and write results/metrics.json."""

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ablation_models import ABLATION_CONFIGS, get_model
from dataset_multispectral import (
    BAND_GROUPS,
    BAND_NAMES,
    EUROSAT_CLASSES,
    NUM_CLASSES,
    RGB_INDICES,
    SPLITS,
    augment_batch,
    augmentation_flags,
    band_statistics,
    load_split,
    normalize,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEEDS = (42, 43, 44)
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 0.01
FOREST_TREES = 300
EVAL_BATCH = 512


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    labels = list(range(NUM_CLASSES))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(EUROSAT_CLASSES)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def predict(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + EVAL_BATCH].to(device)).cpu() for i in range(0, len(x), EVAL_BATCH)])


def evaluate(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> Tuple[float, float, np.ndarray]:
    logits = predict(model, x, device)
    loss = float(F.cross_entropy(logits, y.cpu()))
    predicted = logits.argmax(dim=1).numpy()
    return loss, float((predicted == y.cpu().numpy()).mean()), predicted


def train_one(name: str, seed: int, data: Dict[str, Tuple[torch.Tensor, torch.Tensor]], device: torch.device,
              epochs: int = EPOCHS, batch_size: int = BATCH_SIZE, lr: float = LEARNING_RATE):
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = get_model(name).to(device)
    x_train, y_train = data["train"]
    x_val, y_val = data["validation"]
    x_test, y_test = data["test"]
    n = len(x_train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * math.ceil(n / batch_size))
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": [], "seconds": []}
    best_acc, best_epoch, best_state = -1.0, 0, None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=generator)
        flags = augmentation_flags(n, generator, device)
        total = 0.0
        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            batch = augment_batch(x_train[index].to(device), flags[:, index.to(device)])
            loss = F.cross_entropy(model(batch), y_train[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(index)
        val_loss, val_acc, _ = evaluate(model, x_val, y_val, device)
        history["train_loss"].append(total / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["seconds"].append(time.perf_counter() - started)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    _, _, predicted = evaluate(model, x_test, y_test, device)
    run = {
        "model": name,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "train_seconds": history["seconds"][-1],
        "history": history,
        "test": classification_report(y_test.cpu().numpy(), predicted),
    }
    return run, model


def attention_analysis(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, object]:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        weights = torch.cat([model.extract_attention_weights(x[i:i + EVAL_BATCH].to(device)).cpu()
                             for i in range(0, len(x), EVAL_BATCH)]).numpy()
    labels = y.cpu().numpy()
    return {
        "mean": weights.mean(axis=0).tolist(),
        "per_class": {name: weights[labels == i].mean(axis=0).tolist() for i, name in enumerate(EUROSAT_CLASSES)},
    }


def band_group_ablation(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    device = next(model.parameters()).device
    labels = y.cpu().numpy()

    def accuracy(batch: torch.Tensor) -> float:
        return float((predict(model, batch, device).argmax(dim=1).numpy() == labels).mean())

    result = {"baseline": accuracy(x)}
    for group, indices in BAND_GROUPS.items():
        masked = x.clone()
        masked[:, indices] = 0.0
        result[group] = accuracy(masked)
    return result


def forest_features(x: np.ndarray, bands: List[int]) -> np.ndarray:
    sub = x[:, bands]
    return np.concatenate([sub.mean(axis=(2, 3)), sub.std(axis=(2, 3))], axis=1)


def random_forest_report(train: Tuple[np.ndarray, np.ndarray], test: Tuple[np.ndarray, np.ndarray], seed: int = SEEDS[0]):
    report = {}
    for key, bands in (("rgb", RGB_INDICES), ("all_bands", list(range(len(BAND_NAMES))))):
        forest = RandomForestClassifier(n_estimators=FOREST_TREES, random_state=seed, n_jobs=-1)
        forest.fit(forest_features(train[0], bands), train[1])
        full = classification_report(test[1], forest.predict(forest_features(test[0], bands)))
        report[key] = {"accuracy": full["accuracy"], "macro_f1": full["macro_f1"]}
    return report


def sample_std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def aggregate(results_dir: Path, config: Dict[str, object]) -> Dict[str, object]:
    runs_by_model: Dict[str, List[Dict[str, object]]] = {}
    for path in sorted((results_dir / "runs").glob("*.json")):
        run = json.loads(path.read_text())
        runs_by_model.setdefault(run["model"], []).append(run)
    models = {}
    for name, spec in ABLATION_CONFIGS.items():
        if name not in runs_by_model:
            continue
        runs = sorted(runs_by_model[name], key=lambda r: r["seed"])
        accuracy = np.array([r["test"]["accuracy"] for r in runs])
        f1 = np.array([r["test"]["macro_f1"] for r in runs])
        models[name] = {
            "display": spec["name"],
            "parameters": runs[0]["parameters"],
            "runs": runs,
            "accuracy_mean": float(accuracy.mean()),
            "accuracy_std": sample_std(accuracy),
            "macro_f1_mean": float(f1.mean()),
            "macro_f1_std": sample_std(f1),
        }
    summary = {"config": config, "models": models}
    extras = results_dir / "extras.json"
    if extras.exists():
        summary.update(json.loads(extras.read_text()))
    return summary


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data() -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    raw = {split: load_split(split) for split in SPLITS}
    mean, std = band_statistics(raw["train"][0])
    return {split: (torch.from_numpy(normalize(x, mean, std)), torch.from_numpy(y)) for split, (x, y) in raw.items()}


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False))


def log_line(message: str) -> None:
    print(message)
    with open(RESULTS / "train.log", "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--models", nargs="+", default=list(ABLATION_CONFIGS))
    args = parser.parse_args()

    device = pick_device()
    data = load_data()
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "weights").mkdir(exist_ok=True)
    extras_path = RESULTS / "extras.json"
    extras = json.loads(extras_path.read_text()) if extras_path.exists() else {"attention_runs": {}, "group_ablation_runs": {}}
    for name in args.models:
        for seed in args.seeds:
            run_path = RESULTS / "runs" / f"{name}_s{seed}.json"
            if run_path.exists():
                continue
            run, model = train_one(name, seed, data, device, epochs=args.epochs)
            write_json(run_path, run)
            if name == "sscnn_full":
                torch.save(model.state_dict(), RESULTS / "weights" / f"sscnn_full_s{seed}.pt")
                extras["attention_runs"][str(seed)] = attention_analysis(model, *data["test"])
                extras["group_ablation_runs"][str(seed)] = band_group_ablation(model, *data["test"])
                write_json(extras_path, extras)
            log_line(f"{name} seed {seed}: test accuracy {run['test']['accuracy']:.4f}, {run['train_seconds']:.0f} s")
    if "random_forest" not in extras:
        extras["random_forest"] = random_forest_report(
            (data["train"][0].numpy(), data["train"][1].numpy()), (data["test"][0].numpy(), data["test"][1].numpy()))
        write_json(extras_path, extras)
    config = {
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "lr": LEARNING_RATE,
        "seeds": args.seeds,
        "device": device.type,
        "torch": torch.__version__.split("+")[0],
        "split_sizes": {split: len(data[split][1]) for split in SPLITS},
        "band_names": BAND_NAMES,
    }
    write_json(RESULTS / "metrics.json", aggregate(RESULTS, config))


if __name__ == "__main__":
    main()
