#!/usr/bin/env python3
"""Build the report figures from results/metrics.json."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset_multispectral import BAND_INFO, BAND_NAMES, EUROSAT_CLASSES

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "metrics.json"
FIG_DIR = ROOT.parent / "latex" / "fig"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14.4,
    "axes.titlesize": 14.4,
    "axes.labelsize": 14.4,
    "xtick.labelsize": 14.4,
    "ytick.labelsize": 14.4,
    "legend.fontsize": 14.4,
    "legend.title_fontsize": 14.4,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

SHORT = {
    "baseline_2d_rgb": "2D CNN, RGB",
    "standard_2d_13bands": "2D CNN, 13 каналов",
    "full_3d_cnn": "3D CNN",
    "sscnn_no_attention": "SS-CNN без внимания",
    "sscnn_full": "SS-CNN с вниманием",
}
STYLES = {
    "baseline_2d_rgb": ("#555555", "-"),
    "standard_2d_13bands": ("#1f77b4", "-"),
    "full_3d_cnn": ("#8c564b", "-"),
    "sscnn_no_attention": ("#ff7f0e", "--"),
    "sscnn_full": ("#2ca02c", "-"),
}
RESOLUTION_COLORS = {10: "#1f77b4", 20: "#ff7f0e", 60: "#7f7f7f"}
PRESENTATION = {"on": False}
PRESENTATION_FONT = 17


def figsize(height: float, presentation_height: float):
    return (10.0, presentation_height) if PRESENTATION["on"] else (6.7, height)


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_pres" if PRESENTATION["on"] else ""
    fig.savefig(FIG_DIR / f"{name}{suffix}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def fig_spectral_bands() -> None:
    fig, ax = plt.subplots(figsize=figsize(5.6, 4.6), constrained_layout=True)
    ordered = sorted(BAND_NAMES, key=lambda n: BAND_INFO[n]["wavelength"])
    for position, name in enumerate(ordered):
        info = BAND_INFO[name]
        wl, bw, res = info["wavelength"], info["bandwidth"], info["resolution"]
        level = position % 6
        ax.bar(wl, 0.6, width=bw, bottom=level * 1.6, color=RESOLUTION_COLORS[res], edgecolor="black", linewidth=0.6)
        ax.text(wl, level * 1.6 + 0.65, name, ha="center", va="bottom", fontsize=14.4)
    ax.set_xlabel("Центральная длина волны, нм")
    ax.set_yticks([])
    ax.set_ylim(0, 9.2)
    ax.set_xlim(400, 2300)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black") for c in RESOLUTION_COLORS.values()]
    ax.legend(handles, [f"{r} м" for r in RESOLUTION_COLORS], title="Пространственное разрешение", loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=3)
    save(fig, "spectral_bands_profile")


def fig_training_curves(metrics: Dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figsize(4.4, 4.2), constrained_layout=True)
    for name in STYLES:
        model = metrics["models"][name]
        run = next(r for r in model["runs"] if r["seed"] == 42)
        color, style = STYLES[name]
        epochs = np.arange(1, len(run["history"]["val_acc"]) + 1)
        axes[0].plot(epochs, run["history"]["train_loss"], style, color=color, label=SHORT[name])
        axes[1].plot(epochs, np.array(run["history"]["val_acc"]) * 100, style, color=color, label=SHORT[name])
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Потери на обучении")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Точность, %")
    axes[1].set_ylim(80, 100)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "training_curves")


def fig_confusion(metrics: Dict) -> None:
    width, height = (10.0, 5.2) if PRESENTATION["on"] else (6.2, 5.0)
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_under("white")
    ticks = list(range(90, 101, 2))
    for key, name in (("baseline_2d_rgb", "confusion_rgb"), ("sscnn_full", "confusion_sscnn")):
        fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
        run = next(r for r in metrics["models"][key]["runs"] if r["seed"] == 42)
        cm = np.array(run["test"]["confusion"], dtype=float)
        cm = cm / cm.sum(axis=1, keepdims=True) * 100
        image = ax.imshow(cm, cmap=cmap, vmin=90, vmax=100)
        ax.set_xticks(range(10), labels=[str(i + 1) for i in range(10)])
        ax.set_yticks(range(10), labels=[str(i + 1) for i in range(10)])
        ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
        ax.grid(which="minor", color="#b0b0b0", linewidth=0.4)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="both", labelsize=14.4)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        fig.colorbar(image, ax=ax, shrink=0.85, ticks=ticks, label="Доля класса, %")
        save(fig, name)


def fig_attention(metrics: Dict) -> None:
    runs = np.array([r["mean"] for r in metrics["attention_runs"].values()])
    mean, std = runs.mean(axis=0), runs.std(axis=0, ddof=1)
    fig, ax = plt.subplots(figsize=figsize(4.0, 4.0), constrained_layout=True)
    x = np.arange(13)
    colors = [RESOLUTION_COLORS[BAND_INFO[n]["resolution"]] for n in BAND_NAMES]
    ax.bar(x, mean, yerr=std, color=colors, edgecolor="black", linewidth=0.6, capsize=3)
    ax.set_xticks(x, labels=BAND_NAMES, rotation=45, ha="right")
    ax.set_ylabel("Средний вес внимания")
    ax.set_ylim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black") for c in RESOLUTION_COLORS.values()]
    ax.legend(handles, [f"{r} м" for r in RESOLUTION_COLORS], title="Разрешение канала", ncol=3, loc="upper right")
    save(fig, "spectral_attention_weights")


def fig_per_class(metrics: Dict) -> None:
    def class_f1(key: str) -> List[float]:
        runs = metrics["models"][key]["runs"]
        return [np.mean([r["test"]["per_class"][c]["f1"] for r in runs]) * 100 for c in EUROSAT_CLASSES]

    base, full = class_f1("baseline_2d_rgb"), class_f1("sscnn_full")
    fig, ax = plt.subplots(figsize=figsize(4.4, 4.2), constrained_layout=True)
    x = np.arange(10)
    ax.bar(x - 0.2, base, 0.4, color="#9e9e9e", edgecolor="black", linewidth=0.6, label=SHORT["baseline_2d_rgb"])
    ax.bar(x + 0.2, full, 0.4, color="#2ca02c", edgecolor="black", linewidth=0.6, label=SHORT["sscnn_full"])
    ax.set_xticks(x, labels=[str(i + 1) for i in range(10)])
    ax.set_xlabel("Номер класса")
    ax.set_ylabel("F1-мера, %")
    ax.set_ylim(min(base + full) - 3, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    save(fig, "per_class_comparison")


def fig_group_ablation(metrics: Dict) -> None:
    runs = list(metrics["group_ablation_runs"].values())
    groups = [g for g in runs[0] if g != "baseline"]
    drops = np.array([[(r["baseline"] - r[g]) * 100 for g in groups] for r in runs])
    labels = {"visible": "Видимый, B02-B04", "red_edge": "Красный край, B05-B07", "nir": "NIR, B08, B8A",
              "swir": "SWIR, B11, B12", "atmospheric": "Атмосферные, B01, B09, B10"}
    fig, ax = plt.subplots(figsize=(6.7, 4.0), constrained_layout=True)
    ax.barh(range(len(groups)), drops.mean(axis=0), xerr=drops.std(axis=0, ddof=1), color="#9e9e9e",
            edgecolor="black", linewidth=0.6, capsize=3)
    ax.set_yticks(range(len(groups)), labels=[labels[g] for g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("Падение точности, п.п.")
    save(fig, "band_group_ablation")


def main() -> None:
    metrics = json.loads(RESULTS.read_text())
    fig_spectral_bands()
    fig_training_curves(metrics)
    fig_confusion(metrics)
    fig_attention(metrics)
    fig_per_class(metrics)
    fig_group_ablation(metrics)
    PRESENTATION["on"] = True
    plt.rcParams.update({key: PRESENTATION_FONT for key in plt.rcParams if key.endswith("size") and key.startswith(("font", "axes", "xtick", "ytick", "legend"))})
    fig_spectral_bands()
    fig_training_curves(metrics)
    fig_confusion(metrics)
    fig_attention(metrics)
    fig_per_class(metrics)
    print(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
