#!/usr/bin/env python3
"""Turn results/metrics.json into latex/Generated.tex so that no report number is typed by hand."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from ablation_models import ABLATION_CONFIGS, MAIN_MODELS
from dataset_multispectral import BAND_GROUPS, BAND_NAMES, CLASS_NAMES_RU, DEFAULT_ROOT, EUROSAT_CLASSES, SPLITS

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "results" / "metrics.json"
OUTPUT = ROOT.parent / "latex" / "Generated.tex"

SUFFIX = {
    "baseline_2d_rgb": "Rgb",
    "standard_2d_13bands": "Std",
    "full_3d_cnn": "Cube",
    "sscnn_no_attention": "SsNoAtt",
    "sscnn_full": "SsFull",
    "sscnn_rgb": "SsRgb",
    "sscnn_visnir": "SsVisNir",
    "sscnn_noatm": "SsNoAtm",
    "sscnn_noswir": "SsNoSwir",
}
GROUP_RU = {
    "visible": "Видимый диапазон",
    "red_edge": "Красный край",
    "nir": "Ближний инфракрасный",
    "swir": "Коротковолновый инфракрасный",
    "atmospheric": "Атмосферные каналы",
}
PLUS, MINUS = r"\ensuremath{+}", r"\ensuremath{-}"


def pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}"


def signed(value: float, digits: int = 2) -> str:
    return (PLUS if value >= 0 else MINUS) + f"{abs(value):.{digits}f}"


def sample_std(values: List[float]) -> float:
    return float(np.std(values, ddof=1))


def spaced(number: int) -> str:
    return f"{number:,}".replace(",", "~")


def lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def define(name: str, value: str) -> str:
    assert name.isalpha(), name
    return "\\newcommand{\\%s}{%s\\xspace}" % (name, value)


def top_confusion(confusion: List[List[int]]) -> Dict[str, object]:
    cm = np.array(confusion)
    off = cm - np.diag(np.diag(cm))
    i, j = np.unravel_index(off.argmax(), off.shape)
    return {"true": EUROSAT_CLASSES[i], "pred": EUROSAT_CLASSES[j], "count": int(off[i, j]),
            "share": off[i, j] / cm[i].sum()}


def class_means(model: Dict[str, object], key: str) -> np.ndarray:
    return np.array([[r["test"]["per_class"][c][key] for c in EUROSAT_CLASSES] for r in model["runs"]]).mean(axis=0)


def dataset_macros(root: Path = DEFAULT_ROOT) -> List[str]:
    labels = {split: np.load(root / f"{split}_y.npy") for split in SPLITS}
    counts = {split: np.bincount(y, minlength=10) for split, y in labels.items()}
    total = sum(counts.values())
    rows = [
        f"{i + 1} & {CLASS_NAMES_RU[c]} & {spaced(int(total[i]))} & {spaced(int(counts['train'][i]))} "
        f"& {spaced(int(counts['validation'][i]))} & {spaced(int(counts['test'][i]))} \\\\ \\hline"
        for i, c in enumerate(EUROSAT_CLASSES)
    ]
    train_x = np.load(root / "train_x.npy", mmap_mode="r")
    probes = (("Ten", 9), ("EightA", 12), ("Seven", 6), ("Eight", 7))
    band_means = {name: float(train_x[:, index].mean(dtype=np.float64)) for name, index in probes}
    lines = [define("NumCountAll", spaced(int(total.sum()))),
             "\\newcommand{\\tableClassCountRows}{%\n" + "\n".join(rows) + "}"]
    return lines + [define(f"NumMeanBand{name}", f"{mean:.0f}") for name, mean in band_means.items()]


def build(metrics: Dict[str, object]) -> str:
    models = metrics["models"]
    config = metrics["config"]
    lines = ["\\xspaceaddexceptions{\\%}"] + dataset_macros() + [define("NumCountTrain", spaced(config["split_sizes"]["train"])),
             define("NumCountVal", spaced(config["split_sizes"]["validation"])),
             define("NumCountTest", spaced(config["split_sizes"]["test"])),
             define("NumEpochsTotal", str(config["epochs"])),
             define("NumBatchSize", str(config["batch_size"])),
             define("NumLearnRate", f"{config['lr']:g}"),
             define("NumSeedList", ", ".join(str(s) for s in config["seeds"][:-1]) + f" и {config['seeds'][-1]}"),
             define("NumDevice", "MPS" if config["device"] == "mps" else config["device"].upper())]

    rows, band_rows, total_minutes = [], [], 0.0
    for key, short in SUFFIX.items():
        if key not in models:
            continue
        m = models[key]
        runs = m["runs"]
        minutes = float(np.mean([r["train_seconds"] for r in runs])) / 60
        total_minutes += sum(r["train_seconds"] for r in runs) / 60
        prec = np.mean([r["test"]["macro_precision"] for r in runs])
        rec = np.mean([r["test"]["macro_recall"] for r in runs])
        acc_std = sample_std([r["test"]["accuracy"] for r in runs])
        f1_std = sample_std([r["test"]["macro_f1"] for r in runs])
        lines += [
            define(f"NumParams{short}", spaced(m["parameters"])),
            define(f"NumAcc{short}", pct(m["accuracy_mean"])),
            define(f"NumAccStd{short}", pct(acc_std)),
            define(f"NumFone{short}", pct(m["macro_f1_mean"])),
            define(f"NumFoneStd{short}", pct(f1_std)),
            define(f"NumPrec{short}", pct(prec)),
            define(f"NumRec{short}", pct(rec)),
            define(f"NumBestEpoch{short}", f"{np.mean([r['best_epoch'] for r in runs]):.0f}"),
            define(f"NumTrainMin{short}", f"{minutes:.1f}"),
        ]
        cells = (f"{spaced(m['parameters'])} & {pct(m['accuracy_mean'])} $\\pm$ {pct(acc_std)} "
                 f"& {pct(m['macro_f1_mean'])} $\\pm$ {pct(f1_std)}")
        if key in MAIN_MODELS:
            rows.append(f"{m['display']} & {cells} & {minutes:.1f} \\\\ \\hline")
        if key not in MAIN_MODELS or key == "sscnn_full":
            channels = ABLATION_CONFIGS[key]["channels"]
            band_rows.append((key != "sscnn_full", f"{m['display']} & {channels} & {cells} \\\\ \\hline"))
    lines.append(define("NumTotalTrainHours", f"{total_minutes / 60:.1f}"))
    lines.append("\\newcommand{\\tableModelRows}{%\n" + "\n".join(rows) + "}")
    band_rows.sort(key=lambda item: item[0])
    lines.append("\\newcommand{\\tableBandRows}{%\n" + "\n".join(text for _, text in band_rows) + "}")

    acc = {SUFFIX[k]: models[k]["accuracy_mean"] for k in models}
    for left, right in (("Rgb", "SsFull"), ("Std", "SsFull"), ("Cube", "SsFull"), ("SsNoAtt", "SsFull"),
                        ("Rgb", "Std"), ("Std", "SsNoAtt"), ("Rgb", "SsRgb"), ("SsRgb", "SsFull"),
                        ("SsVisNir", "SsFull"), ("SsFull", "SsNoAtm"), ("SsFull", "SsNoSwir"),
                        ("SsRgb", "SsVisNir")):
        if left in acc and right in acc:
            lines.append(define(f"NumDelta{left}{right}", signed(round(acc[right] * 100, 2) - round(acc[left] * 100, 2))))

    forest = metrics["random_forest"]
    lines += [define("NumRfAccRgb", pct(forest["rgb"]["accuracy"])), define("NumRfAccAll", pct(forest["all_bands"]["accuracy"])),
              define("NumRfFoneRgb", pct(forest["rgb"]["macro_f1"])), define("NumRfFoneAll", pct(forest["all_bands"]["macro_f1"])),
              define("NumRfDelta", signed((forest["all_bands"]["accuracy"] - forest["rgb"]["accuracy"]) * 100))]

    for key, short in (("baseline_2d_rgb", "Rgb"), ("sscnn_full", "SsFull")):
        run = next(r for r in models[key]["runs"] if r["seed"] == 42)
        top = top_confusion(run["test"]["confusion"])
        lines += [define(f"NumConf{short}True", lower_first(CLASS_NAMES_RU[top["true"]])),
                  define(f"NumConf{short}Pred", lower_first(CLASS_NAMES_RU[top["pred"]])),
                  define(f"NumConf{short}Count", str(top["count"])),
                  define(f"NumConf{short}Share", pct(top["share"], 1))]

    f1_rgb, f1_full = class_means(models["baseline_2d_rgb"], "f1"), class_means(models["sscnn_full"], "f1")
    pr_full, rc_full = class_means(models["sscnn_full"], "precision"), class_means(models["sscnn_full"], "recall")
    gains = f1_full - f1_rgb
    best, worst, gain, least = int(f1_full.argmax()), int(f1_full.argmin()), int(gains.argmax()), int(gains.argmin())
    lines += [define("NumBestClass", lower_first(CLASS_NAMES_RU[EUROSAT_CLASSES[best]])), define("NumBestClassF", pct(f1_full[best])),
              define("NumWorstClass", lower_first(CLASS_NAMES_RU[EUROSAT_CLASSES[worst]])), define("NumWorstClassF", pct(f1_full[worst])),
              define("NumGainClass", lower_first(CLASS_NAMES_RU[EUROSAT_CLASSES[gain]])),
              define("NumGainClassF", pct(f1_full[gain] - f1_rgb[gain])),
              define("NumGainClassFrom", pct(f1_rgb[gain])), define("NumGainClassTo", pct(f1_full[gain])),
              define("NumClassGainCount", str(int((gains > 0).sum()))),
              define("NumMinGainClass", lower_first(CLASS_NAMES_RU[EUROSAT_CLASSES[least]])),
              define("NumMinGainF", signed(gains[least] * 100))]
    class_rows = [
        f"{i + 1} & {CLASS_NAMES_RU[c]} & {pct(f1_rgb[i])} & {pct(pr_full[i])} & {pct(rc_full[i])} & {pct(f1_full[i])} "
        f"& {signed((f1_full[i] - f1_rgb[i]) * 100)} \\\\ \\hline" for i, c in enumerate(EUROSAT_CLASSES)
    ]
    lines.append("\\newcommand{\\tableClassRows}{%\n" + "\n".join(class_rows) + "}")

    attention = np.array([r["mean"] for r in metrics["attention_runs"].values()]).mean(axis=0)
    order = attention.argsort()[::-1]
    for rank, name in enumerate(("One", "Two", "Three")):
        lines += [define(f"NumAttnTop{name}", BAND_NAMES[order[rank]]), define(f"NumAttnTop{name}Val", f"{attention[order[rank]]:.2f}")]
    lines += [define("NumAttnMinBand", BAND_NAMES[order[-1]]), define("NumAttnMinVal", f"{attention[order[-1]]:.2f}"),
              define("NumAttnSpread", f"{attention.max() - attention.min():.2f}")]

    ablation = list(metrics["group_ablation_runs"].values())
    base = np.mean([r["baseline"] for r in ablation])
    lines.append(define("NumGroupBase", pct(base)))
    group_rows, drops = [], {}
    for group, indices in BAND_GROUPS.items():
        accuracy = np.mean([r[group] for r in ablation])
        drops[group] = (base - accuracy) * 100
        names = ", ".join(BAND_NAMES[i] for i in sorted(indices))
        group_rows.append(f"{GROUP_RU[group]} & {names} & {pct(accuracy)} & {drops[group]:.2f} \\\\ \\hline")
    worst_group, second_group = sorted(drops, key=drops.get, reverse=True)[:2]
    spread = max(sample_std([(r["baseline"] - r[g]) * 100 for r in ablation]) for g in (worst_group, second_group))
    lines += [define("NumGroupWorst", lower_first(GROUP_RU[worst_group])), define("NumGroupWorstDrop", f"{drops[worst_group]:.2f}"),
              define("NumGroupSecond", lower_first(GROUP_RU[second_group])), define("NumGroupSecondDrop", f"{drops[second_group]:.2f}"),
              define("NumGroupGap", f"{drops[worst_group] - drops[second_group]:.2f}"), define("NumGroupSpread", f"{spread:.2f}")]
    lines.append("\\newcommand{\\tableGroupRows}{%\n" + "\n".join(group_rows) + "}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT.write_text(build(json.loads(METRICS.read_text())), encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
