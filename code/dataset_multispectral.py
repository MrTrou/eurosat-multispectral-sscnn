#!/usr/bin/env python3
"""Loader for the 13-band EuroSAT (Sentinel-2) parquet files and band metadata."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

EUROSAT_CLASSES: List[str] = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

CLASS_NAMES_RU: Dict[str, str] = {
    "AnnualCrop": "Однолетние культуры",
    "Forest": "Лес",
    "HerbaceousVegetation": "Травянистая растительность",
    "Highway": "Автомагистрали",
    "Industrial": "Промышленные здания",
    "Pasture": "Пастбища",
    "PermanentCrop": "Многолетние культуры",
    "Residential": "Жилая застройка",
    "River": "Реки",
    "SeaLake": "Озера и моря",
}

BAND_NAMES: List[str] = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A"
]

BAND_INFO: Dict[str, Dict[str, object]] = {
    "B01": {"wavelength": 443, "bandwidth": 20, "resolution": 60, "name": "Coastal aerosol"},
    "B02": {"wavelength": 490, "bandwidth": 65, "resolution": 10, "name": "Blue"},
    "B03": {"wavelength": 560, "bandwidth": 35, "resolution": 10, "name": "Green"},
    "B04": {"wavelength": 665, "bandwidth": 30, "resolution": 10, "name": "Red"},
    "B05": {"wavelength": 705, "bandwidth": 15, "resolution": 20, "name": "Red Edge 1"},
    "B06": {"wavelength": 740, "bandwidth": 15, "resolution": 20, "name": "Red Edge 2"},
    "B07": {"wavelength": 783, "bandwidth": 20, "resolution": 20, "name": "Red Edge 3"},
    "B08": {"wavelength": 842, "bandwidth": 115, "resolution": 10, "name": "NIR"},
    "B8A": {"wavelength": 865, "bandwidth": 20, "resolution": 20, "name": "Narrow NIR"},
    "B09": {"wavelength": 945, "bandwidth": 20, "resolution": 60, "name": "Water vapour"},
    "B10": {"wavelength": 1375, "bandwidth": 30, "resolution": 60, "name": "SWIR Cirrus"},
    "B11": {"wavelength": 1610, "bandwidth": 90, "resolution": 20, "name": "SWIR 1"},
    "B12": {"wavelength": 2190, "bandwidth": 180, "resolution": 20, "name": "SWIR 2"},
}

BAND_GROUPS: Dict[str, List[int]] = {
    "visible": [1, 2, 3],
    "red_edge": [4, 5, 6],
    "nir": [7, 12],
    "swir": [10, 11],
    "atmospheric": [0, 8, 9],
}

RGB_INDICES: List[int] = [3, 2, 1]
NUM_BANDS: int = 13
NUM_CLASSES: int = 10
IMAGE_SIZE: int = 64
SPLITS: Tuple[str, ...] = ("train", "validation", "test")
DEFAULT_ROOT: Path = Path(os.environ.get("EUROSAT_MSI_ROOT", Path.home() / "datasets" / "eurosat_msi"))


def parquet_to_arrays(parquet_paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Read parquet shards into uint16 images (N, 13, 64, 64) and int64 labels (N,)."""
    import pyarrow.parquet as pq

    images, labels = [], []
    for path in parquet_paths:
        table = pq.read_table(path, columns=["image", "label"])
        flat = table.column("image").combine_chunks().flatten().flatten().flatten().to_numpy()
        images.append(flat.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, NUM_BANDS).transpose(0, 3, 1, 2))
        labels.append(np.asarray(table.column("label").to_numpy(), dtype=np.int64))
    return np.ascontiguousarray(np.concatenate(images)), np.concatenate(labels)


def load_split(split: str, root: Path = DEFAULT_ROOT) -> Tuple[np.ndarray, np.ndarray]:
    """Return one official split, caching the converted arrays as .npy next to the parquet files."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    root = Path(root)
    x_cache, y_cache = root / f"{split}_x.npy", root / f"{split}_y.npy"
    if x_cache.exists() and y_cache.exists():
        return np.load(x_cache), np.load(y_cache)
    shards = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards for split '{split}' in {root / 'data'}")
    x, y = parquet_to_arrays(shards)
    np.save(x_cache, x)
    np.save(y_cache, y)
    return x, y


def band_statistics(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-band mean and standard deviation over all pixels of x with shape (N, 13, H, W)."""
    mean = x.mean(axis=(0, 2, 3), dtype=np.float64)
    std = x.std(axis=(0, 2, 3), dtype=np.float64)
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Z-score each band with statistics computed on the training split."""
    return ((x.astype(np.float32) - mean[None, :, None, None]) / std[None, :, None, None]).astype(np.float32)


def augmentation_flags(n: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Independent coin flips with shape (3, n): horizontal flip, vertical flip, transposition."""
    return (torch.rand(3, n, generator=generator) < 0.5).to(device)


def augment_batch(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """Apply the per-sample flips and transposition selected by flags of shape (3, batch)."""
    flip_w, flip_h, rot = flags
    x = torch.where(flip_w[:, None, None, None], x.flip(-1), x)
    x = torch.where(flip_h[:, None, None, None], x.flip(-2), x)
    return torch.where(rot[:, None, None, None], x.transpose(-1, -2), x)
