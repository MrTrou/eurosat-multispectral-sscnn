import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_multispectral import (
    BAND_GROUPS,
    BAND_INFO,
    BAND_NAMES,
    CLASS_NAMES_RU,
    EUROSAT_CLASSES,
    augment_batch,
    augmentation_flags,
    band_statistics,
    load_split,
    normalize,
    parquet_to_arrays,
)


def write_shard(path: Path, images_hwc: np.ndarray, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_type = pa.list_(pa.list_(pa.list_(pa.uint16())))
    table = pa.table({
        "image": pa.array(images_hwc.tolist(), type=image_type),
        "label": labels.tolist(),
        "filename": ["x.tif"] * len(labels),
    })
    pq.write_table(table, path)


class BandMetadataTest(unittest.TestCase):
    def test_band_groups_cover_every_band_once(self):
        indices = sorted(i for group in BAND_GROUPS.values() for i in group)
        self.assertEqual(indices, list(range(13)))

    def test_band_info_and_classes_are_consistent(self):
        self.assertEqual(set(BAND_NAMES), set(BAND_INFO))
        self.assertEqual(len(BAND_NAMES), 13)
        self.assertEqual(set(EUROSAT_CLASSES), set(CLASS_NAMES_RU))

    def test_cirrus_band_sits_at_index_nine(self):
        self.assertEqual(BAND_NAMES[9], "B10")
        self.assertEqual(BAND_NAMES[12], "B8A")


class ParquetLoaderTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.hwc = rng.randint(0, 20000, size=(6, 64, 64, 13)).astype(np.uint16)
        self.labels = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)

    def test_shards_are_concatenated_and_transposed_to_channels_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a.parquet", Path(tmp) / "b.parquet"
            write_shard(first, self.hwc[:4], self.labels[:4])
            write_shard(second, self.hwc[4:], self.labels[4:])
            x, y = parquet_to_arrays([first, second])
        self.assertEqual(x.shape, (6, 13, 64, 64))
        self.assertEqual(x.dtype, np.uint16)
        np.testing.assert_array_equal(x, self.hwc.transpose(0, 3, 1, 2))
        np.testing.assert_array_equal(y, self.labels)

    def test_load_split_writes_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_shard(root / "data" / "test-00000-of-00001.parquet", self.hwc, self.labels)
            x1, y1 = load_split("test", root)
            self.assertTrue((root / "test_x.npy").exists())
            for shard in (root / "data").glob("*.parquet"):
                shard.unlink()
            x2, y2 = load_split("test", root)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)

    def test_unknown_split_and_missing_files_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_split("holdout", Path(tmp))
            with self.assertRaises(FileNotFoundError):
                load_split("train", Path(tmp))


class NormalizationTest(unittest.TestCase):
    def test_normalized_bands_have_zero_mean_and_unit_std(self):
        rng = np.random.RandomState(1)
        x = (rng.rand(8, 13, 16, 16) * 5000 + np.arange(13)[None, :, None, None] * 300).astype(np.uint16)
        mean, std = band_statistics(x)
        z = normalize(x, mean, std)
        np.testing.assert_allclose(z.mean(axis=(0, 2, 3)), 0, atol=1e-3)
        np.testing.assert_allclose(z.std(axis=(0, 2, 3)), 1, atol=1e-3)

    def test_constant_band_gets_nonzero_std(self):
        x = np.zeros((2, 13, 4, 4), dtype=np.uint16)
        _, std = band_statistics(x)
        self.assertTrue((std > 0).all())


class AugmentationTest(unittest.TestCase):
    def test_every_sample_keeps_its_values(self):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(32, 13, 8, 8)
        y = augment_batch(x, augmentation_flags(32, generator, torch.device("cpu")))
        self.assertEqual(y.shape, x.shape)
        for i in range(32):
            np.testing.assert_allclose(np.sort(x[i].flatten().numpy()), np.sort(y[i].flatten().numpy()))

    def test_different_samples_receive_different_transforms(self):
        generator = torch.Generator().manual_seed(0)
        x = torch.arange(16.0).reshape(1, 1, 4, 4).repeat(64, 13, 1, 1)
        y = augment_batch(x, augmentation_flags(64, generator, torch.device("cpu")))
        distinct = {tuple(y[i, 0].flatten().tolist()) for i in range(64)}
        self.assertGreater(len(distinct), 2)


if __name__ == "__main__":
    unittest.main()
