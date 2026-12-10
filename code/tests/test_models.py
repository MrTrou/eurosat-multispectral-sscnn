import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation_models import ABLATION_CONFIGS, MaxPool3dEven, SingleChannelConv3d, get_model
from dataset_multispectral import RGB_INDICES
from model_spectral_spatial import SpectralSpatialCNN


class ModelShapeTest(unittest.TestCase):
    def test_all_models_return_ten_logits_for_thirteen_bands(self):
        x = torch.randn(3, 13, 64, 64)
        for name in ABLATION_CONFIGS:
            with self.subTest(model=name):
                model = get_model(name).eval()
                self.assertEqual(tuple(model(x).shape), (3, 10))

    def test_gradients_reach_first_layer_of_every_model(self):
        x = torch.randn(4, 13, 64, 64)
        y = torch.tensor([0, 1, 2, 3])
        for name in ABLATION_CONFIGS:
            with self.subTest(model=name):
                model = get_model(name).train()
                nn.functional.cross_entropy(model(x), y).backward()
                first = next(p for p in model.parameters() if p.dim() > 1)
                self.assertGreater(first.grad.abs().sum().item(), 0)

    def test_rgb_baseline_reads_red_green_blue_bands(self):
        model = get_model("baseline_2d_rgb").eval()
        x = torch.randn(2, 13, 64, 64)
        self.assertTrue(torch.allclose(model(x), model(x[:, RGB_INDICES]), atol=1e-6))
        x_changed = x.clone()
        x_changed[:, 0] += 10
        self.assertTrue(torch.allclose(model(x), model(x_changed), atol=1e-6))


class BandSubsetTest(unittest.TestCase):
    def test_subset_models_ignore_unselected_bands_and_count_inputs(self):
        x = torch.randn(2, 13, 64, 64)
        for name, spec in ABLATION_CONFIGS.items():
            if "bands" not in spec:
                continue
            with self.subTest(model=name):
                model = get_model(name).eval()
                self.assertEqual(model.net.in_bands, spec["channels"])
                unused = [b for b in range(13) if b not in spec["bands"]][0]
                changed = x.clone()
                changed[:, unused] += 5
                self.assertTrue(torch.allclose(model(x), model(changed), atol=1e-6))


class AttentionTest(unittest.TestCase):
    def test_attention_weights_are_probabilities_per_band(self):
        weights = SpectralSpatialCNN().eval().extract_attention_weights(torch.randn(5, 13, 64, 64))
        self.assertEqual(tuple(weights.shape), (5, 13))
        self.assertTrue(((weights > 0) & (weights < 1)).all())


class Mps3dEquivalenceTest(unittest.TestCase):
    def test_pooling_matches_torch_max_pool3d(self):
        y = torch.randn(2, 4, 13, 32, 32)
        self.assertTrue(torch.equal(MaxPool3dEven()(y), nn.MaxPool3d(2, 2)(y)))

    def test_single_channel_conv_matches_conv3d(self):
        x = torch.randn(2, 1, 13, 32, 32)
        reference = nn.Conv3d(1, 8, 3, stride=(1, 2, 2), padding=1, bias=False)
        mine = SingleChannelConv3d(8, 2)
        with torch.no_grad():
            mine.weight.copy_(reference.weight[:, 0])
        self.assertTrue(torch.allclose(reference(x), mine(x), atol=1e-6))

    def test_unknown_model_name_is_rejected(self):
        with self.assertRaises(ValueError):
            get_model("resnet")


if __name__ == "__main__":
    unittest.main()
