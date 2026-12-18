# -*- coding: utf-8 -*-
"""滑窗推理契约：原尺寸复原、无缝覆盖、概率值域。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "代码"
sys.path.insert(0, str(CODE))


class Identity(torch.nn.Module):
    def forward(self, x):
        return x


def test_tiled_identity_recovers_input_without_seams():
    from v6_infer import tile_infer
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(137, 203)).astype(np.float32)
    y = tile_infer(Identity(), x, tile=64, overlap=16, tta=False)
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.allclose(y, x, atol=2e-5)


def test_tiled_model_output_has_original_shape_and_probability_range():
    from v6_model import FringeUNet
    from v6_infer import tile_infer
    torch.manual_seed(0)
    m = FringeUNet(1, 8).eval()
    x = np.random.default_rng(1).uniform(-1, 1, (70, 81)).astype(np.float32)
    y = tile_infer(m, x, tile=64, overlap=16, tta=False)
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1


def test_tiled_tta_has_same_shape_and_bounds():
    from v6_model import FringeUNet
    from v6_infer import tile_infer
    torch.manual_seed(2)
    m = FringeUNet(1, 8).eval()
    x = np.random.default_rng(3).uniform(-1, 1, (65, 65)).astype(np.float32)
    y = tile_infer(m, x, tile=64, overlap=16, tta=True)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_invalid_tiling_arguments_fail_fast():
    from v6_infer import tile_infer
    with pytest.raises(ValueError):
        tile_infer(Identity(), np.zeros((64, 64), np.float32), tile=32, overlap=32)
