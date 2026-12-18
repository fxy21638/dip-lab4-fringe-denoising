# -*- coding: utf-8 -*-
"""批量滑窗与逐块滑窗是同一数学变换，并保留无接缝身份重建。"""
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


def test_batched_tiled_identity_exact_on_non_square():
    from v6_infer import tile_infer_batched
    x = np.random.default_rng(0).uniform(0, 1, (101, 137)).astype(np.float32)
    y = tile_infer_batched(Identity(), x, tile=48, overlap=16, tta=True, batch=3)
    assert y.shape == x.shape and np.allclose(y, x, atol=2e-5)


def test_batched_tile_matches_sequential_tile_for_model_without_tta():
    from v6_infer import tile_infer, tile_infer_batched
    from v6_dncnn import ResidualDnCNN
    torch.manual_seed(4)
    m = ResidualDnCNN(ch=8, blocks=1).eval()
    x = np.random.default_rng(5).uniform(0, 1, (80, 93)).astype(np.float32)
    a = tile_infer(m, x, tile=48, overlap=16, tta=False)
    b = tile_infer_batched(m, x, tile=48, overlap=16, tta=False, batch=5)
    assert np.allclose(a, b, atol=2e-5)


def test_batched_tile_matches_sequential_tile_with_d4_tta():
    from v6_infer import tile_infer, tile_infer_batched
    from v6_dncnn import ResidualDnCNN
    torch.manual_seed(6)
    m = ResidualDnCNN(ch=8, blocks=1).eval()
    x = np.random.default_rng(7).uniform(0, 1, (65, 71)).astype(np.float32)
    a = tile_infer(m, x, tile=48, overlap=16, tta=True)
    b = tile_infer_batched(m, x, tile=48, overlap=16, tta=True, batch=7)
    assert np.allclose(a, b, atol=3e-5)


def test_d4_tta_calls_eight_distinct_transforms_once_per_tile():
    from v6_infer import tile_infer_batched

    class Counting(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.calls = 0
        def forward(self, x):
            self.calls += 1
            return x

    m = Counting()
    x = np.random.default_rng(11).uniform(0, 1, (32, 32)).astype(np.float32)
    y = tile_infer_batched(m, x, tile=32, overlap=8, tta=True, batch=3)
    assert m.calls == 8 and np.allclose(y, x, atol=2e-5)
    m2 = Counting()
    y2 = tile_infer_batched(m2, x, tile=32, overlap=8, tta=False, batch=3,
                            transforms=[(0, False), (0, True), (1, False), (2, False), (3, False)])
    assert m2.calls == 5 and np.allclose(y2, x, atol=2e-5)


def test_invalid_batch_size_rejected():
    from v6_infer import tile_infer_batched
    with pytest.raises(ValueError):
        tile_infer_batched(Identity(), np.zeros((32, 32), np.float32), batch=0)
