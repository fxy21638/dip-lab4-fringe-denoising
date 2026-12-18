# -*- coding: utf-8 -*-
"""v6 行为契约测试：先于实现编写，最初必须因缺少实现而失败。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "代码"
sys.path.insert(0, str(CODE))


def test_real_pairs_are_unambiguous_and_same_shape():
    from v6_data import PAIRS, load_pair
    assert list(PAIRS) == ["01", "3", "ideal00", "ideal01", "ideal02", "ideal03", "ideal04", "ideal05"]
    for pid in PAIRS:
        inp, tgt = load_pair(pid)
        assert inp.shape == tgt.shape
        assert inp.dtype == np.uint8 and tgt.dtype == np.uint8
        assert inp.shape in [(1200, 1920), (1236, 1624)]
        assert not np.array_equal(inp, tgt), f"{pid} 输入不应等于目标"
        assert np.array_equal(inp, tgt[::-1, ::-1]) is False
        # 标签方向核验：目标比输入平滑，不能反成“含噪标签”
        from scipy.ndimage import gaussian_filter
        hf_in = float((inp.astype(np.float32) - gaussian_filter(inp.astype(np.float32), 1.0)).std())
        hf_t = float((tgt.astype(np.float32) - gaussian_filter(tgt.astype(np.float32), 1.0)).std())
        assert hf_t < hf_in * 0.6, (pid, hf_in, hf_t)


def test_normalization_roundtrip_and_valid_range():
    from v6_data import to_model_input, from_model_output
    a = np.array([[0, 1, 127, 254, 255]], dtype=np.uint8)
    x = to_model_input(a)
    assert x.dtype == np.float32 and x.shape == a.shape
    assert -1.00001 <= float(x.min()) and float(x.max()) <= 1.00001
    back = from_model_output(x)
    assert back.dtype == np.uint8 and np.array_equal(back, a)


def test_matched_noise_keeps_range_and_changes_data():
    from v6_data import matched_degrade
    rng = np.random.default_rng(42)
    clean = np.linspace(40, 180, 128 * 128, dtype=np.float32).reshape(128, 128)
    for mode in ("white", "corr"):
        noisy = matched_degrade(clean, rng, mode=mode)
        assert noisy.shape == clean.shape and noisy.dtype == np.float32
        assert float(noisy.min()) >= 0 and float(noisy.max()) <= 255
        assert float(noisy.std()) > 15
        assert not np.array_equal(noisy, clean)
    # 同 seed 可复现
    assert np.array_equal(matched_degrade(clean, np.random.default_rng(7), "white"),
                          matched_degrade(clean, np.random.default_rng(7), "white"))


def test_model_output_shape_range_and_gradients():
    from v6_model import FringeUNet
    torch.manual_seed(0)
    model = FringeUNet(in_ch=1, base=8).eval()
    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 1, 64, 64)
    yd = y.detach()
    assert torch.isfinite(yd).all() and float(yd.min()) >= 0 and float(yd.max()) <= 1
    y.mean().backward()
    assert x.grad is not None and float(x.grad.abs().mean()) > 0
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_loss_is_zero_on_identical_and_penalizes_blur():
    from v6_model import ssim_loss, gradient_loss, charbonnier_loss
    t = torch.linspace(0, 1, 64 * 64).reshape(1, 1, 64, 64)
    # Charbonnier 在 eps=1e-6 时的零误差基线是 sqrt(eps)=1e-3
    assert float(charbonnier_loss(t, t)) < 1.01e-3
    assert float(ssim_loss(t, t)) < 1e-5
    assert float(gradient_loss(t, t)) < 1e-6
    blur = torch.nn.functional.avg_pool2d(t, 9, stride=1, padding=4)
    assert float(ssim_loss(blur, t)) > float(ssim_loss(t, t))
    assert float(gradient_loss(blur, t)) > float(gradient_loss(t, t))


def test_tta_is_symmetric_and_bounded():
    from v6_model import FringeUNet, tta_predict
    torch.manual_seed(1)
    m = FringeUNet(in_ch=1, base=8).eval()
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        a = tta_predict(m, x)
        b = tta_predict(m, torch.flip(x, dims=[-1])).flip(dims=[-1])
    assert a.shape == x.shape and torch.isfinite(a).all()
    assert float(a.min()) >= 0 and float(a.max()) <= 1
    assert torch.allclose(a, b, atol=2e-6, rtol=0)
