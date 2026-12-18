# -*- coding: utf-8 -*-
"""残差 DnCNN 契约：输入减残差、兼容同学 v7 权重键名、全图 TTA 等变。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "代码"
sys.path.insert(0, str(CODE))


def test_dncnn_is_identity_when_tail_is_zero_and_has_trainable_gradients():
    from v6_dncnn import ResidualDnCNN
    torch.manual_seed(0)
    m = ResidualDnCNN(ch=8, blocks=2)
    torch.nn.init.zeros_(m.tail.weight)
    torch.nn.init.zeros_(m.tail.bias)
    x = torch.rand(2, 1, 48, 48)
    y = m(x)
    assert torch.allclose(y, x, atol=1e-5)
    torch.nn.init.normal_(m.tail.weight, std=0.05)
    x2 = x.clone().requires_grad_(True)
    m.eval()
    y2 = m(x2)
    assert y2.shape == x.shape and not torch.allclose(y2, x)
    y2.mean().backward()
    assert x2.grad is not None and float(x2.grad.abs().mean()) > 0


def test_dncnn_state_keys_match_classmate_v7_and_load_if_available():
    from v6_dncnn import ResidualDnCNN
    m = ResidualDnCNN()
    expected = {
        "head.0.weight", "head.0.bias", "tail.weight", "tail.bias",
        "body.0.conv1.weight", "body.0.bn1.weight", "body.4.conv2.bias",
    }
    assert expected <= set(m.state_dict())
    ckpt = Path(r"D:\02-资料\作业4\denoise_project\denoise_cnn_v7.pth")
    if ckpt.exists():
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)


def test_classmate_style_d4_average_bounds_and_symmetry():
    from v6_dncnn import ResidualDnCNN
    from v6_dncnn import tta_average
    torch.manual_seed(3)
    m = ResidualDnCNN(ch=8, blocks=1).eval()
    x = torch.rand(1, 1, 48, 48)
    with torch.no_grad():
        a = tta_average(m, x)
        b = tta_average(m, torch.flip(x, dims=[-2])).flip(dims=[-2])
    assert a.shape == x.shape and torch.isfinite(a).all()
    assert torch.allclose(a, b, atol=1e-5, rtol=0)
