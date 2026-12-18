# -*- coding: utf-8 -*-
"""相位域新模型契约：单位圆周表示、可逆还原、梯度、D4/TTA、字节级8bit范围。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "重做成果_v7" / "代码"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(ROOT / "重做成果_v6" / "代码"))


def test_target_vector_and_uint8_roundtrip():
    from phase_ops import target_vec, vec_to_u8
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (32, 47), dtype=np.uint8)
    v = target_vec(a)
    assert v.shape == (2, 32, 47) and v.dtype == torch.float32
    assert torch.allclose(torch.sqrt((v * v).sum(0)), torch.ones(32, 47), atol=1e-5)
    b = vec_to_u8(v)
    assert b.dtype == np.uint8 and b.shape == a.shape
    # 0 与 255 在单位圆上都是相位0，不可区分；包裹输出取[0,255)的0表示。
    assert np.array_equal(a % 255, b), (a[0, :8], b[0, :8])


def test_phase_model_outputs_unit_vector_and_gradients():
    from phase_model import ResidualPhaseDnCNN
    torch.manual_seed(1)
    m = ResidualPhaseDnCNN(ch=8, blocks=2).eval()
    x = torch.rand(2, 1, 48, 48, requires_grad=True)
    y = m(x)
    assert y.shape == (2, 2, 48, 48) and torch.isfinite(y).all()
    norm = torch.sqrt((y * y).sum(1))
    assert torch.allclose(norm, torch.ones_like(norm), atol=1e-5)
    loss = y[:, 0].mean() + 0.3 * y[:, 1].mean()
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().mean()) > 0


def test_circular_loss_zero_when_equal_and_max_when_antipodal():
    from phase_ops import target_vec, circular_chord_loss
    t = torch.randint(0, 256, (2, 48, 48)).float() / 255.0
    v = target_vec(t)
    assert float(circular_chord_loss(v, v)) < 1e-6
    assert float(circular_chord_loss(-v, v)) > 3.9


def test_backbone_state_dict_loads_from_v7_weights():
    from phase_model import ResidualPhaseDnCNN
    ck = ROOT / "重做成果_v6" / "模型" / "classmate_v7_init.pth"
    m = ResidualPhaseDnCNN()
    missing = m.load_backbone_from_v7(ck) if hasattr(m, "load_backbone_from_v7") else None
    assert missing is not None
    assert not any(k.startswith("tail") for k in missing)


def test_phase_tiled_inference_shape_and_identity():
    from phase_infer import tile_predict_phase

    class Identity(torch.nn.Module):
        def forward(self, x):
            # 输入为1通道概率, 返回 unit circle (cos,sin)
            c = torch.cos(2 * np.pi * x[:, :1]); s = torch.sin(2 * np.pi * x[:, :1])
            return torch.cat([c, s], 1)

    x = np.random.default_rng(2).uniform(0, 1, (73, 91)).astype(np.float32)
    p = tile_predict_phase(Identity(), x, tile=48, overlap=16, tta=False)
    assert p.shape == (2, 73, 91) and np.isfinite(p).all()
    from phase_ops import vec_to_u8
    a = vec_to_u8(torch.from_numpy(p))
    expected = np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
    assert np.array_equal(a, expected)
