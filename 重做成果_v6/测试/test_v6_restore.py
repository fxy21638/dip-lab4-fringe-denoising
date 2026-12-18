# -*- coding: utf-8 -*-
"""无训练恢复契约：8bit进/出、保范围、可禁用、同输入可复现。"""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "代码"
sys.path.insert(0, str(CODE))


def test_restore_is_noop_when_both_terms_disabled():
    from v6_restore import restore_u8
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (63, 81), dtype=np.uint8)
    b = restore_u8(a, tv_weight=0.0, resharpen=0.0)
    assert b.dtype == np.uint8 and b.shape == a.shape and np.array_equal(a, b)


def test_restore_default_is_bounded_deterministic_and_changes_image():
    from v6_restore import restore_u8
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    a = np.clip(128 + 80 * np.sin(xx / 3.0 + np.sin(yy / 6.0)), 0, 255).astype(np.uint8)
    b = restore_u8(a)
    c = restore_u8(a)
    assert b.dtype == np.uint8 and b.shape == a.shape
    assert b.min() >= 0 and b.max() <= 255
    assert np.array_equal(b, c)
    assert not np.array_equal(a, b)
    assert float(b.astype(np.float32).std()) > 0
