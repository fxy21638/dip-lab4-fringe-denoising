# -*- coding: utf-8 -*-
"""量化评价契约：同图最优、模糊/错位要受罚。"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

CODE = Path(__file__).resolve().parents[1] / "代码"
sys.path.insert(0, str(CODE))


def _sample():
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float32)
    a = 128 + 55 * np.cos(2 * np.pi * np.sqrt((xx - 96) ** 2 + (yy - 96) ** 2) / 11.0)
    return a.astype(np.float32)


def test_identical_image_scores_are_optimal():
    from v6_eval import image_metrics
    a = _sample()
    m = image_metrics(a, a)
    assert np.isinf(m["psnr"])
    assert abs(m["ssim"] - 1.0) < 1e-8
    assert abs(m["gradient_cosine"] - 1.0) < 1e-6
    assert abs(m["gradient_ratio"] - 1.0) < 1e-5


def test_blur_is_penalized_by_structure_and_edge_metrics():
    from v6_eval import image_metrics
    a = _sample()
    blur = gaussian_filter(a, 3.0)
    good = image_metrics(a, a)
    bad = image_metrics(blur, a)
    assert bad["psnr"] < good["psnr"]
    assert bad["ssim"] < good["ssim"] - 0.05
    assert bad["gradient_cosine"] < good["gradient_cosine"] - 0.01
    assert bad["gradient_ratio"] < 0.5


def test_shifted_fringes_are_counted_as_wrong_structure():
    from v6_eval import image_metrics
    a = _sample()
    shifted = np.roll(a, 5, axis=1)
    bad = image_metrics(shifted, a)
    assert bad["psnr"] < 25
    assert bad["ssim"] < 0.8
    assert bad["gradient_cosine"] < 0.98
