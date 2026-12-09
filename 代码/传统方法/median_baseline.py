# -*- coding: utf-8 -*-
"""基线 0：中值滤波。用于复刻和对照老师的处理效果。"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import median_filter


def median_denoise(img: np.ndarray, k: int = 11) -> np.ndarray:
    return median_filter(img.astype(np.float64), size=int(k) | 1)
