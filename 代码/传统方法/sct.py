# -*- coding: utf-8 -*-
"""基线 2：正余弦分解（SCT）+ 滤波。

SCT 的核心：把 φ 映射到 (sinφ, cosφ) 单位圆上再滤波，避免 ±π 跳变。
对强度图先用 HST 取出 cos φ 与包络。它本身不提供额外抑噪增益，
增益来自底层滤波器 —— 这里用分块 DCT 低通作示例。
"""
from __future__ import annotations
import numpy as np
from scipy.fftpack import dct, idct

from common.io_preprocess import normalize, reconstruct


def sct_denoise(img, filter_fn, iters: int = 2):
    """filter_fn: 接受二维数组、返回同样尺寸的滤波结果。"""
    n = normalize(img)
    cos_phi = n["cos_phi"].copy()
    for _ in range(iters):
        s = np.sqrt(np.clip(1.0 - cos_phi ** 2, 0, 1))
        c_f = filter_fn(cos_phi)
        s_f = filter_fn(s)
        cos_phi = c_f / (np.hypot(c_f, s_f) + 1e-12)
    return reconstruct(n["bg"], n["amp"], cos_phi)


def _dct_lowpass(a: np.ndarray, block: int = 16, keep: float = 0.15) -> np.ndarray:
    """分块 DCT 低通：每块保留能量最大的 keep 比例系数。"""
    H, W = a.shape
    b = int(block)
    k = max(1, int(round(b * b * keep)))
    Hp, Wp = int(np.ceil(H / b) * b), int(np.ceil(W / b) * b)
    ap = np.pad(a, ((0, Hp - H), (0, Wp - W)), mode="reflect")
    out = np.empty_like(ap)
    for y in range(0, Hp, b):
        for x in range(0, Wp, b):
            blk = ap[y:y + b, x:x + b]
            C = dct(dct(blk, axis=0, norm="ortho"), axis=1, norm="ortho")
            flat = np.abs(C).ravel()
            if k < flat.size:
                thr = np.partition(flat, -k)[-k]
                C = np.where(np.abs(C) >= thr, C, 0.0)
            out[y:y + b, x:x + b] = idct(idct(C, axis=0, norm="ortho"), axis=1, norm="ortho")
    return out[:H, :W]


def sct_dct_denoise(img, block: int = 16, keep: float = 0.15) -> np.ndarray:
    return sct_denoise(img, lambda a: _dct_lowpass(a, block, keep))
