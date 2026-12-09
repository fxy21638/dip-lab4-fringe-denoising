# -*- coding: utf-8 -*-
"""真正的预处理 —— 之前缺失的部分。

顺序（关键，不能颠倒）：
  P1 截断掩膜      5.bmp 有 21% 像素钉死在 0，这些像素没有信息，
                   必须从任何滤波中排除，否则会把邻域拉黑。
  P2 掩膜中值预滤  只在"有效邻域"上取中值 → 把 σ=74 压到 σ≈14
  P3 背景估计      在**预滤之后**做（原来在纯噪声上做形态学是错的）
  P4 条纹项         m = 预滤结果 − 背景
  P5 掩膜 WFF      Gabor 卷积也用归一化卷积：num/den，只在有效像素上平均
  P6 回填          截断区用重建值补上
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, generic_filter
from scipy.ndimage import grey_opening, grey_closing


def clip_mask(img: np.ndarray, low: int = 1, high: int = 254) -> np.ndarray:
    """True = 有效像素（未截断）。"""
    return (img > low) & (img < high)


def masked_median(img: np.ndarray, valid: np.ndarray, k: int = 3) -> np.ndarray:
    """只在有效邻域上取中值。全无效的窗退回用全局中值。"""
    a = img.astype(np.float64)
    g = np.where(valid, a, np.nan)
    pad = k // 2
    ap = np.pad(g, pad, mode="reflect")
    H, W = a.shape
    windows = np.lib.stride_tricks.sliding_window_view(ap, (k, k))
    with np.errstate(invalid="ignore"):
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            out = np.nanmedian(windows.reshape(H, W, -1), axis=-1)
    gmed = float(np.nanmedian(g))
    return np.where(np.isnan(out), gmed, out)


def masked_conv(img: np.ndarray, valid: np.ndarray, ker: np.ndarray) -> np.ndarray:
    """归一化卷积：只在有效像素上做加权平均。

    response = (img*valid ⊛ ker) / (valid ⊛ ker)
    这样截断像素不会把邻域拉黑，也不会人为制造暗斑。
    """
    from scipy.signal import fftconvolve
    a = np.where(valid, img.astype(np.float64), 0.0)
    num = fftconvolve(a, ker, mode="same")
    den = fftconvolve(valid.astype(np.float64), ker, mode="same")
    return num / np.maximum(den, 1e-6)


def estimate_background_clean(img: np.ndarray, sigma: float = 30.0) -> np.ndarray:
    """背景估计：**高斯慢变**，不要用形态学。

    血泪教训：形态学开/闭运算的结构元若小于"最大条纹周期"，会把条纹本身
    当细节削掉，背景把条纹吸走，结果出现大块明暗斑、条纹消失。
    真实数据条纹周期 6–80 px，所以要么 sigma 远大于 80，要么直接用慢变高斯。
    后者更稳，且我们只需要"低频底座"用来回加重建。
    """
    return gaussian_filter(img, sigma=sigma)


def preprocess(img: np.ndarray, med_k: int = 3, bg_sigma: float = 30.0) -> dict:
    """完整预处理，返回后续滤波需要的全部量。"""
    valid0 = clip_mask(img)
    img_pf = masked_median(img, valid0, med_k)          # P2
    bg = estimate_background_clean(img_pf, bg_sigma)    # P3
    m = img_pf - bg                                     # P4
    # 预滤后重新判定有效像素（截断区的中值也是外推出来的，仍按无效处理）
    return {"valid": valid0, "img_pf": img_pf, "bg": bg, "m": m,
            "clip_frac": float(1 - valid0.mean())}
