# -*- coding: utf-8 -*-
"""噪声自适应前置滤波（预滤波级）。

设计依据（见 预分析/噪声自适应预滤波_调研.md）：
  - 白噪声：各向同性轻度高斯是代价最小的降方差手段（BM3D/WFF 对比里唯一被普遍假设的噪声类型）；
  - 有色/低频噪声：各向同性低通会把条纹一起磨掉，应沿**条纹切向**做一维平均（spin/切向滤波、CED 的思路）；
  - 两端都可先加 3×3 中值压单像素异常（值域端点截断产生的孤立点）。

全部为最基础算子：高斯、均值、中值、沿方向的一维平均、结构张量求向，不含任何条纹专用反演。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, map_coordinates


# ---------------- 噪声分型 ----------------
def spectral_sigma(img, patch=768):
    """高频各环的 σ（谱底噪法）。返回 [(band_lo, sigma), ...]，并给平坦度。"""
    img = np.asarray(img, np.float64)
    H, W = img.shape
    size = min(patch, H, W)
    y0, x0 = (H - size) // 2, (W - size) // 2
    p = img[y0:y0 + size, x0:x0 + size]
    p = p - p.mean()
    P = np.abs(np.fft.fft2(p)) ** 2 / (size * size)
    fy = np.fft.fftfreq(size)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    bands = [(0.15, 0.20), (0.20, 0.25), (0.25, 0.30), (0.30, 0.35), (0.35, 0.40), (0.40, 0.50)]
    sig = [float(np.sqrt(np.median(P[(R >= lo) & (R < hi)]) if ((R >= lo) & (R < hi)).any() else np.nan))
           for lo, hi in bands]
    return bands, sig


def classify(img):
    """返回 dict(type='white'|'colored', sigma=高频 σ 中位, flatness=最高/最低环之比)。"""
    _, sig = spectral_sigma(img)
    s = np.asarray(sig, np.float64)
    flat = float(s.max() / max(s.min(), 1e-9))
    typ = "white" if flat <= 1.3 else "colored"
    return {"type": typ, "sigma": float(np.median(s)), "sigma_bands": [float(v) for v in s],
            "flatness": flat}


# ---------------- 基础算子 ----------------
def impulse_guard(img, k=3):
    """3×3 中值，只用于压单像素端点截断点，不改条纹。"""
    return median_filter(img, size=k)


def iso_lowpass(img, sigma_k=1.5):
    return gaussian_filter(img, sigma_k)


def tangent_angle(img, grad_sigma=1.0, tensor_sigma=4.0):
    """结构张量的切线方向 φ+π/2 的 (sin, cos) 分量。"""
    g = gaussian_filter(np.asarray(img, np.float64), grad_sigma)
    gy, gx = np.gradient(g)
    Jxx = gaussian_filter(gx * gx, tensor_sigma)
    Jyy = gaussian_filter(gy * gy, tensor_sigma)
    Jxy = gaussian_filter(gx * gy, tensor_sigma)
    phi = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)      # 梯度方向
    return np.sin(phi), np.cos(phi)                  # 切向 = (-sinφ, cosφ)


def tangent_smooth(img, length=15, grad_sigma=1.0, tensor_sigma=4.0):
    """沿条纹切向的一维平均（长度 length，奇数）。"""
    img = np.asarray(img, np.float64)
    sphi, cphi = tangent_angle(img, grad_sigma, tensor_sigma)
    L = int(length) | 1
    half = L // 2
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float64)
    acc = np.zeros_like(img)
    for t in range(-half, half + 1):
        oy = -sphi * t
        ox = cphi * t
        acc += map_coordinates(img, [yy + oy, xx + ox], order=1, mode="nearest")
    return acc / L


def prefilter(img, mode="auto", **kw):
    """前置级入口。

    mode:
      'white'    → impulse_guard + iso_lowpass(sigma_k)
      'colored'  → tangent_smooth(length)
      'auto'     → 按 classify() 自动选
    返回 (输出, 采用的说明 dict)
    """
    if mode == "auto":
        info = classify(img)
        mode = "white" if info["type"] == "white" else "colored"
    else:
        info = {"type": mode}
    if mode == "white":
        sigma_k = kw.get("sigma_k", 1.0)
        guard = kw.get("guard", True)
        out = impulse_guard(img, 3) if guard else np.asarray(img, np.float64)
        out = iso_lowpass(out, sigma_k)
        info.update(sigma_k=sigma_k, guard=guard)
    else:
        L = kw.get("length", 15)
        out = tangent_smooth(img, L)
        info.update(length=L)
    return out, info
