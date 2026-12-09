# -*- coding: utf-8 -*-
"""相干性引导的后处理级：抑制 WFF 窄窗口在低 SNR 区留下的钩状碎片。

思路
----
钩状碎片的成因：窄窗口在 |∇I| 大、调制幅度中等的过渡带给出不稳定方向，
相邻像素选了不同方向分量 -> 沿横跨条纹方向连成 10~20 px 的弧钩。

处理：
  * 相干区（条纹方向明确）：沿**切向**做一维高斯平滑（σ_along），
    条纹沿切向本近常量，故不损失横向分辨率，只把碎片在切向上拉直抹平。
  * 零场区（相干度低，无方向信息）：改为小尺度各向同性平滑，
    把随机块状残差压成平滑渐变（与参考图在该处的表现一致）。
  * 两区按相干度软切换，避免硬边。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from common.metrics import bandpass  # noqa: F401  (同目录运行时由调用方注入 sys.path)


def structure_tensor(img, sig_grad=1.5, sig_tensor=10.0):
    """返回 (coherence, theta_tangent)，theta 为切向角（弧度），切向与条纹平行。"""
    g = gaussian_filter(img, sig_grad, mode="reflect")
    gy, gx = np.gradient(g)
    jxx = gaussian_filter(gx * gx, sig_tensor, mode="reflect")
    jyy = gaussian_filter(gy * gy, sig_tensor, mode="reflect")
    jxy = gaussian_filter(gx * gy, sig_tensor, mode="reflect")
    # 主方向（横跨条纹）：theta_grad
    theta_grad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    lam = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2)
    tr = jxx + jyy
    coh = np.where(tr > 1e-9, lam / np.maximum(tr, 1e-9), 0.0)
    return np.clip(coh, 0.0, 1.0), theta_grad + np.pi / 2.0


def dirichlet_smooth(img, theta, sigma_along=8.0, order=1):
    """沿 theta 方向的一维高斯平滑（逐像素方向），用双线性重采样逐抽头累加。"""
    if sigma_along <= 0:
        return img.copy()
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy, dx = np.sin(theta), np.cos(theta)
    half = int(np.ceil(3.0 * sigma_along))
    ks = np.arange(-half, half + 1, dtype=np.float64)
    ws = np.exp(-0.5 * (ks / sigma_along) ** 2)
    ws /= ws.sum()
    acc = np.zeros_like(img, dtype=np.float64)
    base = [yy, xx]
    for t, wt in zip(ks, ws):
        coords = [base[0] + t * dy, base[1] + t * dx]
        acc += wt * map_coordinates(img, coords, order=order, mode="reflect")
    return acc


def coherent_post(img, sigma_along=8.0, sigma_iso=2.0, coh_lo=0.35, coh_hi=0.75,
                  sig_tensor=10.0):
    """相干性引导后处理。返回 (out, coh, theta)。"""
    band = bandpass(img, 0.01, 0.20)
    coh, theta = structure_tensor(band, sig_grad=1.5, sig_tensor=sig_tensor)
    iso = gaussian_filter(img, sigma_iso, mode="reflect")
    tan = dirichlet_smooth(img, theta, sigma_along=sigma_along)
    wgt = np.clip((coh - coh_lo) / max(coh_hi - coh_lo, 1e-6), 0.0, 1.0)
    out = wgt * tan + (1.0 - wgt) * iso
    return out, coh, theta
