# -*- coding: utf-8 -*-
"""加窗傅里叶滤波（WFF）的可实现形式：复 Gabor 滤波器组 + 软融合。

数学说明
--------
对 f = a·cos φ，取复数 Gabor 核
    h_k(x,y) = g_σ(x,y) · exp(j(2π(fx_k x + fy_k y)))
其中 g_σ 是归一化高斯窗（Σg=1），(fx_k, fy_k) 是第 k 个调谐频率。
则卷积响应
    c_k(u,v) = (f ⊛ h_k)(u,v) ≈ (a/2)·exp(jφ(u,v))     （当 |f_k| ≈ 局部条纹频率）
若频率不匹配，|c_k| 会显著变小。因此
    a(u,v) = 2·|Σ_k w_k c_k|,   φ(u,v) = arg(Σ_k w_k c_k)
    w_k = |c_k|^p / Σ_j |c_j|^p                      （软融合，p 控制选择性）
WFF 的"阈值"步骤在这里体现为对 |c_k| 的软阈值，抑制纯噪声系数。
"""
from __future__ import annotations
import numpy as np

from common.io_preprocess import normalize


def _gauss_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.arange(size) - (size - 1) / 2.0
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def gabor_bank(periods, orientations, sigma_factor: float = 4.0):
    """预生成复 Gabor 核与其空间尺寸。

    sigma_factor: σ = T / sigma_factor。取 4 表示窗的等效宽度约半个周期，
                  取 6 表示约 1/3 个周期。越小 → 频率分辨率低但空间定位好。
    """
    bank = []
    for T in periods:
        sigma = max(1.5, float(T) / float(sigma_factor))
        size = int(round(6 * sigma)) | 1
        g = _gauss_kernel(size, sigma)
        ax = np.arange(size) - (size - 1) / 2.0
        yy, xx = np.meshgrid(ax, ax, indexing="ij")
        for th in np.linspace(0, np.pi, orientations, endpoint=False):
            fx, fy = np.cos(th) / T, np.sin(th) / T
            car = np.exp(1j * 2 * np.pi * (fx * xx + fy * yy))
            k = g * car                       # Σ|k| 的直流增益 = Σg = 1
            bank.append((k, size, T, th))
    return bank


def _fft_convolve(img_f: np.ndarray, ker: np.ndarray, shape) -> np.ndarray:
    """在频域做同尺寸卷积（循环卷积，边界用 reflect 预处理）。

    ⚠️ 核必须先在**整幅画布**上把中心搬到 (0,0) 再变换。
    直接 `fft2(ker, s=shape)` 会把核放在画布左上角（中心在 (size/2, size/2)），
    输出整体平移 size/2——各核 size 不同，平移量不同，软融合时互不对齐。
    而在 size×size 的小数组里先 `ifftshift` 再补零是**更错**的做法：
    本该落在负索引（即画布末尾）的那一半被放到了画布中段，
    相当于给部分抽头加了 e^{-jω·N} 的相位，响应大幅衰减
    （实测 T=64 正弦的 |c| 从 25.2 掉到 15.9）。
    """
    kfull = np.zeros(shape, np.complex128)
    kfull[:ker.shape[0], :ker.shape[1]] = ker
    # 把核中心从 (c,c) 搬到 (0,0)（c = size//2，size 为奇数）。
    # 注意必须在**整幅画布**上 roll：核数组内部的 ifftshift 会把本该落在
    # 负索引（画布末尾）的那一半塞到画布中段，响应与相位全错。
    c = ker.shape[0] // 2
    kf = np.fft.fft2(np.roll(kfull, (-c, -c), axis=(0, 1)))
    return np.fft.ifft2(img_f * kf)


def gabor_responses(img: np.ndarray, periods=(12, 18, 26, 36, 50, 70), n_orient: int = 8,
                    sigma_factor: float = 4.0, pad: int = 64):
    """生成器：逐个产出各核的复响应 c_k（已裁剪回原尺寸）。

    用生成器而不是一次性返回列表，是因为真实图 1328×2048、48 个核的
    复数响应要 2 GB——单图处理会直接 OOM。
    """
    a = img.astype(np.float64)
    a = a - a.mean()                       # 只处理零均值分量
    ap = np.pad(a, pad, mode="reflect") if pad > 0 else a
    shape = ap.shape
    F = np.fft.fft2(ap)
    for ker, size, T, th in gabor_bank(periods, n_orient, sigma_factor):
        c = _fft_convolve(F, ker, shape)
        yield c[pad:-pad, pad:-pad] if pad > 0 else c


def _accumulate(c, numer, denom, power, thresh):
    mag = np.abs(c)
    if thresh > 0:
        tau = thresh * np.median(mag)
        scale = np.maximum(1.0 - tau / (mag + 1e-9), 0.0)
        c = c * scale
        mag = mag * scale
    w = mag ** power
    numer += w * (2.0 * np.real(c))
    denom += w


def fuse_fringe(resps, power: float = 4.0, thresh: float = 0.0) -> np.ndarray:
    """把各核的复响应按 |c_k|^power 加权平均成条纹重建。

    数学上 `Σ w_k·2Re(c_k)/Σw_k` 与 `2Re(Σ w_k c_k / Σw_k)` **完全等价**
    （w_k = |c_k|^p 是实标量）。之所以写成前者，是为了能边算边累加、
    不必把 48 个复数响应同时留在内存里（真实图会要 2 GB）。
    早期我误以为是"跨核相位不一致导致复平均抵消"，其实那是卷积核没对齐
    造成的假象——真正的问题见 `_fft_convolve`。
    """
    numer = denom = None
    for c in resps:
        if numer is None:
            numer = np.zeros_like(c, dtype=np.float64)
            denom = np.zeros_like(c, dtype=np.float64)
        _accumulate(c, numer, denom, power, thresh)
    return numer / (denom + 1e-12)


def fuse_fringe_multi(resps, configs) -> dict:
    """一次遍历响应、同时算多个 (power, thresh) 组合（参数扫描用）。"""
    acc = {cfg: None for cfg in configs}
    for c in resps:
        for cfg in configs:
            if acc[cfg] is None:
                acc[cfg] = [np.zeros_like(c, np.float64), np.zeros_like(c, np.float64)]
            _accumulate(c, acc[cfg][0], acc[cfg][1], cfg[0], cfg[1])
    return {cfg: n / (d + 1e-12) for cfg, (n, d) in acc.items()}


def wff_filter(img: np.ndarray, periods=(12, 18, 26, 36, 50, 70), n_orient: int = 8,
               sigma_factor: float = 4.0, power: float = 4.0,
               thresh: float = 0.0, pad: int = 64) -> np.ndarray:
    """返回**条纹带内**的零均值重建（不含低频背景）。

    对纯正弦输入，输出≈输入（去掉其均值）；对真实图，请用 wff_denoise。

    参数
    ----
    periods      : 要覆盖的条纹周期范围（px）。真实数据是 6–80 px。
    n_orient     : 方向数。0–180° 内等分。
    sigma_factor : 高斯窗 σ = T / sigma_factor。越小空间定位越好、频率选择性越差。
    power        : 软融合指数 p，越大选择性越强（过大易产生块状伪影）。
    thresh       : 软阈值系数 τ = thresh × median(|c_k|)。0 表示不阈值。
    """
    return fuse_fringe(gabor_responses(img, periods, n_orient, sigma_factor, pad),
                       power, thresh)


def wff_denoise(img: np.ndarray, bg_radius: int = 61, **kw) -> np.ndarray:
    """完整流程：背景分离 → WFF 滤波条纹项 → 加回背景。真实图用这个。"""
    n = normalize(img, radius=bg_radius)
    fringe_dn = wff_filter(n["m"], **kw)   # n["m"] = I - bg，已近似零均值
    return n["bg"] + n["m"].mean() + fringe_dn
