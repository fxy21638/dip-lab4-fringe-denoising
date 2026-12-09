# -*- coding: utf-8 -*-
"""条纹去噪的量化指标。全部无参考，可在真实图上逐张计算。"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, grey_opening, label, uniform_filter


def noise_sigma_white(img: np.ndarray) -> float:
    """Immerkær (1996) 快速白噪声 σ 估计。

    对纯白噪声精确；若图像已被低通，返回值会显著变小 ——
    因此它同时是"是否已被处理过"的判别器（实测：原始图 59–80，处理结果 5–7）。
    """
    a = img.astype(np.float64)
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    c = (a[:-2, :-2] * M[0, 0] + a[:-2, 1:-1] * M[0, 1] + a[:-2, 2:] * M[0, 2]
         + a[1:-1, :-2] * M[1, 0] + a[1:-1, 1:-1] * M[1, 1] + a[1:-1, 2:] * M[1, 2]
         + a[2:, :-2] * M[2, 0] + a[2:, 1:-1] * M[2, 1] + a[2:, 2:] * M[2, 2])
    return float(np.sqrt(np.pi / 2.0) / 6.0 * np.mean(np.abs(c)))


def bandpass(img: np.ndarray, lo: float = 0.008, hi: float = 0.12) -> np.ndarray:
    """条纹带通：去直流与包络，只留条纹频段（周期 8–125 px）。"""
    a = img.astype(np.float64)
    F = np.fft.fft2(a - a.mean())
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))


def bandpass_ncc(x: np.ndarray, y: np.ndarray) -> float:
    """条纹结构一致度。注意：受输入 SNR 限制，两边都含噪时上界远小于 1。"""
    bx, by = bandpass(x), bandpass(y)
    bx = (bx - bx.mean()) / (bx.std() + 1e-12)
    by = (by - by.mean()) / (by.std() + 1e-12)
    return float((bx * by).mean())


def _active_mask(img: np.ndarray, sigma: int = 6) -> np.ndarray:
    sm = gaussian_filter(img.astype(np.float64), sigma)
    med = np.median(sm)
    thr = 0.5 * (np.percentile(sm, 99) - np.percentile(sm, 1))
    return np.abs(sm - med) > 0.25 * thr


def modulation_visibility(img: np.ndarray, sigma: int = 6) -> tuple[float, float]:
    """返回 (调制幅度 b, 可见度 V)。

    V 用 **Michelson 定义**：V = (Imax-Imin)/(Imax+Imin) = b/a，
    其中 a 为条纹区平均亮度（用全图中位数近似），b = (Imax-Imin)/2。
    ⚠️ 不是 b/(a+b)。用 b/(a+b) 会与 预分析报告 §3.2 的表对不上：
       01.bmp 实测 b=26.1 → V=0.221（对应 a≈118）；若用 b/(a+b) 会反解出 a=90.9，与图中位数不符。
    """
    a = img.astype(np.float64)
    sm = gaussian_filter(a, sigma)
    act = _active_mask(a, sigma)
    if act.sum() < 500:
        return float("nan"), float("nan")
    b = 0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5))
    med = float(np.median(sm))
    return float(b), float(b / (med + 1e-9))


def fringe_region_mask(img: np.ndarray) -> np.ndarray:
    return _active_mask(img)


def sigma_flat(img: np.ndarray, block: int = 24, grad_thr: float | None = None) -> float:
    """平坦区鲁棒噪声（1.4826·MAD of I - median5(I)），低梯度块取中位数。

    grad_thr 为 None 时自动取全图梯度中位数的 0.5 倍，避免固定阈值在
    不同噪声水平上失效（这是别人的实现里踩过的坑）。
    """
    from scipy.ndimage import median_filter
    a = img.astype(np.float64)
    r = a - median_filter(a, size=5)
    gy, gx = np.gradient(gaussian_filter(a, 1.0))
    g = np.hypot(gy, gx)
    thr = 0.5 * np.median(g) if grad_thr is None else grad_thr
    H, W = a.shape
    vals = []
    gm = [g[y:y + block, x:x + block].mean()
          for y in range(0, H - block + 1, block)
          for x in range(0, W - block + 1, block)]
    # 噪声主导的图上全局梯度都很大，绝对阈值会筛不出"平坦块"。
    # 此时退化为"取梯度最低的 20% 块"，保证指标始终有定义（不回退为 nan）。
    if thr is not None and gm and min(gm) > thr:
        thr = float(np.percentile(gm, 20))
    for y in range(0, H - block + 1, block):
        for x in range(0, W - block + 1, block):
            if g[y:y + block, x:x + block].mean() > thr:
                continue
            rv = r[y:y + block, x:x + block]
            m = np.median(rv)
            vals.append(1.4826 * np.median(np.abs(rv - m)))
    return float(np.median(vals)) if vals else float("nan")


def eta_flat(img: np.ndarray, block: int = 32) -> float:
    """平坦区等效视数 ENL = μ²/σ²，越大越平滑。"""
    a = img.astype(np.float64)
    act = ~_active_mask(a)
    H, W = a.shape
    vals = []
    for y in range(0, H - block + 1, block):
        for x in range(0, W - block + 1, block):
            if act[y:y + block, x:x + block].mean() < 0.95:
                continue
            blk = a[y:y + block, x:x + block]
            s = blk.std()
            if s > 1e-6:
                vals.append(blk.mean() ** 2 / s ** 2)
    return float(np.median(vals)) if vals else float("nan")


def artifact_density(img: np.ndarray, se: int = 9) -> float:
    """伪结构密度：顶帽变换后的连通域数 / 像素数。

    块状/叶状伪影（中值、强阈值小波的典型产物）会让这个值升高。
    """
    a = img.astype(np.float64)
    th = a - grey_opening(a, size=(se, se))
    thr = np.percentile(th, 99.5)
    m = th > max(thr, 1e-6)
    lab, n = label(m)
    return float(n / a.size) if a.size else 0.0


def nr_report(img: np.ndarray) -> dict:
    b, V = modulation_visibility(img)
    return {
        "sigma_white": round(noise_sigma_white(img), 3),
        "b": round(b, 3),
        "V": round(V, 5),
        "sigma_flat": round(sigma_flat(img), 3),
        "enl_flat": round(eta_flat(img), 3),
        "artifact_density": round(artifact_density(img), 5),
        "std": round(float(np.asarray(img, np.float64).std()), 3),
    }
