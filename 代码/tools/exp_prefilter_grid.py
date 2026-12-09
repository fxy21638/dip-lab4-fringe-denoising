# -*- coding: utf-8 -*-
"""基础空域/时域滤波作为"前置降噪"的定量评估（在已知真值的合成数据上）。

两类噪声（实测得出）：
  Type-I  白噪声   σ = 62，谱在 0.15–0.50 cyc/px 完全平坦
  Type-II 有色噪声 按 f^-1 衰减，0.15 cyc/px 处 90、0.45 处 31

候选预滤波（都是最基础的空域/沿扫描线算子，不含任何条纹专用设计）：
  box3 / box5            均值（=沿扫描线的滑动平均的二维版）
  gauss1 / gauss1.5 / gauss2 / gauss2.5
  med3 / med5            中值
  med3+gauss1            中值去冲激 + 轻高斯
  tma5                   纯"时域式"：沿行方向的因果滑动平均（5 点，有相位滞后）
"""
import os, sys
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter, median_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from 传统方法.wff import wff_denoise

WFF_KW = dict(periods=(12, 18, 26, 36, 50, 70), n_orient=8,
              sigma_factor=6.0, power=8.0, thresh=0.0)


def spiral_pattern(H, W, T, amp=95.0, bg=60.0, cx=None, cy=None):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    cy = H / 2 if cy is None else cy
    cx = W / 2 if cx is None else cx
    r = np.hypot(yy - cy, xx - cx) + 1e-9
    th = np.arctan2(yy - cy, xx - cx)
    phase = 2 * np.pi * (r / T) + th        # 单臂螺旋条纹
    return bg + amp * (0.5 + 0.5 * np.cos(phase))


def pink_noise(H, W, rng, slope=1.0, hp_sigma=30.0):
    """谱 ∝ f^-slope 的噪声（与 9/10/11/12 实测的 f^-1 一致）。"""
    F = np.fft.fft2(rng.normal(size=(H, W)))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    F *= f ** (-slope)
    F[0, 0] = 0.0
    n = np.real(np.fft.ifft2(F))
    return n / (n.std() + 1e-12)


def psnr(a, b):
    return float(10 * np.log10(255.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12)))


FILTERS = {
    "box3": lambda a: uniform_filter(a, 3),
    "box5": lambda a: uniform_filter(a, 5),
    "gauss1": lambda a: gaussian_filter(a, 1.0),
    "gauss1.5": lambda a: gaussian_filter(a, 1.5),
    "gauss2": lambda a: gaussian_filter(a, 2.0),
    "gauss2.5": lambda a: gaussian_filter(a, 2.5),
    "med3": lambda a: median_filter(a, 3),
    "med5": lambda a: median_filter(a, 5),
    "med3+gauss1": lambda a: gaussian_filter(median_filter(a, 3), 1.0),
    "tma5": lambda a: np.apply_along_axis(
        lambda r: uniform_filter(r, 5, mode="nearest"), 1, a),
}

H = W = 384
clean = spiral_pattern(H, W, T=45.0)
rng = np.random.default_rng(7)
cases = {}
n_white = rng.normal(0, 62, (H, W))
cases["I 白噪声 σ62"] = np.clip(clean + n_white, 0, 255)
n_pink = pink_noise(H, W, rng, slope=1.0) * 95.0
cases["II 有色 f⁻¹ σ95"] = np.clip(clean + n_pink, 0, 255)

for tag, noisy in cases.items():
    print(f"\n=== {tag} ===   输入 PSNR={psnr(noisy, clean):.2f} dB"
          f"  条纹带幅度 std={np.std(noisy - gaussian_filter(noisy, 6)):.2f}")
    print(f"{'filter':12s}{'PSNR':>7}{'PSNR+WFF':>10}{'残余σ':>8}{'幅度保留':>9}{'耗时':>6}")
    import time
    for fname, fn in FILTERS.items():
        t0 = time.time()
        pre = fn(noisy)
        dt = time.time() - t0
        sig_res = float(np.sqrt(max(((pre - clean) ** 2).mean(), 1e-9)))
        # 幅度保留：前置后的条纹幅度相对真值
        amp_keep = float(np.std(pre - gaussian_filter(pre, 6)) / np.std(clean - gaussian_filter(clean, 6)))
        pre_wff = wff_denoise(pre, bg_radius=61, **WFF_KW)
        print(f"{fname:12s}{psnr(pre, clean):7.2f}{psnr(pre_wff, clean):10.2f}"
              f"{sig_res:8.2f}{amp_keep:9.2f}{dt:6.1f}")
    # 不做前置，直接 WFF
    out = wff_denoise(noisy, bg_radius=61, **WFF_KW)
    print(f"{'(仅WFF)':12s}{'':7}{psnr(out, clean):10.2f}")
