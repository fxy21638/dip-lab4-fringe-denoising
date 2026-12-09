# -*- coding: utf-8 -*-
"""看图确认：两类合成噪声下，现用参数 vs 按噪声类型适配的参数。"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from 传统方法.wff import wff_denoise
from prefilter.adaptive_prefilter import impulse_guard, iso_lowpass

H = W = 384
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
r = np.hypot(yy - H / 2, xx - W / 2)
th = np.arctan2(yy - H / 2, xx - W / 2)
phase = (2 * np.pi / 0.15) * np.log1p(0.015 * r) + th
clean = 55 + 110 * (0.5 + 0.5 * np.cos(phase))


def pink(rng, slope=1.0):
    F = np.fft.fft2(rng.normal(size=(H, W)))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    F *= f ** (-slope)
    F[0, 0] = 0.0
    return np.real(np.fft.ifft2(F))


def band_sigma(a, lo=0.15, hi=0.20):
    p = a - a.mean()
    P = np.abs(np.fft.fft2(p)) ** 2 / (H * W)
    fy = np.fft.fftfreq(H)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    return float(np.sqrt(np.median(P[(R >= lo) & (R < hi)])))


rng = np.random.default_rng(2024)
n_w = rng.normal(0, 62.0, (H, W))
n_p = pink(rng)
n_p *= 90.0 / band_sigma(n_p)

PER = (12, 18, 26, 36, 50, 70)
PROD = dict(sigma_factor=6.0, power=8.0, thresh=0.0)
BEST_W = dict(sigma_factor=6.0, power=4.0, thresh=0.0)
BEST_C = dict(sigma_factor=3.0, power=8.0, thresh=1.5)

for tag, noise, pre, best in (("I", n_w, iso_lowpass, BEST_W), ("II", n_p, impulse_guard, BEST_C)):
    noisy = np.clip(clean + noise, 0, 255)
    prod_out = wff_denoise(noisy, bg_radius=61, periods=PER, n_orient=8, **PROD)
    if tag == "I":
        pre_img = pre(noisy, 1.0)
        pre_img = iso_lowpass(impulse_guard(noisy, 3), 1.0)
    else:
        pre_img = iso_lowpass(impulse_guard(noisy, 3), 1.0)
    best_out = wff_denoise(pre_img, bg_radius=61, periods=PER, n_orient=8, **best)

    panels = [("真值", clean), ("含噪输入", noisy),
              ("现用 sf6/p8/th0", prod_out), ("适配 sf/p/th + 预滤波", best_out)]
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 7.6))
    for ax, (t, im) in zip(axs.ravel(), panels):
        lo, hi = np.percentile(im, 2), np.percentile(im, 98)
        ax.imshow(np.clip((im - lo) / max(hi - lo, 1e-6) * 255, 0, 255),
                  cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(ROOT, "结果", "对比图", f"paramcheck_{tag}.png")
    fig.savefig(p, dpi=125)
    plt.close(fig)
    print("wrote", p)
