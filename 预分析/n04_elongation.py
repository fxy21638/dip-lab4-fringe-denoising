# -*- coding: utf-8 -*-
"""重新开始 · 第四步：只改拉伸比（σ_long : σ_short），找两种条纹密度都能赢的折中。

固定 σ_long=12，扫 σ_short = 1.5 / 2.5 / 3.5 / 4.5。
σ_short=4.5 已接近各向同性，作为"退化为擂主"的参考点。
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def energy_map(a, blur=25, win=81):
    s = gaussian_filter(a, blur)
    mu = uniform_filter(s, win); mu2 = uniform_filter(s * s, win)
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    m = win
    sd[:m, :] = 0; sd[-m:, :] = 0; sd[:, :m] = 0; sd[:, -m:] = 0
    return sd


def centroid(sd, q=0.80):
    w = np.where(sd >= np.quantile(sd, q), sd, 0.0)
    H, W = sd.shape
    yy, xx = np.mgrid[0:H, 0:W]
    t = w.sum()
    return int((w * yy).sum() / t), int((w * xx).sum() / t)


def orientation(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma); Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def oriented_gauss(x, theta, big, small, n_ang=16):
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128); wsum = np.zeros((H, W))
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        acc += np.fft.ifft2(F * Hk)
        wsum += (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** 2
    return np.real(acc) / (wsum + 1e-9)


COL = [("擂主 中值3+高斯4", None), ("方向 12/1.5", (12, 1.5)),
       ("方向 12/2.5", (12, 2.5)), ("方向 12/3.5", (12, 3.5)), ("方向 12/4.5", (12, 4.5))]

fig, axs = plt.subplots(2, len(COL), figsize=(3.4 * len(COL), 7.6))
for r, name in enumerate(("01", "10")):
    a = load(os.path.join(BASE, name + ".bmp"))
    cy, cx = centroid(energy_map(a))
    C = 300
    y0 = max(0, min(a.shape[0] - 2 * C, cy - C)); x0 = max(0, min(a.shape[1] - 2 * C, cx - C))
    crop = a[y0:y0 + 2 * C, x0:x0 + 2 * C]
    med = median_filter(crop, size=3)
    th = orientation(med)
    for c, (lab, prm) in enumerate(COL):
        im = gaussian_filter(med, 4) if prm is None else oriented_gauss(med, th, prm[0], prm[1])
        ax = axs[r, c]
        p1, p99 = np.percentile(im, [1, 99])
        ax.imshow(np.clip(im, p1, p99), cmap="gray", interpolation="nearest")
        ax.set_title(f"{name}.bmp  {lab}", fontsize=9)
        ax.axis("off")
fig.suptitle("只改拉伸比 σ_long:σ_short（固定 σ_long=12）—— σ_short=4.5 已接近各向同性", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_04_elongation.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
