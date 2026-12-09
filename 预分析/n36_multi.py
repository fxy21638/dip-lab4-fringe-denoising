# -*- coding: utf-8 -*-
"""最终版（10/1.2 it1 + USM0.6）跑多张：01 / 5 / 9 / 10 / 11 / 12。

上排全图（窗宽窗位显示），下排条纹中心 1:1 裁切。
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
TASK = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)

BIG, SMALL, ITERS, SHARP = 10.0, 1.2, 1, 0.6


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def bandpass(a, lo=0.008, hi=0.12):
    F = np.fft.fft2(a)
    fy = np.fft.fftfreq(a.shape[0])[:, None]; fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.hypot(fy, fx)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))


def tensor_angle(x, sig=8.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sig); Jyy = gaussian_filter(gy * gy, sig)
    Jxy = gaussian_filter(gx * gy, sig)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def og(x, th, big, small, n=16):
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128); ws = np.zeros((H, W))
    for k in range(n):
        t = np.pi * k / n
        c, s = np.cos(t), np.sin(t)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        w = (0.5 * (1.0 + np.cos(2.0 * (th - t)))) ** 2
        acc += w * np.fft.ifft2(F * Hk)
        ws += w
    return np.real(acc) / (ws + 1e-12)


def final(raw):
    med = median_filter(raw, size=3)
    bg = gaussian_filter(med, 30.0)
    m = med - bg
    th = tensor_angle(gaussian_filter(m, 6.0), 8.0)
    C = float(np.percentile(np.abs(m), 99.5))
    cp = np.clip(m / C, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    for _ in range(ITERS):
        cf, sf = og(cp, th, BIG, SMALL), og(sp, th, BIG, SMALL)
        nn = np.hypot(cf, sf) + 1e-12
        cp, sp = cf / nn, sf / nn
    amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
    lo, hi = np.percentile(amp_bp, 50), np.percentile(amp_bp, 80)
    g = gaussian_filter(np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0.0, 1.0), 15.0)
    out = g * (127.5 + 127.5 * cp) + (1 - g) * bg
    out = out + SHARP * (out - gaussian_filter(out, 1.5))
    return np.clip(out, 0, 255)


def disp(x):
    m = float(np.median(x))
    return np.clip((x - (m - 75)) / 150.0 * 255.0, 0, 255)


def center(a):
    s = gaussian_filter(a, 25)
    mu = uniform_filter(s, 81); mu2 = uniform_filter(s * s, 81)
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    sd[:81, :] = 0; sd[-81:, :] = 0; sd[:, :81] = 0; sd[:, -81:] = 0
    w = np.where(sd >= np.quantile(sd, 0.8), sd, 0.0)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    t = w.sum()
    return int((w * yy).sum() / t), int((w * xx).sum() / t)


NAMES = ["01", "5", "9", "10", "11", "12"]
C = 260
fig, axs = plt.subplots(2, len(NAMES), figsize=(3.3 * len(NAMES), 6.8))
for i, n in enumerate(NAMES):
    raw = load(os.path.join(TASK, n + ".bmp"))
    out = final(raw)
    Image.fromarray(out.astype(np.uint8), "L").save(os.path.join(OUTDIR, f"{n}_v2.png"))
    cy, cx = center(raw)
    y0 = max(0, min(raw.shape[0] - 2 * C, cy - C)); x0 = max(0, min(raw.shape[1] - 2 * C, cx - C))
    d = disp(out)
    axs[0, i].imshow(d[::4, ::4], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[0, i].set_title(f"{n}.bmp", fontsize=10)
    axs[0, i].axis("off")
    axs[1, i].imshow(d[y0:y0 + 2 * C, x0:x0 + 2 * C], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[1, i].set_title(f"1:1 ({cy},{cx})", fontsize=8)
    axs[1, i].axis("off")
    print(f"{n}: done")
fig.suptitle(f"最终版 σ_long={BIG:g}/σ_short={SMALL:g} 迭代{ITERS} + USM{SHARP} —— 窗宽窗位显示", fontsize=13)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_36_multi.png")
fig.savefig(o, dpi=105)
plt.close(fig)
print("saved", o)
