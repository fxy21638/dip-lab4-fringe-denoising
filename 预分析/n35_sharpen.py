# -*- coding: utf-8 -*-
"""解决"整体偏糊"：收紧 σ_long、减少迭代、加轻锐化。ideal/00。

显示统一用窗宽/窗位(median,150)，保证只比较锐度不比较亮度。
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")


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


def usm(im, amt, r):
    return im + amt * (im - gaussian_filter(im, r))


def run(raw, big=20.0, small=1.5, iters=2, bg_sig=30.0, gate_sig=15.0, sharp=0.0):
    med = median_filter(raw, size=3)
    bg = gaussian_filter(med, bg_sig)
    m = med - bg
    th = tensor_angle(gaussian_filter(m, 6.0), 8.0)
    C = float(np.percentile(np.abs(m), 99.5))
    cp = np.clip(m / C, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    for _ in range(iters):
        cf, sf = og(cp, th, big, small), og(sp, th, big, small)
        nn = np.hypot(cf, sf) + 1e-12
        cp, sp = cf / nn, sf / nn
    amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
    lo, hi = np.percentile(amp_bp, 50), np.percentile(amp_bp, 80)
    g = gaussian_filter(np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0.0, 1.0), gate_sig)
    out = g * (127.5 + 127.5 * cp) + (1 - g) * bg
    if sharp > 0:
        out = usm(out, sharp, 1.5)
    return np.clip(out, 0, 255)


def disp(x):
    m = float(np.median(x))
    return np.clip((x - (m - 75)) / 150.0 * 255.0, 0, 255)


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))

CFG = [
    ("现状 20/1.5 it2", dict(big=20, small=1.5, iters=2)),
    ("12/1.5 it2", dict(big=12, small=1.5, iters=2)),
    ("12/1.2 it1", dict(big=12, small=1.2, iters=1)),
    ("10/1.2 it1 +锐0.6", dict(big=10, small=1.2, iters=1, sharp=0.6)),
    ("8/1.0 it1 +锐0.8", dict(big=8, small=1.0, iters=1, sharp=0.8)),
]
V = {lab: run(raw, **kw) for lab, kw in CFG}

fig, axs = plt.subplots(2, len(V) + 1, figsize=(3.2 * (len(V) + 1), 7.4))
cols = list(V.items()) + [("老师 00-1", ref)]
for c, (lab, im) in enumerate(cols):
    d = disp(im)
    axs[0, c].imshow(d[::4, ::4], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=8.5)
    axs[0, c].axis("off")
    cr = d[400:800, 700:1100]
    axs[1, c].imshow(cr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("收紧 σ_long / 减迭代 / 轻锐化 —— ideal/00（统一窗宽窗位显示）", fontsize=12.5)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_35_sharpen.png")
fig.savefig(o, dpi=105)
plt.close(fig)
print("saved", o)
