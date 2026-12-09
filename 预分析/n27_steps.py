# -*- coding: utf-8 -*-
"""定位灰斑出现在哪一步：把流水线每一步的输出都摊开看（全图，统一显示口径）。"""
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


def tensor_angle(x, sig=8.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sig); Jyy = gaussian_filter(gy * gy, sig)
    Jxy = gaussian_filter(gx * gy, sig)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def og(x, th, big=20.0, small=1.5, n=16):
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


def shr(a, f=6):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


raw = load(os.path.join(IDEAL, "00.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
th = tensor_angle(m, 8.0)
cp0 = np.clip(m / amp, -1, 1)
sp0 = np.sqrt(np.clip(1 - cp0 ** 2, 0, 1))
cp, sp = cp0.copy(), sp0.copy()
STEPS = [("① 原始", raw, (0, 255)),
         ("② 中值3", med, (0, 255)),
         ("③ bg=G(σ30)", bg, (0, 255)),
         ("④ m=med−bg (+128)", m + 128, (0, 255)),
         ("⑤ amp 包络", amp, (0, 180)),
         ("⑥ cosφ=m/amp", 127.5 + 127.5 * cp0, (0, 255))]

for it in (1, 2, 3):
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn
    if it in (1, 2, 3):
        STEPS.append((f"⑦ SCT 迭代{it}", 127.5 + 127.5 * cp, (0, 255)))

sc = np.percentile(np.abs(cp), 99)
cp_r = np.clip(cp / max(sc, 1e-6), -1, 1)
STEPS.append(("⑧ p99 重标定", 127.5 + 127.5 * cp_r, (0, 255)))

n = len(STEPS)
cols = 5
rows = (n + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows))
axs = axs.ravel()
for i, (lab, im, (lo, hi)) in enumerate(STEPS):
    axs[i].imshow(np.clip(shr(im), lo, hi), cmap="gray", interpolation="nearest")
    axs[i].set_title(lab, fontsize=10)
    axs[i].axis("off")
for j in range(n, len(axs)):
    axs[j].axis("off")
fig.suptitle("灰斑在哪一步出现 —— ideal/00 逐步展开（每格统一显示范围）", fontsize=14)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_27_steps.png")
fig.savefig(out, dpi=100)
plt.close(fig)
print("saved", out)
