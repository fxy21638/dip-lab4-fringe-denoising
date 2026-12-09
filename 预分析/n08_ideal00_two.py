# -*- coding: utf-8 -*-
"""跑 ideal/00：12/2.5 与 20/1.5 两版，对照老师 00-1。
上排全图，下排 1:1 裁切（同一位置）。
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
IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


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


def shrink(a, f=4):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
th = orientation(med)
v1 = oriented_gauss(med, th, 12, 2.5)
v2 = oriented_gauss(med, th, 20, 1.5)

for tag, im in (("v1_12-2.5", v1), ("v2_20-1.5", v2)):
    p1, p99 = np.percentile(im, [1, 99])
    Image.fromarray(np.clip((im - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8), "L") \
        .save(os.path.join(OUTDIR, f"ideal00_{tag}.png"))

# 裁切中心：用重模糊后的局部方差质心
s = gaussian_filter(raw, 25)
mu = uniform_filter(s, 81); mu2 = uniform_filter(s * s, 81)
sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
sd[:81, :] = 0; sd[-81:, :] = 0; sd[:, :81] = 0; sd[:, -81:] = 0
w = np.where(sd >= np.quantile(sd, 0.8), sd, 0.0)
H, W = raw.shape
yy, xx = np.mgrid[0:H, 0:W]
t = w.sum()
cy, cx = int((w * yy).sum() / t), int((w * xx).sum() / t)
C = 280
y0 = max(0, min(H - 2 * C, cy - C)); x0 = max(0, min(W - 2 * C, cx - C))

COLS = [("原始 00.bmp", raw), ("本方法 12/2.5", v1), ("本方法 20/1.5", v2), ("老师 00-1.bmp", ref)]
fig, axs = plt.subplots(2, 4, figsize=(17, 8.2))
for c, (lab, im) in enumerate(COLS):
    full = shrink(im, 4)
    a, b = np.percentile(full, [1, 99])
    axs[0, c].imshow(np.clip(full, a, b), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=11)
    axs[0, c].axis("off")
    crop = im[y0:y0 + 2 * C, x0:x0 + 2 * C]
    a, b = np.percentile(crop, [1, 99])
    axs[1, c].imshow(np.clip(crop, a, b), cmap="gray", interpolation="nearest")
    axs[1, c].set_title(f"{lab}  1:1", fontsize=10)
    axs[1, c].axis("off")
fig.suptitle("ideal/00 —— 上：全图　下：1:1 裁切（同一位置）", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_08_ideal00_2rows.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
