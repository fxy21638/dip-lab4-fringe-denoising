# -*- coding: utf-8 -*-
"""重新开始 · 第五步：全尺寸处理 11 张，输出完整图片。

流水线（当前擂主）：
  中值 3×3  →  结构张量估方向  →  方向各向异性高斯 (σ_long=12, σ_short=2.5, 16 方向)
输出：
  结果/新方法/<name>_full.png      全尺寸 8bit
  结果/对比图/new_05_contact.png   11 张全图联络表（每张按自身 p1-p99 显示）
"""
import os, time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)

NAMES = ["01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12"]


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def orientation(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma)
    Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def oriented_gauss(x, theta, big=12.0, small=2.5, n_ang=16):
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128)
    wsum = np.zeros((H, W))
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = fx * c + fy * s
        v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        acc += np.fft.ifft2(F * Hk)
        wsum += (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** 2
    return np.real(acc) / (wsum + 1e-9)


def shrink(a, f):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


processed = {}
for name in NAMES:
    t0 = time.time()
    a = load(os.path.join(BASE, name + ".bmp"))
    med = median_filter(a, size=3)
    th = orientation(med)
    out = oriented_gauss(med, th)
    lo, hi = 1.0, 99.0
    p1, p99 = np.percentile(out, [lo, hi])
    out8 = np.clip((out - p1) / max(p99 - p1, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(out8, "L").save(os.path.join(OUTDIR, f"{name}_full.png"))
    processed[name] = out
    print(f"{name:4s} {a.shape}  {time.time()-t0:5.1f}s  saved")

# 联络表
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

fig, axs = plt.subplots(3, 4, figsize=(17, 10.5))
axs = axs.ravel()
for i, n in enumerate(NAMES):
    s = shrink(processed[n], 4)
    p1, p99 = np.percentile(s, [1, 99])
    axs[i].imshow(np.clip(s, p1, p99), cmap="gray", interpolation="nearest")
    axs[i].set_title(f"{n}.bmp  处理后（全图）", fontsize=10)
    axs[i].axis("off")
axs[-1].axis("off")
fig.suptitle("中值3 → 方向各向异性高斯(12/2.5)：11 张完整处理结果", fontsize=14)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_05_contact.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
