# -*- coding: utf-8 -*-
"""重新开始 · 第六步：跑理想/00.bmp，与老师的 00-1.bmp 正面对标。

同一条流水线（中值3 → 方向各向异性高斯 12/2.5），不调任何参数。
三格：原始 00 / 本方法 / 老师 00-1，各自 p1-p99 显示。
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
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)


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


def shrink(a, f=4):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
th = orientation(med)
out = oriented_gauss(med, th)

p1, p99 = np.percentile(out, [1, 99])
out8 = np.clip((out - p1) / max(p99 - p1, 1e-6) * 255.0, 0, 255).astype(np.uint8)
Image.fromarray(out8, "L").save(os.path.join(OUTDIR, "ideal00_ours_full.png"))
print("saved 结果/新方法/ideal00_ours_full.png")

# ---- 全图对照 ----
fig, axs = plt.subplots(1, 3, figsize=(17, 4.4))
panels = [("原始 00.bmp", shrink(raw, 4)), ("本方法（中值3+方向12/2.5）", shrink(out, 4)),
          ("老师 00-1.bmp", shrink(ref, 4))]
for ax, (lab, im) in zip(axs, panels):
    a, b = np.percentile(im, [1, 99])
    ax.imshow(np.clip(im, a, b), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=11)
    ax.axis("off")
fig.suptitle("ideal/00 —— 同一输入：本方法 vs 老师的处理结果（各自 p1-p99 显示）", fontsize=13)
fig.tight_layout()
o1 = os.path.join(ROOT, "结果", "对比图", "new_06_ideal00_full.png")
fig.savefig(o1, dpi=105)
plt.close(fig)
print("saved", o1)

# ---- 1:1 局部对照（条纹中心）----
def centroid(a, blur=25, win=81, q=0.80):
    s = gaussian_filter(a, blur)
    mu = __import__("scipy.ndimage", fromlist=["uniform_filter"]).uniform_filter(s, win)
    mu2 = __import__("scipy.ndimage", fromlist=["uniform_filter"]).uniform_filter(s * s, win)
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    m = win
    sd[:m, :] = 0; sd[-m:, :] = 0; sd[:, :m] = 0; sd[:, -m:] = 0
    w = np.where(sd >= np.quantile(sd, q), sd, 0.0)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    t = w.sum()
    return int((w * yy).sum() / t), int((w * xx).sum() / t)


cy, cx = centroid(raw)
C = 280
y0 = max(0, min(raw.shape[0] - 2 * C, cy - C))
x0 = max(0, min(raw.shape[1] - 2 * C, cx - C))
cr = raw[y0:y0 + 2 * C, x0:x0 + 2 * C]
co = out[y0:y0 + 2 * C, x0:x0 + 2 * C]
cf = ref[y0:y0 + 2 * C, x0:x0 + 2 * C]

fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6))
for ax, (lab, im) in zip(axs, [("原始 1:1", cr), ("本方法 1:1", co), ("老师 1:1", cf)]):
    a, b = np.percentile(im, [1, 99])
    ax.imshow(np.clip(im, a, b), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=11)
    ax.axis("off")
fig.suptitle(f"ideal/00 —— 1:1 裁切 {2*C}x{2*C}（中心 {cy},{cx}）", fontsize=13)
fig.tight_layout()
o2 = os.path.join(ROOT, "结果", "对比图", "new_06_ideal00_crop.png")
fig.savefig(o2, dpi=105)
plt.close(fig)
print("saved", o2)
