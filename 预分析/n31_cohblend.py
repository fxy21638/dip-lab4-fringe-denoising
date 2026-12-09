# -*- coding: utf-8 -*-
"""消除背景"毛发状纹理"：按相干度在 方向核 ↔ 各向同性 之间混合。

关键：相干度必须在**预平滑后**的图像上算，否则噪声主导梯度，相干度处处很低。
  out = coh·(方向核结果) + (1−coh)·(各向同性 σ=4 结果)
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


def tensor(x, sig):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sig); Jyy = gaussian_filter(gy * gy, sig)
    Jxy = gaussian_filter(gx * gy, sig)
    tmp = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy ** 2, 0))
    l1 = 0.5 * (Jxx + Jyy + tmp); l2 = 0.5 * (Jxx + Jyy - tmp)
    coh = (l1 - l2) / (l1 + l2 + 1e-12)
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    return th, coh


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


raw = load(os.path.join(IDEAL, "00.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg

# 预平滑后再算张量（关键）
mp = gaussian_filter(m, 6.0)
th, coh = tensor(mp, 8.0)
print(f"coh: p50={np.median(coh):.3f} p80={np.percentile(coh,80):.3f} "
      f"p95={np.percentile(coh,95):.3f} max={coh.max():.3f}")

iso = gaussian_filter(m, 4.0)
dirn = og(m, th, 20.0, 1.5)

V = {}
V["纯方向(原)"] = bg + dirn
for lo, hi in ((0.10, 0.35), (0.15, 0.45), (0.20, 0.55)):
    c = np.clip((coh - lo) / (hi - lo), 0.0, 1.0)
    c = gaussian_filter(c, 8.0)
    V[f"混合 coh {lo:.2f}-{hi:.2f}"] = bg + c * dirn + (1 - c) * iso
    r = V[f"混合 coh {lo:.2f}-{hi:.2f}"]
    lowc = coh < np.percentile(coh, 50)
print()

PATCH = [(60, 60), (950, 1500)]
S = 260
cols = list(V.keys())
fig, axs = plt.subplots(len(PATCH) + 1, len(cols), figsize=(3.5 * len(cols), 3.4 * (len(PATCH) + 1)))
for c, k in enumerate(cols):
    im = V[k]
    for r, (y0, x0) in enumerate(PATCH):
        axs[r, c].imshow(np.clip(im[y0:y0 + S, x0:x0 + S], 0, 255), cmap="gray", interpolation="nearest")
        axs[r, c].set_title(f"{k}  背景(y={y0})", fontsize=8.5)
        axs[r, c].axis("off")
    axs[2, c].imshow(np.clip(im[300:700, 500:900], 0, 255), cmap="gray", interpolation="nearest")
    axs[2, c].set_title(f"{k}  条纹区", fontsize=8.5)
    axs[2, c].axis("off")
fig.suptitle("按相干度混合方向核/各向同性 —— 消背景毛发纹理，保条纹", fontsize=12.5)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_31_cohblend.png")
fig.savefig(o, dpi=105)
plt.close(fig)
print("saved", o)

# 量化：背景块的 std / 条纹块的 std
for k in cols:
    im = V[k]
    b1 = im[60:320, 60:320].std()
    b2 = im[950:1210, 1500:1760].std()
    f = im[300:700, 500:900].std()
    print(f"  {k:24s} 背景std={b1:5.2f}/{b2:5.2f}  条纹std={f:6.2f}")
