# -*- coding: utf-8 -*-
"""最终版跑 ideal/00：全图 + 4 处 1:1 局部（背景x2 / 孔径边缘 / 条纹核心）。"""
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


def final(raw):
    med = median_filter(raw, size=3)
    bg = gaussian_filter(med, 30.0)
    m = med - bg
    th = tensor_angle(gaussian_filter(m, 6.0), 8.0)
    C = float(np.percentile(np.abs(m), 99.5))
    cp = np.clip(m / C, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    for _ in range(2):
        cf, sf = og(cp, th), og(sp, th)
        nn = np.hypot(cf, sf) + 1e-12
        cp, sp = cf / nn, sf / nn
    amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
    lo, hi = np.percentile(amp_bp, 50), np.percentile(amp_bp, 80)
    g = gaussian_filter(np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0.0, 1.0), 15.0)
    out = g * (127.5 + 127.5 * cp) + (1 - g) * bg
    return np.clip(out, 0, 255), g


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
out, g = final(raw)
Image.fromarray(out.astype(np.uint8), "L").save(os.path.join(OUTDIR, "ideal00_FINAL.png"))
print(f"gate>0.5 占比 {100*(g>0.5).mean():.1f}%")

patches = [("背景·左上", 60, 60), ("背景·右下", 950, 1500),
           ("孔径边缘", 300, 700), ("条纹核心", 380, 900)]
S = 300
fig = plt.figure(figsize=(17, 10.5))
gs = fig.add_gridspec(2, 4)
ax = fig.add_subplot(gs[0, :])
ax.imshow(out, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
ax.set_title("最终结果 · 全图（0-255，不拉伸）", fontsize=12)
ax.axis("off")
for i, (lab, y0, x0) in enumerate(patches):
    a1 = fig.add_subplot(gs[1, i])
    a1.imshow(out[y0:y0 + S, x0:x0 + S], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    a1.set_title(f"{lab} 1:1", fontsize=10)
    a1.axis("off")
fig.suptitle("ideal/00 —— 门控归一化最终版", fontsize=14)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_33_FINAL_00.png")
fig.savefig(o, dpi=100)
plt.close(fig)
print("saved", o)
