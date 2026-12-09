# -*- coding: utf-8 -*-
"""按建议试：中值之后加均值（不同核大小），看灰斑能否去掉、条纹损失多少。

预滤对比：med3 / med3+mean5 / med3+mean9 / med3+mean15 / med3+mean25
其余流水线不变（方向10/1.2、迭代1、ROI无关、USM0）。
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
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
TASK = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")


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


def og(x, th, big=10.0, small=1.2, n=16):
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


def run(raw, mean_k=0):
    med = median_filter(raw, size=3)
    if mean_k > 0:
        med = uniform_filter(med, size=mean_k)
    bg = gaussian_filter(med, 30.0)
    m = med - bg
    th = tensor_angle(gaussian_filter(m, 6.0), 8.0)
    C = float(np.percentile(np.abs(m), 99.5))
    cp = np.clip(m / C, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp = cf / nn
    amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
    lo, hi = np.percentile(amp_bp, 50), np.percentile(amp_bp, 80)
    g = gaussian_filter(np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0.0, 1.0), 15.0)
    return np.clip(g * (127.5 + 127.5 * cp) + (1 - g) * bg, 0, 255)


def disp(x):
    m = float(np.median(x))
    return np.clip((x - (m - 75)) / 150.0 * 255.0, 0, 255)


KS = [0, 5, 9, 15, 25]
res = {}
for n, folder in (("00", IDEAL), ("10", TASK)):
    raw = load(os.path.join(folder, n + ".bmp"))
    res[n] = {k: run(raw, k) for k in KS}
    for k in KS:
        # 背景块（左上）+ 条纹块
        print(f"{n} mean_k={k:2d}: 背景std={res[n][k][60:360,60:360].std():6.2f}  "
              f"条纹区std={res[n][k][400:800,700:1100].std():6.2f}")

fig, axs = plt.subplots(2 * len(res), len(KS), figsize=(3.2 * len(KS), 5.6 * len(res)))
r = 0
for n in res:
    for c, k in enumerate(KS):
        d = disp(res[n][k])
        axs[r, c].imshow(d[::4, ::4], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axs[r, c].set_title(f"{n}  mean_k={k}", fontsize=9)
        axs[r, c].axis("off")
    for c, k in enumerate(KS):
        d = disp(res[n][k])
        axs[r + 1, c].imshow(d[60:360, 60:360], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axs[r + 1, c].set_title("背景 1:1", fontsize=8)
        axs[r + 1, c].axis("off")
    r += 2
fig.suptitle("中值后加均值：均值核扫描（窗宽窗位显示）", fontsize=13)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_41_median_mean.png")
fig.savefig(o, dpi=105)
plt.close(fig)
print("saved", o)
