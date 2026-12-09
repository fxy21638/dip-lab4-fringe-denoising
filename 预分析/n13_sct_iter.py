# -*- coding: utf-8 -*-
"""修正后的 SCT 域迭代：跑 ideal/00，比 1/2/4 次迭代。"""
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


def orient(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma); Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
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


def sct_iter(m, th, amp, iters, big=20.0, small=1.5):
    cp = np.clip(m / amp, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    for _ in range(iters):
        cf = og(cp, th, big, small)
        sf = og(sp, th, big, small)
        nn = np.hypot(cf, sf) + 1e-12
        cp, sp = cf / nn, sf / nn
    return cp


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
th = orient(m)

res = {}
for it in (1, 2, 4):
    cp = sct_iter(m, th, amp, it)
    res[it] = bg + amp * cp
    p1, p99 = np.percentile(res[it], [1, 99])
    Image.fromarray(np.clip((res[it] - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8), "L") \
        .save(os.path.join(OUTDIR, f"ideal00_sct_iter{it}.png"))

PN = [("原始 00", raw)] + [(f"SCT 迭代{it}", res[it]) for it in (1, 2, 4)] + [("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.2 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    s = im[::4, ::4]
    a, b = np.percentile(s, [1, 99])
    axs[0, c].imshow(np.clip(s, a, b), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=9.5)
    axs[0, c].axis("off")
    cr = im[400:800, 680:1080]
    a, b = np.percentile(cr, [1, 99])
    axs[1, c].imshow(np.clip(cr, a, b), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("ideal/00 —— SCT 域迭代（重归一化，不作幅度衰减）上=全图 下=1:1", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_13_sct_iter.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
