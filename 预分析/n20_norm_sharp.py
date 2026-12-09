# -*- coding: utf-8 -*-
"""归一化相位 → 锐化，看能不能拿到老师的"锋利"而不炸背景。ideal/00。"""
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


def usm(im, amount, radius):
    return im + amount * (im - gaussian_filter(im, radius))


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
th = orient(m)
cp = np.clip(m / amp, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn

base = 127.5 + 127.5 * cp
V = {"归一化": base,
     "+USM .6/2": usm(base, 0.6, 2.0),
     "+USM 1.2/1.5": usm(base, 1.2, 1.5),
     "+USM 2.0/1.0": usm(base, 2.0, 1.0)}

print(f"{'版本':16s}{'两端占比':>10}{'对比 std':>10}")
for k, v in V.items():
    a = np.clip(v, 0, 255)
    ext = 100 * (((a <= 2).mean()) + ((a >= 253).mean()))
    print(f"{k:16s}{ext:9.1f}%{a.std():10.2f}")
a = np.clip(ref, 0, 255)
print(f"{'老师 00-1':16s}{100*(((a<=2).mean())+((a>=253).mean())):9.1f}%{a.std():10.2f}")

for k, v in V.items():
    Image.fromarray(np.clip(v, 0, 255).astype(np.uint8), "L").save(
        os.path.join(OUTDIR, "ideal00_norm_" + k.replace(" ", "_").replace("/", "-") + ".png"))

PN = [("原始", raw)] + [(k, v) for k, v in V.items()] + [("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.2 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    s = im[::4, ::4]
    axs[0, c].imshow(np.clip(s, 0, 255), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=9)
    axs[0, c].axis("off")
    axs[1, c].imshow(np.clip(im[400:800, 680:1080], 0, 255), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("归一化相位 → 逐级锐化（统一 0-255 显示）—— ideal/00", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_20_norm_sharp.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
