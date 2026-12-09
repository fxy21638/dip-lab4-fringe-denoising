# -*- coding: utf-8 -*-
"""门控版修正：背景回落到平滑背景 bg（而不是常数 127.5），消除剪切边界。

out = gate·(127.5 + 127.5·cosφ) + (1-gate)·bg
  gate=1 处：归一化相位（条纹满对比）
  gate=0 处：平滑背景（保留真实明暗，不放大噪声）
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


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
th = tensor_angle(m, 8.0)
cp = np.clip(m / amp, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn
sc = np.percentile(np.abs(cp), 99)
cp = np.clip(cp / max(sc, 1e-6), -1, 1)

amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
V = {}
for tag, (plo, phi, gs) in (("p50-80 σ6", (50, 80, 6.0)),
                            ("p50-80 σ15", (50, 80, 15.0)),
                            ("p60-88 σ15", (60, 88, 15.0))):
    lo, hi = np.percentile(amp_bp, plo), np.percentile(amp_bp, phi)
    g = np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    g = gaussian_filter(g, gs)
    out = g * (127.5 + 127.5 * cp) + (1 - g) * bg
    V[tag] = out
    print(f"{tag}: gate>0.5={100*(g>0.5).mean():5.1f}%")

Image.fromarray(np.clip(V["p50-80 σ15"], 0, 255).astype(np.uint8), "L").save(
    os.path.join(OUTDIR, "ideal00_gated_bg.png"))

PN = [("原始", raw), ("无门控(有灰斑)", 127.5 + 127.5 * cp)] + \
     [(k, v) for k, v in V.items()] + [("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.3 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    axs[0, c].imshow(np.clip(im[::4, ::4], 0, 255), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=8.5)
    axs[0, c].axis("off")
    axs[1, c].imshow(np.clip(im[400:800, 680:1080], 0, 255), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("门控版：背景回落到平滑背景 bg（而非常数灰）—— ideal/00", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_28_gated_bg.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
