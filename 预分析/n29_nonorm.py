# -*- coding: utf-8 -*-
"""去掉归一化 / 改成常数归一化的三种做法，对比 ideal/00。

A 纯强度：bg + 方向滤波(m)               —— 完全不做归一化
B 常数归一化：cp = clip(m/C, ±1)，C 为全局常数，再 SCT 迭代2
      背景里 m 很小 → cp≈0 → 中灰，不会被放大成 ±1
C 现状（门控归一化，作为对照）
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
th = tensor_angle(m, 8.0)

# A 纯强度方向滤波
A = bg + og(m, th)

# B 常数归一化 + SCT 迭代2
C = float(np.percentile(np.abs(m), 99.5))
cp = np.clip(m / C, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn
B_norm = 127.5 + 127.5 * cp          # 显示形态
B_intr = bg + C * cp                 # 强度形态

# C 现状：门控归一化
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
cp2 = np.clip(m / amp, -1, 1); sp2 = np.sqrt(np.clip(1 - cp2 ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cp2, th), og(sp2, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp2, sp2 = cf / nn, sf / nn
sc = np.percentile(np.abs(cp2), 99); cp2 = np.clip(cp2 / max(sc, 1e-6), -1, 1)
amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
lo, hi = np.percentile(amp_bp, 50), np.percentile(amp_bp, 80)
g = gaussian_filter(np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0, 1), 15.0)
Cg = g * (127.5 + 127.5 * cp2) + (1 - g) * bg

print(f"常数 C = {C:.1f}   |m|p99.5")
for tag, im in (("A 纯强度", A), ("B 常数归一化(显示)", B_norm),
                ("B 常数归一化(强度)", B_intr), ("C 门控归一化", Cg)):
    print(f"  {tag:22s} std={im.std():6.2f}")

Image.fromarray(np.clip(B_norm, 0, 255).astype(np.uint8), "L").save(
    os.path.join(OUTDIR, "ideal00_const_norm.png"))

PN = [("原始", raw), ("A 纯强度(无归一化)", A), ("B 常数归一化·显示", B_norm),
      ("B 常数归一化·强度", B_intr), ("C 门控归一化", Cg), ("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.2 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    axs[0, c].imshow(np.clip(im[::4, ::4], 0, 255), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=8.5)
    axs[0, c].axis("off")
    axs[1, c].imshow(np.clip(im[400:800, 680:1080], 0, 255), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("去归一化 vs 常数归一化 vs 门控归一化 —— ideal/00，统一 0-255", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_29_nonorm.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
