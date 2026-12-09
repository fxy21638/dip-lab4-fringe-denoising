# -*- coding: utf-8 -*-
"""诊断并修复"浅灰斑块"：方向场噪声导致逐像素随机选核。

修法：方向在倍角表示上做空间平滑（cos2θ、sin2θ 各 G_σ 平滑），再算权重。
  对比：原方向 vs 平滑后方向（σ=8 / 16），看背景斑块是否消失。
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


def tensor_angle(x, sig=8.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sig); Jyy = gaussian_filter(gy * gy, sig)
    Jxy = gaussian_filter(gx * gy, sig)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def smooth_angle(th, sig):
    """在倍角表示上平滑方向场，解决"方向是 mod π 的循环量"不能直接平均的问题。"""
    c2 = gaussian_filter(np.cos(2 * th), sig)
    s2 = gaussian_filter(np.sin(2 * th), sig)
    return 0.5 * np.arctan2(s2, c2)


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

VAR = {}
for name, s in (("原方向", 0.0), ("方向平滑 σ=8", 8.0), ("方向平滑 σ=16", 16.0)):
    th = tensor_angle(m, 8.0)
    if s > 0:
        th = smooth_angle(th, s)
    cp = np.clip(m / amp, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    for _ in range(2):
        cf, sf = og(cp, th), og(sp, th)
        nn = np.hypot(cf, sf) + 1e-12
        cp, sp = cf / nn, sf / nn
    sc = np.percentile(np.abs(cp), 99)
    cp = np.clip(cp / max(sc, 1e-6), -1, 1)
    VAR[name] = 127.5 + 127.5 * cp
    # 背景区（低幅）的 std 越小说明斑块越少
    lowamp = amp < np.percentile(amp, 40)
    print(f"{name:14s} |cosφ|p99={sc:.3f}  背景区std={VAR[name][lowamp].std():6.2f}")

PN = [("原始", raw)] + [(k, v) for k, v in VAR.items()] + [("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.4 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    axs[0, c].imshow(np.clip(im[::4, ::4], 0, 255), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=9)
    axs[0, c].axis("off")
    axs[1, c].imshow(np.clip(im[400:800, 680:1080], 0, 255), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("方向场平滑（倍角域）—— 消掉背景浅灰斑块（统一 0-255）", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_23_anglesmooth.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
