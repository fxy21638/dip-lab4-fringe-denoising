# -*- coding: utf-8 -*-
"""用方向相干度做门控，消掉归一化后的浅灰斑块。ideal/00。

相干度 coh = (λ1−λ2)/(λ1+λ2)（结构张量）
  条纹区：方向一致 → coh 高
  灰斑/噪声区：方向随机 → coh 低
输出 = 127.5 + 127.5·cosφ·gate，gate 由 coh 平滑得到 → 背景回落到均匀中灰。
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


def tensor(x, sig=8.0):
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
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
th, coh = tensor(m, 8.0)
cp = np.clip(m / amp, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn
s = np.percentile(np.abs(cp), 99)
cp = np.clip(cp / max(s, 1e-6), -1, 1)

print(f"|cosφ| p99 = {s:.3f}   coh: p50={np.median(coh):.3f} p80={np.percentile(coh,80):.3f} p95={np.percentile(coh,95):.3f}")

# 带限幅度：背景低频起伏被频带滤掉，只留条纹频段能量
F = np.fft.fft2(m)
fy = np.fft.fftfreq(m.shape[0])[:, None]; fx = np.fft.fftfreq(m.shape[1])[None, :]
rr = np.hypot(fy, fx)
m_bp = np.real(np.fft.ifft2(F * ((rr >= 0.008) & (rr <= 0.12))))
amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(m_bp ** 2, 10.0), 1e-6))
print(f"amp_bp: p40={np.percentile(amp_bp,40):.1f} p60={np.percentile(amp_bp,60):.1f} p80={np.percentile(amp_bp,80):.1f}")

V = {}
for plo, phi in ((40, 70), (50, 80), (60, 85)):
    lo = np.percentile(amp_bp, plo); hi = np.percentile(amp_bp, phi)
    g = np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    g = gaussian_filter(g, 6.0)
    V[f"门控 amp_bp {plo}-{phi}"] = 127.5 + 127.5 * cp * g
    print(f"  p{plo}-p{phi}: gate>0.5 占比 {100*(g>0.5).mean():.1f}%")

PN = [("原始", raw), ("归一化(无门控)", 127.5 + 127.5 * cp)] + \
     [(k, v) for k, v in V.items()] + [("老师 00-1", ref)]

fig, axs = plt.subplots(2, len(PN), figsize=(3.3 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    axs[0, c].imshow(np.clip(im[::4, ::4], 0, 255), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=8.5)
    axs[0, c].axis("off")
    axs[1, c].imshow(np.clip(im[400:800, 680:1080], 0, 255), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("方向相干度门控：把背景的浅灰斑块压掉（统一 0-255）—— ideal/00", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_22_cohgate.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)

