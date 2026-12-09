# -*- coding: utf-8 -*-
"""Step 22: 门控要用"平滑后的幅度"算，否则门控自己变成椒盐。

step 21 的教训：A=2|z| 是逐像素估计，噪声大，直接拿它做 Wiener 门控
会在背景里产生黑白点。修法：先把 A 高斯平滑（σ_a），再门控；
并额外提供"背景直接置为估计背景"的变体（条纹幅度低于阈值处）。
"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "代码"))
sys.path.insert(0, os.path.join(ROOT, "代码", "传统方法"))

from common.io_preprocess import read_bmp
from wff import gabor_bank


def wff_z(m, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
          sigma_factor=6.0, power=8.0, w_sigma=4.0, pad=64):
    """返回 (2Re(z), 2|z|, 有效窗长) —— 只用一次卷积，供多种门控复用。"""
    a = m.astype(np.float64) - m.mean()
    ap = np.pad(a, pad, mode="reflect")
    shape = ap.shape
    F = np.fft.fft2(ap)
    numer = np.zeros(shape, np.complex128)
    denom = np.zeros(shape, np.float64)
    for ker, size, T, th in gabor_bank(periods, n_orient, sigma_factor):
        k = np.zeros(shape, np.complex128)
        kh, kw = ker.shape
        k[:kh, :kw] = ker
        k = np.roll(k, (-(kh // 2), -(kw // 2)), axis=(0, 1))
        c = np.fft.ifft2(F * np.fft.fft2(k))
        w = np.abs(c) ** power
        if w_sigma > 0:
            w = gaussian_filter(w.real, w_sigma)
        numer += w * c
        denom += w
    z = (numer / (denom + 1e-12))[pad:-pad, pad:-pad]
    return 2.0 * np.real(z), 2.0 * np.abs(z)


name = "01"
full = read_bmp(os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像",
                             "待处理图像", name + ".bmp"))
H, W = full.shape
cy, cx = int(H * 0.45), int(W * 0.50)
c = 300
crop = full[cy - c:cy + c, cx - c:cx + c]
bg = gaussian_filter(crop, 25.0)
m = crop - bg

fringe_raw, amp = wff_z(m)
print(f"amp: 中位 {np.median(amp):.2f}, p10 {np.percentile(amp, 10):.2f}, p90 {np.percentile(amp, 90):.2f}")

imgs = [("输入", crop), ("无门控", fringe_raw)]

for sa, k in ((5.0, 2.0), (8.0, 2.0), (8.0, 1.5)):
    amp_s = gaussian_filter(amp, sa)
    t = k * float(np.percentile(amp_s, 50))
    gate = amp_s ** 2 / (amp_s ** 2 + t ** 2 + 1e-12)
    out = fringe_raw * gate
    imgs.append((f"平滑A σ={sa:g} k={k:g}", out))
    bgm = gate < 0.05
    print(f"  平滑A σ={sa:g} k={k:g}: 背景占比 {100*bgm.mean():5.1f}%  "
          f"背景 std {out[bgm].std() if bgm.sum()>1000 else float('nan'):.3f}  "
          f"前景 std {out[~bgm].std() if (~bgm).sum()>1000 else float('nan'):.2f}")

# 变体：低幅区直接压平到背景（背景完全干净）
amp_s = gaussian_filter(amp, 8.0)
t = 1.5 * float(np.percentile(amp_s, 50))
soft = np.clip((amp_s - t) / (t + 1e-9), 0.0, 1.0)
out_flat = fringe_raw * (soft ** 2)
imgs.append(("低幅区压平", out_flat))

fig, axs = plt.subplots(1, len(imgs), figsize=(3.8 * len(imgs), 4.3))
for ax, (lab, im) in zip(np.atleast_1d(axs), imgs):
    lo, hi = np.percentile(im, [2, 98])
    ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle(f"{name}.bmp 600x600：用平滑后的幅度做门控（各自 p2-p98 显示）", fontsize=12)
fig.tight_layout()
outp = os.path.join(ROOT, "结果", "对比图", "wff_gating_v2.png")
fig.savefig(outp, dpi=110)
plt.close(fig)
print("saved", outp)
