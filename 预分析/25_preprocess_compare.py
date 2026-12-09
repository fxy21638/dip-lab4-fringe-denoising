# -*- coding: utf-8 -*-
"""Step 25: 旧流水线（无预处理） vs 新流水线（P1-P6 预处理 + 掩膜 WFF）。

在 5.bmp（21% 截断，最坏）和 01.bmp（5% 截断）上各出 5 格对比。
"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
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
from common.metrics import noise_sigma_white
from common.preprocess import preprocess, masked_conv, clip_mask
from wff import gabor_bank

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def wff_masked(m, valid, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
               sigma_factor=3.0, power=4.0, w_sigma=4.0,
               gate_a=8.0, gate_k=2.0, pad=64):
    """掩膜版 WFF：每个 Gabor 响应用归一化卷积，权重空间平滑，置信度门控。"""
    a = np.where(valid, m.astype(np.float64), 0.0)
    v = valid.astype(np.float64)
    a = a - a[v > 0].mean()
    ap = np.pad(a, pad, mode="reflect")
    vp = np.pad(v, pad, mode="reflect")
    shape = ap.shape
    F = np.fft.fft2(ap)

    numer = np.zeros(shape, np.complex128)
    denom = np.zeros(shape, np.float64)

    for ker, size, T, th in gabor_bank(periods, n_orient, sigma_factor):
        k = np.zeros(shape, np.complex128)
        k2 = np.zeros(shape, np.float64)
        kh, kw = ker.shape
        k[:kh, :kw] = ker
        k2[:kh, :kw] = np.abs(ker)
        dy, dx = -(kh // 2), -(kw // 2)
        k = np.roll(k, (dy, dx), axis=(0, 1))
        k2 = np.roll(k2, (dy, dx), axis=(0, 1))
        # 归一化卷积：分子除分母，抵消截断空洞
        num_c = np.fft.ifft2(F * np.fft.fft2(k))
        den_c = np.fft.ifft2(np.fft.fft2(vp) * np.fft.fft2(k2))
        c = num_c / np.maximum(den_c, 1e-6)
        w = np.abs(c) ** power
        w = gaussian_filter(w.real, w_sigma)
        numer += w * c
        denom += w

    z = (numer / (denom + 1e-12))[pad:-pad, pad:-pad]
    fringe = 2.0 * np.real(z)
    amp = 2.0 * np.abs(z)
    amp_s = gaussian_filter(amp, gate_a)
    t = gate_k * float(np.percentile(amp_s, 50))
    gate = amp_s ** 2 / (amp_s ** 2 + t ** 2 + 1e-12)
    return fringe * gate


def old_pipeline(crop):
    bg = gaussian_filter(crop, 25.0)
    m = crop - bg
    # 旧版：无预处理、无门控、sf=6/p=8
    a = m.astype(np.float64) - m.mean()
    ap = np.pad(a, 64, mode="reflect")
    shape = ap.shape
    F = np.fft.fft2(ap)
    numer = np.zeros(shape, np.complex128)
    denom = np.zeros(shape, np.float64)
    for ker, size, T, th in gabor_bank((12, 18, 26, 36, 50, 70), 8, 6.0):
        k = np.zeros(shape, np.complex128)
        kh, kw = ker.shape
        k[:kh, :kw] = ker
        k = np.roll(k, (-(kh // 2), -(kw // 2)), axis=(0, 1))
        c = np.fft.ifft2(F * np.fft.fft2(k))
        w = np.abs(c) ** 8.0
        numer += w * c
        denom += w
    z = (numer / (denom + 1e-12))[64:-64, 64:-64]
    return bg + 2.0 * np.real(z)


for name in ("5", "01"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]

    pre = preprocess(crop, med_k=3, bg_sigma=30.0)
    new = pre["bg"] + wff_masked(pre["m"], pre["valid"])
    # 截断区回填：用新结果的局部均值（简单但有效）
    filled = np.where(pre["valid"], new, gaussian_filter(new, 6.0))

    panels = [
        ("输入", crop),
        ("高斯 σ=4", gaussian_filter(crop, 4)),
        ("旧流水线（无预处理）", old_pipeline(crop)),
        ("预处理+掩膜WFF", new),
        ("+截断区回填", filled),
    ]
    print(f"\n=== {name}.bmp 截断比例 {100*pre['clip_frac']:.1f}% ===")
    for lab, im in panels:
        print(f"  {lab:24s} σ白={noise_sigma_white(im):8.2f}")

    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        lo, hi = np.percentile(im, [2, 98])
        ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp {2*c}x{2*c}：预处理有无的对比（截断 {100*pre['clip_frac']:.1f}%）", fontsize=12)
    fig.tight_layout()
    outp = os.path.join(ROOT, "结果", "对比图", f"preprocess_{name}.png")
    fig.savefig(outp, dpi=110)
    plt.close(fig)
    print("  saved", outp)

