# -*- coding: utf-8 -*-
"""Step 26: 补齐真正缺失的预处理 —— 局部幅度归一化（HST 包络）。

之前的问题：门控阈值是全场同一个绝对灰阶，而条纹幅度中心 vs 边缘差数倍，
于是 5.bmp 被门控削成一块斑。
修法：用 Hilbert 螺旋变换求包络 amp，把 m/amp 归一化成单位振幅场再滤波，
门控与阈值都变成尺度无关。

流水线：
  P1 截断掩膜
  P2 掩膜中值预滤 (3x3)
  P3 背景 = 慢变高斯
  P4 m = 预滤 - 背景
  P5 HST -> amp（平滑）；u = m/amp            <-- 关键，之前缺失
  P6 WFF 作用在 u 上（掩膜归一化卷积 + 权重平滑）
  P7 重建 = 背景 + amp * 2Re(z_u) * gate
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

from common.io_preprocess import read_bmp, hilbert_spiral
from common.metrics import noise_sigma_white
from common.preprocess import clip_mask, masked_median
from wff import gabor_bank

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def wff_complex(u, valid, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
                sigma_factor=5.0, power=4.0, w_sigma=4.0, pad=64):
    a = np.where(valid, u.astype(np.float64), 0.0)
    v = valid.astype(np.float64)
    a = a - a[v > 0].mean()
    ap = np.pad(a, pad, mode="reflect")
    vp = np.pad(v, pad, mode="reflect")
    shape = ap.shape
    F = np.fft.fft2(ap)
    Fv = np.fft.fft2(vp)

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
        c = np.fft.ifft2(F * np.fft.fft2(k)) / np.maximum(
            np.fft.ifft2(Fv * np.fft.fft2(k2)), 1e-6)
        w = gaussian_filter((np.abs(c) ** power).real, w_sigma)
        numer += w * c
        denom += w
    return (numer / (denom + 1e-12))[pad:-pad, pad:-pad]


def pipeline(crop, med_k=3, bg_sigma=30.0, amp_sigma=8.0,
             sigma_factor=5.0, power=4.0, gate_k=0.35):
    valid = clip_mask(crop)
    img_pf = masked_median(crop, valid, med_k)
    bg = gaussian_filter(img_pf, bg_sigma)
    m = img_pf - bg
    z = hilbert_spiral(m)
    amp = gaussian_filter(2.0 * np.abs(z), amp_sigma)
    amp = np.maximum(amp, 1.0)
    u = np.clip(m / amp, -2.0, 2.0)
    zu = wff_complex(u, valid, sigma_factor=sigma_factor, power=power)
    gate_u = np.clip(np.abs(zu) / gate_k, 0.0, 1.0) ** 2
    fringe = amp * 2.0 * np.real(zu) * gate_u
    return bg + fringe


for name in ("5", "01", "3"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]
    clipf = 100 * (1 - clip_mask(crop).mean())

    panels = [("输入", crop), ("高斯 σ=4", gaussian_filter(crop, 4))]
    for sf, gk in ((5.0, 0.35), (6.0, 0.35), (5.0, 0.2)):
        out = pipeline(crop, sigma_factor=sf, gate_k=gk)
        panels.append((f"归一化WFF sf={sf:g} k={gk:g}", out))

    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        lo, hi = np.percentile(im, [2, 98])
        ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp：加幅度归一化（HST）后的 WFF（截断 {clipf:.1f}%）", fontsize=12)
    fig.tight_layout()
    outp = os.path.join(ROOT, "结果", "对比图", f"normalized_{name}.png")
    fig.savefig(outp, dpi=110)
    plt.close(fig)
    print(f"{name}.bmp  saved {outp}")
