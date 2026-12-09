# -*- coding: utf-8 -*-
"""Step 31: 分区混合 —— 条纹区用方向平均（保细环），背景区用各向同性高斯（消漩涡）。

这是把 bench 里三个观察合起来：
  gauss4         背景最干净，但核心细环糊
  med3_oriented  核心细环清楚，但背景有灰白漩涡
  → 按"有无条纹"分区，各取所长
分区依据：带通包络 amp（局部 RMS）的归一化值，经平滑后做成软权重。
"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.io_preprocess import read_bmp
from common.metrics import bandpass
from common.preprocess import clip_mask, masked_median

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def oriented_avg(x, theta, n_ang=12, sig_long=12.0, sig_short=1.0, power=4.0):
    R = int(np.ceil(3 * sig_long))
    ax = np.arange(-R, R + 1, dtype=float)
    Y, X = np.meshgrid(ax, ax, indexing="ij")
    acc = np.zeros_like(x); wsum = np.zeros_like(x)
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = X * c + Y * s
        v = -X * s + Y * c
        ker = np.exp(-0.5 * (u ** 2 / sig_long ** 2 + v ** 2 / sig_short ** 2))
        ker /= ker.sum()
        resp = fftconvolve(x, ker, mode="same")
        w = (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** power
        acc += w * resp; wsum += w
    return acc / (wsum + 1e-12)


def structure_orientation(x, sigma=6.0):
    xs = gaussian_filter(x, sigma)
    gy, gx = np.gradient(xs)
    Jxx = gaussian_filter(gx * gx, sigma * 2)
    Jyy = gaussian_filter(gy * gy, sigma * 2)
    Jxy = gaussian_filter(gx * gy, sigma * 2)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def hybrid(img, amp_sigma=8.0, lo=0.25, hi=0.6, sig_long=12.0, sig_short=1.0):
    v = clip_mask(img)
    pf = masked_median(img, v, 3)
    bg = gaussian_filter(pf, 30.0)
    m = pf - bg
    m_bp = bandpass(m, 0.008, 0.12)
    amp = np.sqrt(np.maximum(2.0 * gaussian_filter(m_bp ** 2, amp_sigma), 1.0))
    a_ref = float(np.percentile(amp, 95))
    t = amp / (a_ref + 1e-9)
    w = np.clip((t - lo) / (hi - lo), 0.0, 1.0)      # 0=背景, 1=条纹区
    w = gaussian_filter(w, 5.0)

    out_iso = gaussian_filter(m, 4.0)                 # 背景：各向同性
    th = structure_orientation(m_bp)
    out_dir = oriented_avg(m, th, sig_long=sig_long, sig_short=sig_short)  # 条纹区：方向
    return bg + w * out_dir + (1.0 - w) * out_iso


for name in ("01", "5", "9"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]
    panels = [
        ("输入", crop),
        ("高斯 σ=4", gaussian_filter(crop, 4)),
        ("中值3+高斯", gaussian_filter(masked_median(crop, clip_mask(crop), 3), 4)),
        ("方向平均(全域)", hybrid(crop, lo=-1e9, hi=-1e9 + 1)),   # 全 w=1
        ("分区混合", hybrid(crop)),
    ]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        p2, p98 = np.percentile(im, [2, 98])
        ax.imshow(np.clip(im, p2, p98), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp：分区混合（条纹区方向平均 / 背景区各向同性）", fontsize=12)
    fig.tight_layout()
    outp = os.path.join(ROOT, "结果", "对比图", f"hybrid_{name}.png")
    fig.savefig(outp, dpi=110)
    plt.close(fig)
    print(f"{name}.bmp saved")
