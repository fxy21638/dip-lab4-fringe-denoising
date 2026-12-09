# -*- coding: utf-8 -*-
"""Step 27: 按 Aebischer & Waldner (1999) 的路线实现 —— 方向各向异性平均。

与之前 Gabor 方案的本质区别
---------------------------
Gabor 核 = 高斯窗 × exp(j(ξx+ηy))  —— 带调制，在纯噪声区会"选错频率"，
           表现为蠕虫/拼布。
方向平均核 = 沿条纹方向长、跨条纹方向短的高斯 —— **零频、无调制**，
           只做"沿脊平均"，不会振荡，因此不会产生蠕虫。

流水线（文献标准组合）
  1. 中值 3×3 预滤（压掉满量程白噪声 / 截断胡椒）
  2. 慢变背景 + 减背景
  3. HST 求包络，归一化成 cosφ
  4. sin/cos 双通道（Aebischer 的核心：保证 ±π 连续）
  5. 结构张量估方向 → 12 个方向核加权融合，迭代 2 次
  6. atan2 → 重建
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

from common.io_preprocess import read_bmp, hilbert_spiral
from common.metrics import noise_sigma_white
from common.preprocess import clip_mask, masked_median

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def oriented_avg(x, theta, n_ang=12, sig_long=8.0, sig_short=1.2, power=4.0):
    """按方向场 theta 做各向异性高斯平均（零频，无调制）。

    theta: 局部条纹方向（弧度，mod π）
    """
    R = int(np.ceil(3 * sig_long))
    ax = np.arange(-R, R + 1, dtype=float)
    Y, X = np.meshgrid(ax, ax, indexing="ij")
    acc = np.zeros_like(x, dtype=float)
    wsum = np.zeros_like(x, dtype=float)
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        # 旋转到条纹坐标系：沿条纹 u，跨条纹 v
        u = X * c + Y * s
        v = -X * s + Y * c
        ker = np.exp(-0.5 * (u ** 2 / sig_long ** 2 + v ** 2 / sig_short ** 2))
        ker /= ker.sum()
        resp = fftconvolve(x, ker, mode="same")
        # 该方向与局部方向的匹配度（方向是 mod π，用 cos2θ）
        m = (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** power
        acc += m * resp
        wsum += m
    return acc / (wsum + 1e-12)


def structure_orientation(x, sigma=6.0):
    """结构张量主方向。返回条纹走向 θ（mod π）。"""
    xs = gaussian_filter(x, sigma)
    gy, gx = np.gradient(xs)
    Jxx = gaussian_filter(gx * gx, sigma * 2)
    Jyy = gaussian_filter(gy * gy, sigma * 2)
    Jxy = gaussian_filter(gx * gy, sigma * 2)
    # 主特征向量角：梯度主方向；条纹走向 = 梯度方向 + 90°
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    return theta + np.pi / 2.0


def sct_oriented(crop, med_k=3, bg_sigma=30.0, iters=2,
                 sig_long=8.0, sig_short=1.2, n_ang=12):
    valid = clip_mask(crop)
    img_pf = masked_median(crop, valid, med_k)
    bg = gaussian_filter(img_pf, bg_sigma)
    m = img_pf - bg

    z = hilbert_spiral(m)
    amp = np.maximum(gaussian_filter(2.0 * np.abs(z), 10.0), 1.0)
    cos_p = np.clip(m / amp, -1.0, 1.0)
    sin_p = np.sqrt(np.clip(1.0 - cos_p ** 2, 0.0, 1.0))

    theta = structure_orientation(m)
    for _ in range(iters):
        cos_f = oriented_avg(cos_p, theta, n_ang, sig_long, sig_short)
        sin_f = oriented_avg(sin_p, theta, n_ang, sig_long, sig_short)
        norm = np.hypot(cos_f, sin_f) + 1e-12
        cos_p = cos_f / norm
        sin_p = sin_f / norm
    return bg + amp * cos_p


for name in ("5", "01", "3", "7"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]

    panels = [("输入", crop), ("高斯 σ=4", gaussian_filter(crop, 4))]
    for L, S in ((8.0, 1.2), (12.0, 1.0), (12.0, 1.8)):
        panels.append((f"方向平均 L={L:g} W={S:g}", sct_oriented(crop, sig_long=L, sig_short=S)))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        lo, hi = np.percentile(im, [2, 98])
        ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp：方向各向异性平均（Aebischer 路线） vs 各向同性高斯", fontsize=12)
    fig.tight_layout()
    outp = os.path.join(ROOT, "结果", "对比图", f"oriented_{name}.png")
    fig.savefig(outp, dpi=110)
    plt.close(fig)
    print(f"{name}.bmp saved")
