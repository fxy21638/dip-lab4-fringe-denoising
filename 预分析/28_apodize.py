# -*- coding: utf-8 -*-
"""Step 28: 螺旋相位滤波器的振铃（条带）与窗函数修正。

问题：HST 核 H(f)=exp(jθ) 幅度恒为 1、在直流处相位不连续 —— 理想滤波器，
      逆变换后产生长程振铃，表现为条带。
修法：给 H(f) 乘平滑幅度窗（apodization）
      W(r) = [1 - exp(-(r/r0)^2)] * exp(-(r/r1)^2)
      前者去掉直流奇点，后者让高频平滑滚降（高斯型，无振铃）。
另外把 cosφ 的硬截断换成软饱和，避免台阶。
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
from common.preprocess import clip_mask, masked_median

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def spiral_hst(m, r0=0.0, r1=0.0, pad=64):
    """带幅度窗的 Hilbert 螺旋变换。r0=直流切除半径，r1=高频滚降尺度（0=不滚降）。"""
    p = np.pad(m, pad, mode="reflect")
    H, W = p.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    r = np.hypot(fy, fx)
    theta = np.arctan2(fy, fx)
    win = np.ones_like(r)
    if r0 > 0:
        win = win * (1.0 - np.exp(-(r / r0) ** 2))
    if r1 > 0:
        win = win * np.exp(-(r / r1) ** 2)
    z = np.fft.ifft2(np.fft.fft2(p) * np.exp(1j * theta) * win)
    return z[pad:-pad, pad:-pad]


def soft_clip(x, lo=-1.0, hi=1.0, k=0.15):
    """软饱和：在 [-1,1] 内近似线性，越界平滑压缩，避免台阶。"""
    return lo + (hi - lo) * (0.5 + 0.5 * np.tanh((x - (lo + hi) / 2) / (k * (hi - lo) / 2)))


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
        m = (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** power
        acc += m * resp; wsum += m
    return acc / (wsum + 1e-12)


def structure_orientation(x, sigma=6.0):
    xs = gaussian_filter(x, sigma)
    gy, gx = np.gradient(xs)
    Jxx = gaussian_filter(gx * gx, sigma * 2)
    Jyy = gaussian_filter(gy * gy, sigma * 2)
    Jxy = gaussian_filter(gx * gy, sigma * 2)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def run(crop, r0, r1, soft=True, iters=2):
    valid = clip_mask(crop)
    img_pf = masked_median(crop, valid, 3)
    bg = gaussian_filter(img_pf, 30.0)
    m = img_pf - bg
    z = spiral_hst(m, r0=r0, r1=r1)
    amp = np.maximum(gaussian_filter(2 * np.abs(z), 10.0), 1.0)
    raw = m / amp
    cos_p = soft_clip(raw, -1, 1) if soft else np.clip(raw, -1, 1)
    sin_p = np.sqrt(np.clip(1.0 - cos_p ** 2, 0, 1))
    theta = structure_orientation(m)
    for _ in range(iters):
        cf = oriented_avg(cos_p, theta)
        sf = oriented_avg(sin_p, theta)
        nrm = np.hypot(cf, sf) + 1e-12
        cos_p, sin_p = cf / nrm, sf / nrm
    return bg + amp * cos_p


for name in ("01", "5"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]
    variants = [
        ("A 无窗(现状)", 0.0, 0.0, False),
        ("B 只去直流 r0=.02", 0.02, 0.0, True),
        ("C 去直流+高斯滚降 r1=.25", 0.02, 0.25, True),
        ("D C+更强滚降 r1=.15", 0.02, 0.15, True),
    ]
    panels = [("输入", crop), ("高斯 σ=4", gaussian_filter(crop, 4))]
    for lab, r0, r1, soft in variants:
        panels.append((lab, run(crop, r0, r1, soft)))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        lo, hi = np.percentile(im, [2, 98])
        ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=8.5)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp：螺旋核加窗（apodization）消条带", fontsize=12)
    fig.tight_layout()
    outp = os.path.join(ROOT, "结果", "对比图", f"apodize_{name}.png")
    fig.savefig(outp, dpi=110)
    plt.close(fig)
    print(f"{name}.bmp saved")
