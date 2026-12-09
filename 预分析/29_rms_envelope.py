# -*- coding: utf-8 -*-
"""Step 29: 用"局部 RMS"替代 HST 求包络，消除耳朵外侧的振铃尾。

对 m = a·cosφ：  ⟨m²⟩_local = a²/2   =>   a = sqrt(2·⟨m²⟩_local)
局部平均用高斯窗，没有长程核，因此不会像 exp(jθ) 那样拖出 1/r 尾巴。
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


def amp_local(m, sigma=8.0):
    """局部 RMS 包络：a = sqrt(2·G_σ(m²))。无长程核，无振铃。"""
    return np.sqrt(np.maximum(2.0 * gaussian_filter(m ** 2, sigma), 1.0))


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


def run(crop, amp_sigma=8.0, gate_k=0.6, iters=2, sig_long=12.0, sig_short=1.0):
    valid = clip_mask(crop)
    img_pf = masked_median(crop, valid, 3)
    bg = gaussian_filter(img_pf, 30.0)
    m = img_pf - bg

    amp = amp_local(m, amp_sigma)
    cos_p = np.clip(m / amp, -1.0, 1.0)
    sin_p = np.sqrt(np.clip(1.0 - cos_p ** 2, 0.0, 1.0))
    theta = structure_orientation(m)
    for _ in range(iters):
        cf = oriented_avg(cos_p, theta, sig_long=sig_long, sig_short=sig_short)
        sf = oriented_avg(sin_p, theta, sig_long=sig_long, sig_short=sig_short)
        nrm = np.hypot(cf, sf) + 1e-12
        cos_p, sin_p = cf / nrm, sf / nrm

    # 幅度门控：amp 远低于典型值处判为"无条纹"，直接回落到背景
    a_typ = float(np.percentile(amp, 90))
    gate = np.clip((amp - gate_k * a_typ) / (a_typ + 1e-9), 0.0, 1.0)
    gate = gaussian_filter(gate, 6.0)
    return bg + amp * cos_p * gate


for name in ("01", "5"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]
    panels = [("输入", crop), ("高斯 σ=4", gaussian_filter(crop, 4))]
    panels.append(("RMS包络 无门控", run(crop, gate_k=0.0)))
    for gk in (0.35, 0.6):
        panels.append((f"RMS包络 门控 k={gk:g}", run(crop, gate_k=gk)))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.4))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        lo, hi = np.percentile(im, [2, 98])
        ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp：用局部 RMS 替代 HST 求包络，消耳朵外侧振铃", fontsize=12)
    fig.tight_layout()
    outp = os.path.join(ROOT, "结果", "对比图", f"rmsamp_{name}.png")
    fig.savefig(outp, dpi=110)
    plt.close(fig)
    print(f"{name}.bmp saved")
