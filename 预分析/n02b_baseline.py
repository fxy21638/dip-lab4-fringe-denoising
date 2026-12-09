# -*- coding: utf-8 -*-
"""重新开始 · 第二步修正：用"条纹能量质心"定位，而不是"局部标准差最大点"。

局部 std 的峰落在条纹最密处（通常在图案下缘），所以裁切偏。
改用质心：先算重模糊后的局部 std 图，取高于阈值的区域的重心。
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def energy_map(a, blur=25, win=81):
    s = gaussian_filter(a, blur)
    mu = uniform_filter(s, win)
    mu2 = uniform_filter(s * s, win)
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    m = win
    sd[:m, :] = 0; sd[-m:, :] = 0; sd[:, :m] = 0; sd[:, -m:] = 0
    return sd


def centroid_center(sd, q=0.80):
    thr = np.quantile(sd, q)
    w = np.where(sd >= thr, sd, 0.0)
    H, W = sd.shape
    yy, xx = np.mgrid[0:H, 0:W]
    tot = w.sum()
    return int((w * yy).sum() / tot), int((w * xx).sum() / tot)


def shrink(a, f=4):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


for name in ("01", "10"):
    a = load(os.path.join(BASE, name + ".bmp"))
    sd = energy_map(a)
    cy, cx = centroid_center(sd)
    C = 300
    y0 = max(0, min(a.shape[0] - 2 * C, cy - C))
    x0 = max(0, min(a.shape[1] - 2 * C, cx - C))
    crop = a[y0:y0 + 2 * C, x0:x0 + 2 * C]
    print(f"{name}.bmp 质心=({cy},{cx}) 裁切 y0={y0} x0={x0}"

          )

    # 全景：在缩略图上标出裁切框，确认定位对不对
    half = shrink(a, 8)
    fig = plt.figure(figsize=(17, 5.2))
    ax0 = fig.add_subplot(1, 6, 1)
    lo, hi = np.percentile(half, [1, 99])
    ax0.imshow(np.clip(half, lo, hi), cmap="gray", interpolation="nearest")
    ax0.add_patch(plt.Rectangle((x0 / 8, y0 / 8), 2 * C / 8, 2 * C / 8,
                                fill=False, ec="r", lw=2))
    ax0.set_title(f"{name}.bmp 全景 + 裁切框", fontsize=10)
    ax0.axis("off")

    panels = [
        ("原始 (1:1)", crop),
        ("高斯 σ=4", gaussian_filter(crop, 4)),
        ("中值 11x11", median_filter(crop, size=11)),
        ("中值3 + 高斯4", gaussian_filter(median_filter(crop, size=3), 4)),
        ("中值3 + 高斯2", gaussian_filter(median_filter(crop, size=3), 2)),
    ]
    for i, (lab, im) in enumerate(panels, start=2):
        ax = fig.add_subplot(1, 6, i)
        p1, p99 = np.percentile(im, [1, 99])
        ax.imshow(np.clip(im, p1, p99), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp —— 质心定位 + 1:1 裁切 {2*C}x{2*C}", fontsize=13)
    fig.tight_layout()
    out = os.path.join(ROOT, "结果", "对比图", f"new_02b_{name}.png")
    fig.savefig(out, dpi=105)
    plt.close(fig)
    print("  saved", out)
