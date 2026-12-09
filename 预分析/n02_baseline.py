# -*- coding: utf-8 -*-
"""重新开始 · 第二步：自动定位条纹区，在真正的条纹中心做 1:1 基线对比。

上一轮的错：一律按"图像中心 ±280"裁切，而涡旋中心每张位置都不同。
这次用"重模糊后的局部标准差"自动找条纹最密处作为中心。

比较对象只放三个最笨的：高斯 σ=4 / 中值 11 / 中值3+高斯。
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


def find_pattern_center(a, blur=20, win=61):
    """条纹中心：重模糊后局部标准差最大的位置（避开纯噪声背景）。"""
    s = gaussian_filter(a, blur)
    mu = uniform_filter(s, win)
    mu2 = uniform_filter(s * s, win)
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    # 排除边界
    m = win
    sd[:m, :] = 0; sd[-m:, :] = 0; sd[:, :m] = 0; sd[:, -m:] = 0
    iy, ix = np.unravel_index(int(np.argmax(sd)), sd.shape)
    return int(iy), int(ix)


def shrink(a, f=4):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


NAMES = ["01", "10", "5"]
C = 260   # 裁切半径

for name in NAMES:
    a = load(os.path.join(BASE, name + ".bmp"))
    cy, cx = find_pattern_center(a)
    y0, x0 = max(0, cy - C), max(0, cx - C)
    crop = a[y0:y0 + 2 * C, x0:x0 + 2 * C]
    print(f"{name}.bmp 条纹中心=({cy},{cx})  裁切={crop.shape}")

    panels = [
        ("原始 (1:1)", crop),
        ("高斯 σ=4", gaussian_filter(crop, 4)),
        ("中值 11x11", median_filter(crop, size=11)),
        ("中值3 + 高斯4", gaussian_filter(median_filter(crop, size=3), 4)),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 4.3))
    for ax, (lab, im) in zip(axs, panels):
        lo, hi = np.percentile(im, [1, 99])
        ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp —— 条纹中心 1:1 裁切 {2*C}x{2*C}，三个最笨的基线", fontsize=13)
    fig.tight_layout()
    out = os.path.join(ROOT, "结果", "对比图", f"new_02_baseline_{name}.png")
    fig.savefig(out, dpi=105)
    plt.close(fig)
    print("  saved", out)
