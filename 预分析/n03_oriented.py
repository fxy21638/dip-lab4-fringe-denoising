# -*- coding: utf-8 -*-
"""重新开始 · 第三步：只改一个变量 —— 把各向同性高斯换成同尺度方向平均。

擂主：中值3 + 高斯 σ=4
挑战：中值3 + 方向平均（σ_long / σ_short 两档）
其余全部不变：同裁切、同显示口径、同一张图。

方向从"中值预滤后的图"用结构张量估计（在更干净的图上估方向更稳）。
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
    t = w.sum()
    return int((w * yy).sum() / t), int((w * xx).sum() / t)


def orientation(x, sigma=5.0):
    """结构张量：返回条纹走向角（mod π）。"""
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma)
    Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def oriented_gauss(x, theta, big, small, n_ang=16, elong=6.0):
    """原地旋转坐标做可分离高斯：沿 theta 方向 σ=big，垂直方向 σ=small。

    实现：把图按 n_ang 个方向分别旋转-滤波-反旋转，代价高但精确。
    这里用"方向核卷积"的等价近似：在频域用旋转椭圆的传递函数求和。
    """
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128)
    wsum = np.zeros((H, W))
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = fx * c + fy * s
        v = -fx * s + fy * c
        # 椭圆高斯在频域的传递函数
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        acc += np.fft.ifft2(F * Hk)
        wsum += (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** 2
    return np.real(acc) / (wsum + 1e-9)


for name in ("01", "10"):
    a = load(os.path.join(BASE, name + ".bmp"))
    cy, cx = centroid_center(energy_map(a))
    C = 300
    y0 = max(0, min(a.shape[0] - 2 * C, cy - C))
    x0 = max(0, min(a.shape[1] - 2 * C, cx - C))
    crop = a[y0:y0 + 2 * C, x0:x0 + 2 * C]

    med = median_filter(crop, size=3)
    base = gaussian_filter(med, 4)
    th = orientation(med)

    panels = [
        ("原始 (1:1)", crop),
        ("擂主：中值3+高斯4", base),
        ("中值3+方向 8/1", oriented_gauss(med, th, 8, 1.0)),
        ("中值3+方向 14/1.5", oriented_gauss(med, th, 14, 1.5)),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (lab, im) in zip(axs, panels):
        p1, p99 = np.percentile(im, [1, 99])
        ax.imshow(np.clip(im, p1, p99), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{name}.bmp —— 只改一个变量：各向同性 vs 方向各向异性（同裁切同显示）", fontsize=13)
    fig.tight_layout()
    out = os.path.join(ROOT, "结果", "对比图", f"new_03_oriented_{name}.png")
    fig.savefig(out, dpi=105)
    plt.close(fig)
    print(f"{name}.bmp saved")
