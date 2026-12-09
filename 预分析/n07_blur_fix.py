# -*- coding: utf-8 -*-
"""重新开始 · 第七步：解决"变糊" —— 面积不变、跨向变窄 + MTF 补偿。

擂主：σ_long=12, σ_short=2.5（面积 30）
挑战：20/1.5、24/1.25（面积同为 30 或 30，跨向更窄 → 保条纹剖面）
        + 一档 MTF 补偿（在通带内除以 H(f)，正则化）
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
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
NOISY = os.path.join(BASE, "待处理图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def orientation(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma); Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def oriented_gauss(x, theta, big, small, n_ang=16, mcomp=0.0):
    """方向各向异性高斯。mcomp>0 时在频域做 MTF 补偿：H -> H^mcomp 的逆。

    mcomp=0 不补偿；mcomp=1 完全补偿（除以 H，截断到最小 H0）；
    mcomp=0.5 半补偿（温和）。
    """
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128); wsum = np.zeros((H, W))
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        gain = Hk
        if mcomp > 0:
            gain = np.clip(Hk, 1e-3, 1.0) ** (1.0 - mcomp)
        acc += np.fft.ifft2(F * gain)
        wsum += (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** 2
    return np.real(acc) / (wsum + 1e-9)


def centroid(a, blur=25, win=81, q=0.80):
    s = gaussian_filter(a, blur)
    mu = uniform_filter(s, win); mu2 = uniform_filter(s * s, win)
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0))
    m = win
    sd[:m, :] = 0; sd[-m:, :] = 0; sd[:, :m] = 0; sd[:, -m:] = 0
    w = np.where(sd >= np.quantile(sd, q), sd, 0.0)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    t = w.sum()
    return int((w * yy).sum() / t), int((w * xx).sum() / t)


CFG = [
    ("擂主 12/2.5", dict(big=12, small=2.5)),
    ("20/1.5", dict(big=20, small=1.5)),
    ("24/1.25", dict(big=24, small=1.25)),
    ("20/1.5 + 半补偿", dict(big=20, small=1.5, mcomp=0.5)),
]

for tag, folder, name in (("ideal00", IDEAL, "00"), ("task10", NOISY, "10")):
    a = load(os.path.join(folder, name + ".bmp"))
    cy, cx = centroid(a)
    C = 280
    y0 = max(0, min(a.shape[0] - 2 * C, cy - C)); x0 = max(0, min(a.shape[1] - 2 * C, cx - C))
    crop = a[y0:y0 + 2 * C, x0:x0 + 2 * C]
    med = median_filter(crop, size=3)
    th = orientation(med)

    fig, axs = plt.subplots(1, 1 + len(CFG), figsize=(3.4 * (1 + len(CFG)), 4.4))
    panels = [("原始 1:1", crop)]
    for lab, kw in CFG:
        panels.append((lab, oriented_gauss(med, th, **kw)))
    for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
        p1, p99 = np.percentile(im, [1, 99])
        ax.imshow(np.clip(im, p1, p99), cmap="gray", interpolation="nearest")
        ax.set_title(lab, fontsize=9.5)
        ax.axis("off")
    fig.suptitle(f"{tag}：面积不变、跨向变窄（12x2.5 -> 20x1.5 -> 24x1.25）+ MTF 补偿", fontsize=12)
    fig.tight_layout()
    out = os.path.join(ROOT, "结果", "对比图", f"new_07_blur_{tag}.png")
    fig.savefig(out, dpi=105)
    plt.close(fig)
    print("saved", out)
