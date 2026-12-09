# -*- coding: utf-8 -*-
"""ROI 版：先检测孔径区域，只在该区域内归一化；外部只做柔和背景。

关键：C（归一化分母）只在 ROI 内估计，背景的大幅条纹不会污染它、也不会被放大。
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import (gaussian_filter, median_filter, label, binary_fill_holes,
                           binary_dilation, binary_closing, find_objects)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
TASK = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def bandpass(a, lo=0.008, hi=0.12):
    F = np.fft.fft2(a)
    fy = np.fft.fftfreq(a.shape[0])[:, None]; fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.hypot(fy, fx)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))


def tensor_angle(x, sig=8.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sig); Jyy = gaussian_filter(gy * gy, sig)
    Jxy = gaussian_filter(gx * gy, sig)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def og(x, th, big, small, n=16):
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128); ws = np.zeros((H, W))
    for k in range(n):
        t = np.pi * k / n
        c, s = np.cos(t), np.sin(t)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        w = (0.5 * (1.0 + np.cos(2.0 * (th - t)))) ** 2
        acc += w * np.fft.ifft2(F * Hk)
        ws += w
    return np.real(acc) / (ws + 1e-12)


def detect_roi(m, frac=0.35, dilate=25):
    """检测孔径区域：条纹带能量 → 连通域 → 选最"紧凑"的那个。"""
    amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
    amp_s = gaussian_filter(amp_bp, 20.0)
    thr = np.percentile(amp_s, 100 * (1 - frac))
    bw = binary_closing(amp_s > thr, np.ones((15, 15), bool))
    lab, n = label(bw)
    if n == 0:
        return np.ones_like(m), amp_bp
    best, best_score = 0, -1
    H, W = m.shape
    for i, sl in enumerate(find_objects(lab), start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        area = (h * w)
        aspect = max(h, w) / max(min(h, w), 1)
        # 越方、越大的越可能是孔径
        score = area / (1.0 + abs(np.log(aspect)))
        if score > best_score:
            best_score, best = score, i
    roi = binary_fill_holes(lab == best)
    roi = binary_dilation(roi, np.ones((dilate, dilate), bool))
    return roi.astype(np.float64), amp_bp


def final_roi(raw, big=10.0, small=1.2, iters=1, sharp=0.6):
    med = median_filter(raw, size=3)
    bg = gaussian_filter(med, 30.0)
    m = med - bg
    roi, amp_bp = detect_roi(m)
    roi_s = gaussian_filter(roi, 12.0)          # 软边界
    th = tensor_angle(gaussian_filter(m, 6.0), 8.0)

    core = roi > 0.5
    if core.sum() < 1e4:
        core = np.ones_like(roi, bool)
    C = float(np.percentile(np.abs(m[core]), 99.5))

    cp = np.clip(m / C, -1, 1)
    sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
    for _ in range(iters):
        cf, sf = og(cp, th, big, small), og(sp, th, big, small)
        nn = np.hypot(cf, sf) + 1e-12
        cp, sp = cf / nn, sf / nn

    out = roi_s * (127.5 + 127.5 * cp) + (1 - roi_s) * bg
    out = out + sharp * (out - gaussian_filter(out, 1.5))
    return np.clip(out, 0, 255), roi_s, C


def disp(x):
    m = float(np.median(x))
    return np.clip((x - (m - 75)) / 150.0 * 255.0, 0, 255)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

CASES = [("00", IDEAL), ("01", TASK), ("5", TASK), ("9", TASK), ("10", TASK)]
fig, axs = plt.subplots(2, len(CASES), figsize=(3.4 * len(CASES), 6.8))
for i, (n, d) in enumerate(CASES):
    raw = load(os.path.join(d, n + ".bmp"))
    out, roi_s, C = final_roi(raw)
    Image.fromarray(out.astype(np.uint8), "L").save(os.path.join(OUTDIR, f"{n}_roi.png"))
    print(f"{n}: C={C:7.1f}  ROI面积={100*(roi_s>0.5).mean():5.1f}%")
    axs[0, i].imshow(disp(raw), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[0, i].set_title(f"{n}.bmp 原始", fontsize=9.5)
    axs[0, i].axis("off")
    axs[1, i].imshow(disp(out), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[1, i].set_title(f"{n} ROI处理", fontsize=9.5)
    axs[1, i].axis("off")
fig.suptitle("ROI 版：只处理孔径区域，外部柔和背景（窗宽窗位显示）", fontsize=13)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_39_roi.png")
fig.savefig(o, dpi=105)
plt.close(fig)
print("saved", o)
