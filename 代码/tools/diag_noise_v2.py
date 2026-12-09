# -*- coding: utf-8 -*-
"""从零重测噪声性质（不引用任何既有结论）。

要回答 4 个问题：
Q1 噪声是加性还是乘性（随信号强度变化）？→ 分块 std 对分块均值回归
Q2 噪声在空间上是否白？→ 高通残差的自相关（各向）
Q3 噪声谱是平坦（宽带）还是集中？→ 径向功率谱
Q4 噪声幅度的图间差异有多大？→ 每图 σ 的稳健估计
"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter, uniform_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def robust_sigma(a):
    """1.4826·MAD(a − median5(a))，同时剔除端点像素（截断点会污染估计）。"""
    r = a - median_filter(a, size=5)
    ok = (a > 0) & (a < 255)
    r = r[ok]
    return float(1.4826 * np.median(np.abs(r - np.median(r)))), float(ok.mean())


def hetero(a, block=32):
    """分块 std 对分块 mean 的回归：加性→斜率 0；乘性→斜率正比。"""
    H, W = a.shape
    ms, ss = [], []
    for y in range(0, H - block + 1, block):
        for x in range(0, W - block + 1, block):
            b = a[y:y + block, x:x + block]
            if (b <= 0).mean() > 0.02:      # 跳过被截断污染的块
                continue
            ms.append(b.mean())
            ss.append(b.std())
    ms, ss = np.asarray(ms), np.asarray(ss)
    if len(ms) < 50:
        return float("nan"), float("nan"), 0
    p = np.polyfit(ms, ss, 1)
    return float(p[0]), float(np.corrcoef(ms, ss)[0, 1]), len(ms)


def autocorr(a, maxlag=4, patch=512):
    """高通残差的自相关：白噪声 → 只有零滞后有值。"""
    H, W = a.shape
    y0, x0 = H // 2 - patch // 2, W // 2 - patch // 2
    p = a[y0:y0 + patch, x0:x0 + patch]
    r = p - gaussian_filter(p, 1.0)
    r = r - r.mean()
    v0 = float((r * r).mean())
    out = {}
    for dy, dx in ((0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0), (1, 1)):
        out[(dy, dx)] = float((r[dy:, dx:] * r[:patch - dy, :patch - dx]).mean() / v0)
    return out


def radial_spectrum(a, patch=512, rmax=12):
    H, W = a.shape
    y0, x0 = H // 2 - patch // 2, W // 2 - patch // 2
    p = a[y0:y0 + patch, x0:x0 + patch].astype(np.float64)
    p = p - gaussian_filter(p, 1.0)                     # 去背景/条纹，留噪声
    p = p - p.mean()
    win = np.outer(np.hanning(patch), np.hanning(patch))
    P = np.abs(np.fft.fftshift(np.fft.fft2(p * win)) ** 2)
    fy = np.fft.fftshift(np.fft.fftfreq(patch))
    fx = np.fft.fftshift(np.fft.fftfreq(patch))
    FX, FY = np.meshgrid(fx, fy)
    R = np.hypot(FX, FY)
    prof = []
    for r in range(1, rmax + 1):
        sel = (R >= r / patch) & (R < (r + 1) / patch)
        prof.append(float(P[sel].mean()) if sel.any() else 0.0)
    return np.asarray(prof) / max(prof[0], 1e-12)


IMGS = [("待处理图像", n) for n in ("01", "2", "5", "9", "12")] + \
       [("理想去噪效果", n) for n in ("00", "01-1")]

print("Q4 / 稳健噪声幅度（剔除端点像素后）")
print(f"{'img':10s}{'σ':>8}{'非端点占比':>11}")
for folder, name in IMGS:
    a = load(os.path.join(BASE, folder, name + ".bmp"))
    s, ok = robust_sigma(a)
    print(f"{name:10s}{s:8.2f}{ok*100:10.2f}%")

print("\nQ1 加性/乘性：分块 std ~ mean 回归（斜率, 相关系数, 有效块数）")
for folder, name in IMGS:
    a = load(os.path.join(BASE, folder, name + ".bmp"))
    k, c, n = hetero(a)
    print(f"{name:10s} slope={k:7.4f}  r={c:6.3f}  blocks={n}")

print("\nQ2 高通残差自相关（白噪声应≈0；相邻相关大说明噪声带低通）")
for folder, name in IMGS:
    a = load(os.path.join(BASE, folder, name + ".bmp"))
    ac = autocorr(a)
    s = "  ".join(f"({dy},{dx})={v:5.3f}" for (dy, dx), v in ac.items())
    print(f"{name:10s} {s}")

print("\nQ3 径向谱（以 r=1 归一；白噪声各 r 应≈1）")
for folder, name in IMGS:
    a = load(os.path.join(BASE, folder, name + ".bmp"))
    prof = radial_spectrum(a)
    print(f"{name:10s} " + " ".join(f"{v:5.2f}" for v in prof))
