# -*- coding: utf-8 -*-
"""噪声谱法：条纹只占频谱上很窄的一环，噪声是宽带。用高频区的功率底噪反推 σ。

对无窗 FFT：若 a = s + n，n 白、方差 σ²，则 E|FFT(k)|² = N·σ²（N=像素数），
于是 σ² = median_{k∈高频环} |FFT(k)|² / N。
同时比较几个高频环的功率是否相等 → 判断噪声是否白（相等=白）。
"""
import os
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
IMGS = [("待处理图像", n) for n in ("01", "5", "9", "12")] + [("理想去噪效果", "00")]


def est(a, size=1024):
    H, W = a.shape
    y0, x0 = (H - size) // 2, (W - size) // 2
    p = a[y0:y0 + size, x0:x0 + size].astype(np.float64)
    p = p - p.mean()
    N = size * size
    F = np.fft.fft2(p)
    P = np.abs(F) ** 2 / N                        # 功率谱密度，单位 灰度²·px²
    fy = np.fft.fftfreq(size)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    bands = [(0.02, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.50)]
    out = []
    for lo, hi in bands:
        sel = (R >= lo) & (R < hi)
        out.append(float(np.median(P[sel])) if sel.any() else np.nan)
    sigma = float(np.sqrt(np.median(P[(R >= 0.25) & (R < 0.45)])))
    return out, sigma


for folder, n in IMGS:
    a = np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)
    bands, s = est(a)
    rel = [v / max(bands[0], 1e-12) for v in bands]
    print(f"{n:5s} σ_谱={s:7.2f}   各环功率(相对 0.02–0.05 环): " +
          " ".join(f"{v:6.2f}" for v in rel))
