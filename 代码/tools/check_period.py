# -*- coding: utf-8 -*-
"""校验 synth.make_pair 生成的图，其实际条纹周期是否等于 period_px。"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.synth import make_pair


def measure_period(img, win=128, lo=6.0, hi=200.0):
    """分窗 FFT 找主峰，返回周期中位数（px）。只统计有可信谱峰的窗。"""
    a = img.astype(np.float64)
    H, W = a.shape
    periods = []
    wy = np.hanning(win)[:, None]
    wx = np.hanning(win)[None, :]
    for y in range(0, H - win + 1, win // 2):
        for x in range(0, W - win + 1, win // 2):
            w = a[y:y + win, x:x + win]
            w = (w - w.mean()) * wy * wx
            F = np.abs(np.fft.fft2(w))
            f = np.fft.fftfreq(win)
            FY, FX = np.meshgrid(f, f, indexing="ij")
            R = np.hypot(FY, FX)
            band = (R > 1.0 / hi) & (R < 1.0 / lo)
            Fb = np.where(band, F, 0.0)
            k = int(np.argmax(Fb))
            iy, ix = np.unravel_index(k, Fb.shape)
            if Fb[iy, ix] <= 0:
                continue
            rad = np.hypot(f[iy], f[ix])
            if rad > 0:
                periods.append(1.0 / rad)
    return float(np.median(periods)) if periods else float("nan")


if __name__ == "__main__":
    for target in (12, 20, 30, 45, 60):
        clean, noisy, meta = make_pair(384, 384, period_px=target, seed=5)
        got = measure_period(clean)
        print(f"target={target:5.1f} px -> 实测 {got:6.1f} px   "
              f"比值 {got / target:5.2f}   偏差 {100 * (got / target - 1):+6.1f}%")
