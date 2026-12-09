# -*- coding: utf-8 -*-
"""诊断：真实图的局部条纹周期分布，以及周期组 (periods) 对重建幅度的影响。"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "传统方法"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.io_preprocess import read_bmp, normalize
from wff import wff_filter

B = os.path.join(os.path.dirname(__file__), "..", "..",
                 "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def local_periods(img, win=64, lo=5.0, hi=120.0, step=None):
    a = img.astype(np.float64)
    H, W = a.shape
    step = step or win // 2
    out = []
    wy = np.hanning(win)[:, None]
    wx = np.hanning(win)[None, :]
    f = np.fft.fftfreq(win)
    FY, FX = np.meshgrid(f, f, indexing="ij")
    R = np.hypot(FY, FX)
    band = (R > 1.0 / hi) & (R < 1.0 / lo)
    for y in range(0, H - win + 1, step):
        for x in range(0, W - win + 1, step):
            w = a[y:y + win, x:x + win]
            w = (w - w.mean()) * wy * wx
            F = np.abs(np.fft.fft2(w))
            Fb = np.where(band, F, 0.0)
            if Fb.max() <= 0:
                continue
            k = np.unravel_index(np.argmax(Fb), Fb.shape)
            rad = np.hypot(f[k[0]], f[k[1]])
            if rad > 0:
                out.append((1.0 / rad, float(Fb.max())))
    return np.array(out)


if __name__ == "__main__":
    for name in ("01.bmp", "5.bmp", "9.bmp"):
        img = read_bmp(os.path.join(B, name))
        lp = local_periods(img)
        p = lp[:, 0]
        print(f"{name}: 窗数={len(p)} 周期分位 "
              f"p10={np.percentile(p,10):5.1f} p25={np.percentile(p,25):5.1f} "
              f"中位={np.median(p):5.1f} p75={np.percentile(p,75):5.1f} p90={np.percentile(p,90):5.1f}")
        h, edges = np.histogram(p, bins=[0, 8, 12, 16, 20, 26, 36, 50, 70, 1e9])
        print("   周期直方图:", dict(zip([f"{edges[i]:.0f}-{edges[i+1]:.0f}" for i in range(len(h))], h.tolist())))

    img = read_bmp(os.path.join(B, "01.bmp"))
    n = normalize(img, radius=61)
    m = n["m"]
    print("\n01.bmp  m 的 std = %.2f" % m.std())
    for periods in ((12, 18, 26, 36, 50, 70), (8, 11, 15, 20, 27, 36), (6, 9, 13, 18, 25, 34, 48),
                    (10, 14, 19, 26, 36, 50)):
        out = wff_filter(m, periods=periods, sigma_factor=6.0, power=8.0)
        print(f"periods={periods} -> fringe std={out.std():6.2f}")
