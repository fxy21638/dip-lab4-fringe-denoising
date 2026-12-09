# -*- coding: utf-8 -*-
"""Step 18: 老师的处理结果里，除了"中值 + 线性拉伸"还有没有**锐化**项？

模型对比（在 512x512 中心裁剪上做逐像素最小二乘）：
  M0: ref = a*M + c                          （纯中值 + 线性拉伸/偏置）
  M1: ref = a*M + b*(M - Gσ(M)) + c          （中值 + 非锐化掩模 USM + 拉伸）
  M2: ref = a*M + b*Lap(M) + c               （中值 + 拉普拉斯锐化 + 拉伸）
若 b 显著 > 0 且 R^2 提升明显，说明叠加了锐化。
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter, laplace

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
IDEAL = os.path.join(BASE, "理想去噪效果")

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def fit_ls(X, y):
    """带常数项的逐像素最小二乘，返回 (系数, R^2)。X: (n, k)。"""
    X = np.column_stack([X, np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return coef, float(1 - ss_res / ss_tot)

print("=" * 92)
print("老师结果的前向模型拟合（512x512 中心裁剪，逐像素最小二乘）")
print("=" * 92)
for name in ("00", "01", "03", "05"):
    raw = load(os.path.join(IDEAL, name + ".bmp"))
    ref = load(os.path.join(IDEAL, name + "-1.bmp"))
    h, w = raw.shape
    cy, cx = h // 2, w // 2
    c = 256
    r = raw[cy - c:cy + c, cx - c:cx + c].ravel()
    t = ref[cy - c:cy + c, cx - c:cx + c].ravel()

    print(f"\n--- ideal/{name} ---")
    for k in (5, 9, 11, 15):
        M = median_filter(raw, size=k)[cy - c:cy + c, cx - c:cx + c].ravel()
        G = gaussian_filter(M.reshape(2 * c, 2 * c), 2.0).ravel()
        L = laplace(M.reshape(2 * c, 2 * c)).ravel()

        c0, r0 = fit_ls(M[:, None], t)
        c1, r1 = fit_ls(np.column_stack([M, M - G]), t)
        c2, r2 = fit_ls(np.column_stack([M, L]), t)

        print(f"  median {k:2d}x{k:2d}:")
        print(f"      M0 纯拉伸        a={c0[0]:6.3f}  c={c0[1]:7.2f}   R2={r0:.4f}")
        print(f"      M1 拉伸+USM      a={c1[0]:6.3f}  b={c1[1]:+7.3f}  c={c1[2]:7.2f}   R2={r1:.4f}   "
              f"锐化强度 b/a={c1[1] / c1[0]:+.3f}   ΔR2={r1 - r0:+.4f}")
        print(f"      M2 拉伸+Laplace  a={c2[0]:6.3f}  b={c2[1]:+7.3f}  c={c2[2]:7.2f}   R2={r2:.4f}   "
              f"ΔR2={r2 - r0:+.4f}")

print()
print("=" * 92)
print("判据说明")
print("=" * 92)
print("  b/a > 0 且 ΔR2 明显为正  →  参考结果里叠加了锐化（非锐化掩模/拉普拉斯）")
print("  b/a ≈ 0 且 ΔR2 ≈ 0       →  只有中值 + 线性拉伸+饱和，没有锐化")
print("  b/a < 0                  →  反而是额外的平滑")
