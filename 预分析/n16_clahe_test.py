# -*- coding: utf-8 -*-
"""验证：老师的结果是不是"中值 + CLAHE（医学影像式局部自适应拉伸）"。

对比三个模型对 00-1 的拟合优度（512x512 中心裁剪）：
  A 中值 + 全局线性拉伸（2 参数最小二乘）
  B 中值 + CLAHE（局部自适应，无可调参数拟合，直接算 NCC/R2）
  C RAW  + CLAHE
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from skimage.exposure import equalize_adapthist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def r2_ncc(pred, tgt):
    p, t = pred.ravel(), tgt.ravel()
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - t.mean()) ** 2)
    ncc = np.corrcoef(p, t)[0, 1]
    return 1 - ss_res / ss_tot, ncc


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
cy, cx, C = raw.shape[0] // 2, raw.shape[1] // 2, 256
cr = raw[cy - C:cy + C, cx - C:cx + C]
ct = ref[cy - C:cy + C, cx - C:cx + C]

print("=" * 78)
print("A 中值 + 全局线性拉伸（我之前的模型）")
print("=" * 78)
bestA = (-9, None)
for k in (5, 7, 9, 11, 15, 21):
    M = median_filter(cr, size=k)
    X = np.column_stack([M.ravel(), np.ones(M.size)])
    coef, *_ = np.linalg.lstsq(X, ct.ravel(), rcond=None)
    pred = (X @ coef).reshape(ct.shape)
    r2, ncc = r2_ncc(pred, ct)
    bestA = max(bestA, (r2, k))
    print(f"  median {k:2d}x{k:2d}: R2={r2:.4f}  NCC={ncc:.4f}  a={coef[0]:.3f}")

print()
print("=" * 78)
print("B 中值 + CLAHE（医学影像式局部自适应）")
print("=" * 78)
bestB = (-9, None)
for k in (5, 9, 11, 15):
    M = median_filter(cr, size=k)
    Mn = M / 255.0
    for clip in (0.005, 0.01, 0.02, 0.04):
        for ks in (32, 64, 128):
            try:
                p = equalize_adapthist(Mn, kernel_size=ks, clip_limit=clip) * 255.0
            except Exception:
                continue
            r2, ncc = r2_ncc(p, ct)
            if r2 > bestB[0]:
                bestB = (r2, (k, clip, ks, ncc))
print(f"  最优: median {bestB[1][0]} + CLAHE clip={bestB[1][1]} kernel={bestB[1][2]}")
print(f"        R2={bestB[0]:.4f}  NCC={bestB[1][3]:.4f}")

print()
print("=" * 78)
print("C RAW + CLAHE")
print("=" * 78)
bestC = (-9, None)
for clip in (0.005, 0.01, 0.02):
    for ks in (64, 128):
        p = equalize_adapthist(cr / 255.0, kernel_size=ks, clip_limit=clip) * 255.0
        r2, ncc = r2_ncc(p, ct)
        if r2 > bestC[0]:
            bestC = (r2, (clip, ks, ncc))
print(f"  最优: clip={bestC[1][0]} kernel={bestC[1][1]}  R2={bestC[0]:.4f}  NCC={bestC[1][2]:.4f}")

print()
print("=" * 78)
print("结论")
print("=" * 78)
print(f"  A 中值+全局拉伸  最优 R2 = {bestA[0]:.4f}  (median {bestA[1]})")
print(f"  B 中值+CLAHE     最优 R2 = {bestB[0]:.4f}  (median {bestB[1][0]}, clip {bestB[1][1]})")
print(f"  C RAW+CLAHE      最优 R2 = {bestC[0]:.4f}")
print(f"  → 若 B 明显高于 A，说明老师的处理含局部自适应（医学影像风格）")
