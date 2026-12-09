# -*- coding: utf-8 -*-
"""验证"老师做了条纹归一化"：ref 是否 = a·cosφ + b（cosφ ∈[-1,1]）。

三个模型对 00-1 的拟合，以及直方图形状检验（反正弦 vs 截断高斯）。
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def fit2(x, t):
    X = np.column_stack([x.ravel(), np.ones(x.size)])
    coef, *_ = np.linalg.lstsq(X, t.ravel(), rcond=None)
    pred = (X @ coef).reshape(t.shape)
    ss = 1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2)
    return ss, coef, pred


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
H, W = raw.shape
cy, cx, C = H // 2, W // 2, 256
cr = raw[cy - C:cy + C, cx - C:cx + C]
ct = ref[cy - C:cy + C, cx - C:cx + C]

# --- 模型 A：中值 ---
M = median_filter(cr, size=11)
r2A, cA, _ = fit2(M, ct)

# --- 模型 D：条纹归一化 cosφ ---
med = median_filter(cr, size=3)
bg = gaussian_filter(med, 40.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 12.0)), 1.0)
cosphi = np.clip(m / amp, -1, 1)
r2D, cD, _ = fit2(cosphi, ct)

# --- 模型 E：cosφ 的单调变形（arctan 型）---
r2E, cE, _ = fit2(np.arctan(3 * cosphi), ct)

print("=" * 74)
print("拟合优度（512x512 中心裁剪，目标 = 老师 00-1）")
print("=" * 74)
print(f"  A 中值11           R2={r2A:.4f}   a={cA[0]:7.3f} b={cA[1]:7.2f}")
print(f"  D 归一化 cosφ      R2={r2D:.4f}   a={cD[0]:7.3f} b={cD[1]:7.2f}")
print(f"  E arctan(3·cosφ)   R2={r2E:.4f}   a={cE[0]:7.3f} b={cE[1]:7.2f}")

print()
print("=" * 74)
print("直方图形状检验（只看条纹区）")
print("=" * 74)
act = np.abs(gaussian_filter(ct, 6) - np.median(ct)) > 30
vals = ct[act]
h, edges = np.histogram(vals, bins=40, range=(0, 255))
h = h / max(h.sum(), 1)
mid = 0.5 * (edges[:-1] + edges[1:])
# 反正弦分布（映射到 0-255 后）
x = (mid - 127.5) / 127.5
arc = 1.0 / (np.pi * np.sqrt(np.clip(1 - x ** 2, 1e-6, None)))
arc = arc / arc.sum()
# 截断高斯
g = np.exp(-0.5 * ((mid - 127.5) / 60.0) ** 2)
g = g / g.sum()

print(f"  两端占比：{100*h[:5].sum():.1f}% / {100*h[-5:].sum():.1f}%   中间占比 {100*h[17:23].sum():.1f}%")
print("  （反正弦分布的特征：两端远高于中间；截断高斯则中间最高）")
print(f"  与反正弦分布的相关：{np.corrcoef(h, arc)[0,1]:+.3f}")
print(f"  与截断高斯的相关  ：{np.corrcoef(h, g)[0,1]:+.3f}")
print()
print("  直方图（左=0，右=255，每格约 6.4 灰阶）：")
bar = "".join("█" if v > 0.06 else ("▓" if v > 0.04 else ("▒" if v > 0.02 else ("░" if v > 0.005 else " "))) for v in h)
print("   |" + bar + "|")
