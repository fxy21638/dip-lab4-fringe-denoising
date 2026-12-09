# -*- coding: utf-8 -*-
"""画一张"零值点"诊断图：局部放大 + 标红所有 ==0 的像素。"""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUT = os.path.join(ROOT, "结果", "对比图", "diag_pepper_01.png")

a = np.asarray(Image.open(os.path.join(BASE, "待处理图像", "01.bmp")).convert("L"), np.float64)
H, W = a.shape
crop = a[300:600, 700:1000]
zero = (crop == 0)

fig, axs = plt.subplots(1, 3, figsize=(11, 4))
axs[0].imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
axs[0].set_title("原始局部 300×300", fontsize=10)
axs[1].imshow(zero, cmap="gray", interpolation="nearest")
axs[1].set_title(f"==0 的像素（{zero.mean()*100:.2f}%，孤立散点）", fontsize=10)
axs[2].imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
axs[2].imshow(np.ma.masked_where(~zero, zero), cmap="autumn", interpolation="nearest", alpha=0.9)
axs[2].set_title("叠加标红", fontsize=10)
for ax in axs:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT, dpi=140)
print("wrote", OUT)

# 截断对等效误差的贡献：MSE_clip = f0 * E[μ² | 该点被截断]（μ 用 5×5 中值近似）
from scipy.ndimage import median_filter
m5 = median_filter(a, size=5)
z = a == 0
mu2 = float((m5[z] ** 2).mean()) if z.any() else 0.0
print(f"01: f0={float(z.mean())*100:.2f}%，被截断点的局部均值典型值≈{float(m5[z].mean()):.1f}")
print(f"截断贡献的方差 ≈ {float(z.mean())*mu2:.0f} → 等效 σ ≈ {np.sqrt(float(z.mean())*mu2):.1f}"
      f"（对比高斯噪声 σ≈70–80）")
