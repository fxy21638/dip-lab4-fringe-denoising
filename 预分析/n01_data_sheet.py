# -*- coding: utf-8 -*-
"""重新开始 · 第一步：把 11 张待处理图摊开看清楚。

不做任何滤波、不算任何指标。只做一件事：让图能被看见。
4x4 块平均降采样（等效于把噪声平均掉 16 倍），再按各自 p1-p99 线性映射显示。
"""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")

NAMES = ["01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12"]


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def shrink(a, f=4):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


fig, axs = plt.subplots(3, 4, figsize=(17, 10.5))
axs = axs.ravel()
for i, n in enumerate(NAMES):
    a = load(os.path.join(BASE, n + ".bmp"))
    s = shrink(a, 4)
    lo, hi = np.percentile(s, [1, 99])
    axs[i].imshow(np.clip(s, lo, hi), cmap="gray", interpolation="nearest")
    axs[i].set_title(f"{n}.bmp   {a.shape[1]}x{a.shape[0]}   clip0={100*(a==0).mean():.1f}%", fontsize=10)
    axs[i].axis("off")
for j in range(len(NAMES), len(axs)):
    axs[j].axis("off")
fig.suptitle("11 张待处理图（4x4 块平均降采样，各自 p1-p99 显示）—— 只为了看清条纹长什么样", fontsize=14)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_01_data_sheet.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
