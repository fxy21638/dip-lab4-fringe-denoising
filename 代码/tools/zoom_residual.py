# -*- coding: utf-8 -*-
"""01 残留噪声形态细看：v2 与 v2+USM 的同一块原分辨率裁片。"""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


raw = load(os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像",
                        "待处理图像", "01.bmp"))
v2 = load(os.path.join(ROOT, "结果_v2", "wff", "task_01_wff.bmp"))
us = load(os.path.join(ROOT, "结果_v2", "wff_usm", "task_01_wff.bmp"))

panels = [("原始", raw), ("v2", v2), ("v2+USM", us)]
y0, x0, s = 380, 760, 400
fig, axs = plt.subplots(1, 3, figsize=(11, 4.2))
for i, (t, im) in enumerate(panels):
    axs[i].imshow(im[y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
    axs[i].set_title(t, fontsize=10)
    axs[i].axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "residual_01_zoom.png")
fig.savefig(p, dpi=140)
plt.close(fig)
print("wrote", p)

# 数值上：v2 与自身沿切向平滑后的差，估计残留噪声能量
c = v2[y0:y0 + s, x0:x0 + s]
print("crop: min/max/p1/p50/p99 = %.1f %.1f %.1f %.1f %.1f"
      % (c.min(), c.max(), np.percentile(c, 1), np.median(c), np.percentile(c, 99)))
