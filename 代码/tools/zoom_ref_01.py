# -*- coding: utf-8 -*-
"""对照参考图 01-1 在残差区域的形态，确定"好"的判据。"""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a, lo=None, hi=None):
    if lo is None:
        lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


ref = load(os.path.join(BASE, "待处理图像", "01-1.bmp"))
v2 = load(os.path.join(ROOT, "结果_v2", "wff", "task_01_wff.bmp"))
print("ref shape", ref.shape, "v2 shape", v2.shape)
print("ref p1/p50/p99 = %.0f %.0f %.0f  min/max %.0f %.0f"
      % (np.percentile(ref, 1), np.median(ref), np.percentile(ref, 99), ref.min(), ref.max()))

y0, x0, s = 380, 760, 400
fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].imshow(disp(ref[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
axs[0].set_title("参考 01-1", fontsize=10)
axs[1].imshow(disp(v2[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
axs[1].set_title("v2", fontsize=10)
for a in axs:
    a.axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "residual_01_refzoom.png")
fig.savefig(p, dpi=140)
plt.close(fig)
print("wrote", p)
