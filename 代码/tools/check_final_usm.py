# -*- coding: utf-8 -*-
"""最终对照：01（白噪声）、9（有色噪声）的 原始 / v2 / v2+USM。"""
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


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


rows = []
for name, tag in (("01", "task"), ("9", "task")):
    raw = load(os.path.join(BASE, "待处理图像", name + ".bmp"))
    v2 = load(os.path.join(ROOT, "结果_v2", "wff", f"{tag}_{name}_wff.bmp"))
    us = load(os.path.join(ROOT, "结果_v2", "wff_usm", f"{tag}_{name}_wff.bmp"))
    rows.append((name, [("原始", raw), ("v2 未锐化", v2), ("v2 + USM", us)]))

y0, x0, hw = 300, 700, 320
fig, axs = plt.subplots(2, 3, figsize=(10.4, 7.4))
for i, (name, panels) in enumerate(rows):
    for j, (t, im) in enumerate(panels):
        c = im[y0:y0 + hw, x0:x0 + hw]
        axs[i, j].imshow(disp(c), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axs[i, j].set_title(f"{name}.bmp  {t}", fontsize=9.5)
        axs[i, j].axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "check_final_usm.png")
fig.savefig(p, dpi=125)
plt.close(fig)
print("wrote", p)
