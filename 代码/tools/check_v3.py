# -*- coding: utf-8 -*-
"""v3 终检：01 钩状区 + 00 细条纹区，看在消残差的同时有没有吃掉真实调制。"""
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


fig, axs = plt.subplots(2, 4, figsize=(13.5, 7.0))
sets = [
    ("01", [("参考 01-1", "待处理图像", "01-1.bmp", "raw"),
            ("v2", "结果_v2/wff", "task_01_wff.bmp"),
            ("v2+post", "结果_v2/wff_post", "task_01_wff.bmp"),
            ("v2+post+USM", "结果_v2/wff_post_usm", "task_01_wff.bmp")], (380, 760, 400)),
    ("00", [("原始 00", "理想去噪效果", "00.bmp", "raw"),
            ("v2", "结果_v2/wff", "ideal_00_wff.bmp"),
            ("v2+post", "结果_v2/wff_post", "ideal_00_wff.bmp"),
            ("v2+post+USM", "结果_v2/wff_post_usm", "ideal_00_wff.bmp")], (330, 1290, 400)),
]
for i, (name, panels, crop) in enumerate(sets):
    y0, x0, s = crop
    for j, spec in enumerate(panels):
        t, sub, fn = spec[0], spec[1], spec[2]
        base = BASE if len(spec) == 4 else ROOT
        im = load(os.path.join(base, sub, fn))
        axs[i, j].imshow(disp(im[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255,
                         interpolation="nearest")
        axs[i, j].set_title(f"{name}  {t}", fontsize=9.5)
        axs[i, j].axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "v3_final_check.png")
fig.savefig(p, dpi=135)
plt.close(fig)
print("wrote", p)
