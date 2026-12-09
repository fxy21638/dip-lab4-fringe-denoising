# -*- coding: utf-8 -*-
"""00 / 9 上验证后处理不会过平滑。"""
import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
sys.path.insert(0, os.path.join(ROOT, "代码", "tools"))

from common.metrics import (noise_sigma_white, modulation_visibility,  # noqa: E402
                           artifact_density)
from post_coherent import coherent_post  # noqa: E402

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


def rep(tag, a, b):
    print("%-14s σ白 %.4f->%.4f  V %.3f->%.3f  art %.5f->%.5f"
          % (tag, noise_sigma_white(a), noise_sigma_white(b),
             modulation_visibility(a)[1], modulation_visibility(b)[1],
             artifact_density(a), artifact_density(b)))


fig, axs = plt.subplots(2, 3, figsize=(10.5, 7))
jobs = [("00", "ideal", (200, 500, 400)), ("9", "task", (300, 700, 400))]
for i, (name, tag, crop) in enumerate(jobs):
    y0, x0, s = crop
    v2 = load(os.path.join(ROOT, "结果_v2", "wff", f"{tag}_{name}_wff.bmp"))
    ref = load(os.path.join(BASE, "理想去噪效果", f"{name}-1.bmp")) if name != "9" else load(os.path.join(BASE, "待处理图像", "9.bmp"))
    out, coh, th = coherent_post(v2, sigma_along=10.0, sigma_iso=8.0,
                                 coh_lo=0.25, coh_hi=0.70)
    rep(f"{name} v2->post", v2, out)
    for j, (t, im) in enumerate([(f"{name} v2", v2), (f"{name} +post", out),
                                 ((("参考" if name != "9" else "原始"), ref))]):
        a = axs[i, j]
        a.imshow(disp(im[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255,
                 interpolation="nearest")
        a.set_title(t, fontsize=9.5)
        a.axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "post_check_00_9.png")
fig.savefig(p, dpi=135)
plt.close(fig)
print("wrote", p)

