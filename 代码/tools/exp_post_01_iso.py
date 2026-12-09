# -*- coding: utf-8 -*-
"""01 零场区支路力度扫描：σ_along 固定 10，改 σ_iso 与软切换门限。"""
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


ref = load(os.path.join(BASE, "待处理图像", "01-1.bmp"))
v2 = load(os.path.join(ROOT, "结果_v2", "wff", "task_01_wff.bmp"))

cfgs = [("iso4/lo.25", 4.0, 0.25, 0.70), ("iso8/lo.25", 8.0, 0.25, 0.70),
        ("iso12/lo.20", 12.0, 0.20, 0.60)]
outs = {}
for tag, si, clo, chi in cfgs:
    o, coh, th = coherent_post(v2, sigma_along=10.0, sigma_iso=si, coh_lo=clo, coh_hi=chi)
    outs[tag] = o
    print("%-12s σ白 %.4f  V %.3f  art %.5f" % (tag, noise_sigma_white(o),
                                                modulation_visibility(o)[1],
                                                artifact_density(o)))

y0, x0, s = 380, 760, 400
panels = [("参考 01-1", ref), ("v2", v2)] + [(t, outs[t]) for t in outs]
fig, axs = plt.subplots(2, 3, figsize=(10.5, 7))
for i, (t, im) in enumerate(panels[:6]):
    a = axs[i // 3, i % 3]
    a.imshow(disp(im[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255,
             interpolation="nearest")
    a.set_title(t, fontsize=9.5)
    a.axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "post_01_iso.png")
fig.savefig(p, dpi=135)
plt.close(fig)
print("wrote", p)
