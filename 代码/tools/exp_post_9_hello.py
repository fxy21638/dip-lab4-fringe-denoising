# -*- coding: utf-8 -*-
"""9 上比 coh 门限：低门限会出蛾翅状条纹，抬高门限让弱相干区走各向同性。"""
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

from common.metrics import noise_sigma_white, modulation_visibility, artifact_density  # noqa: E402
from post_coherent import coherent_post  # noqa: E402

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


v2 = load(os.path.join(ROOT, "结果_v2", "wff", "task_9_wff.bmp"))
cfgs = [("lo.25 σ10", 10.0, 8.0, 0.25, 0.70), ("lo.45 σ10", 10.0, 8.0, 0.45, 0.85),
        ("lo.45 σ7", 7.0, 8.0, 0.45, 0.85)]
outs = {}
for tag, sa, si, clo, chi in cfgs:
    o, coh, th = coherent_post(v2, sigma_along=sa, sigma_iso=si, coh_lo=clo, coh_hi=chi)
    outs[tag] = o
    print("%-11s σ白 %.4f V %.3f art %.5f  coh(hi-clip)frac=%.2f"
          % (tag, noise_sigma_white(o), modulation_visibility(o)[1], artifact_density(o),
             float((coh > clo).mean())))

y0, x0, s = 300, 660, 420
panels = [("v2", v2)] + [(t, outs[t]) for t in outs]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.9))
for i, (t, im) in enumerate(panels):
    axs[i].imshow(disp(im[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
    axs[i].set_title(t, fontsize=9.5)
    axs[i].axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "post_9_cohgate.png")
fig.savefig(p, dpi=140)
plt.close(fig)
print("wrote", p)

