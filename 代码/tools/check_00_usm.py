# -*- coding: utf-8 -*-
"""00 的边缘增强对比：不锐化 vs 两档 USM。"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.metrics import nr_report

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def usm(img, k, r):
    return img + k * (img - gaussian_filter(img, r))


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


raw = load(os.path.join(BASE, "理想去噪效果", "00.bmp"))
ref = load(os.path.join(BASE, "理想去噪效果", "00-1.bmp"))
v2 = load(os.path.join(ROOT, "结果_v2", "wff", "ideal_00_wff.bmp"))

panels = [("原始 00", raw), ("老师结果 00-1", ref), ("v2 未锐化", v2),
          ("+USM k=0.6 r=1.0", usm(v2, 0.6, 1.0)), ("+USM k=1.0 r=1.5", usm(v2, 1.0, 1.5))]
y0, x0, hw = 300, 700, 320
fig, axs = plt.subplots(1, 5, figsize=(16.6, 4.4))
for ax, (t, im) in zip(axs, panels):
    ax.imshow(disp(im[y0:y0 + hw, x0:x0 + hw]), cmap="gray", vmin=0, vmax=255,
              interpolation="nearest")
    ax.set_title(t, fontsize=9)
    ax.axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "check_00_usm.png")
fig.savefig(p, dpi=125)
plt.close(fig)
print("wrote", p)

for t, im in panels[2:]:
    r = nr_report(im)
    print(f"{t:18s} V={r['V']:.3f}  σ白={r['sigma_white']:.2f}  art={r['artifact_density']:.5f}")
