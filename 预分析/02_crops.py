# -*- coding: utf-8 -*-
"""Step 2: pixel-level crops (1:1 zoom) to characterise noise texture/grains."""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOISY = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))

SEL = [(NOISY, "01.bmp"), (NOISY, "5.bmp"), (NOISY, "9.bmp"),
       (NOISY, "01-1.bmp"), (NOISY, "3-1.bmp"), (NOISY, "12.bmp"),
       (IDEAL, "00.bmp"), (IDEAL, "01.bmp"), (IDEAL, "01-1.bmp")]

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float32)

# ---- figure A: 200x200 crops, background + fringe region ----
fig, axs = plt.subplots(len(SEL), 2, figsize=(9, 4.2 * len(SEL)))
for i, (d, f) in enumerate(SEL):
    a = load(os.path.join(d, f))
    h, w = a.shape
    # background patch: top-left, avoid the very border
    bg = a[60:60 + 200, 60:60 + 200]
    # fringe patch: centred on pattern centroid-ish
    cy, cx = h // 2, w // 2
    fr = a[cy - 100:cy + 100, cx - 100:cx + 100]
    for j, (patch, tag) in enumerate(((bg, "background"), (fr, "centre"))):
        axs[i, j].imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axs[i, j].set_title(f"{f} | {tag} | std={patch.std():.1f}", fontsize=9)
        axs[i, j].axis("off")
fig.suptitle("200x200 native-resolution crops (displayed magnified, nearest neighbour)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "crops_200px.png"), dpi=100)
plt.close(fig)

# ---- figure B: same, but 40x40 ultra zoom on background to reveal grain structure ----
fig, axs = plt.subplots(3, 5, figsize=(15, 9))
axs = axs.ravel()
for k, (d, f) in enumerate(SEL[:9]):
    a = load(os.path.join(d, f))
    p = a[300:340, 300:340]
    axs[k].imshow(p, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[k].set_title(f"{f}\nstd={p.std():.1f} mean={p.mean():.1f}", fontsize=8)
    axs[k].axis("off")
for k in range(len(SEL), len(axs)):
    axs[k].axis("off")
fig.suptitle("40x40 background crops - noise grain structure", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "crops_40px.png"), dpi=100)
plt.close(fig)
print("done")
