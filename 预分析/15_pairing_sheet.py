# -*- coding: utf-8 -*-
"""Step 15: visual pairing sheet -- raw vs processed, same 1:1 crop.

Left column: raw (no -1)   Right column: processed (-1)
Lets a human verify the pairing and spot which processed results are 'error demos'.
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def visibility(a, sigma=6):
    sm = gaussian_filter(a, sigma)
    med = np.median(sm)
    thr = 0.5 * (np.percentile(sm, 99) - np.percentile(sm, 1))
    act = np.abs(sm - med) > 0.25 * thr
    if act.sum() < 500:
        return float("nan")
    b = 0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5))
    return float(b / (med + 1e-9))

def immerkaer(a):
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    c = (a[:-2, :-2] * M[0, 0] + a[:-2, 1:-1] * M[0, 1] + a[:-2, 2:] * M[0, 2]
         + a[1:-1, :-2] * M[1, 0] + a[1:-1, 1:-1] * M[1, 1] + a[1:-1, 2:] * M[1, 2]
         + a[2:, :-2] * M[2, 0] + a[2:, 1:-1] * M[2, 1] + a[2:, 2:] * M[2, 2])
    return float(np.sqrt(np.pi / 2) / 6 * np.mean(np.abs(c)))

SCENES = [(IDEAL, "00"), (IDEAL, "01"), (IDEAL, "02"), (IDEAL, "03"),
          (IDEAL, "04"), (IDEAL, "05"), (NOISY, "01"), (NOISY, "3")]

CW, CH = 520, 340   # crop size

fig, axs = plt.subplots(len(SCENES), 2, figsize=(10.5, 3.0 * len(SCENES)))
for i, (d, n) in enumerate(SCENES):
    raw = load(os.path.join(d, n + ".bmp"))
    pro = load(os.path.join(d, n + "-1.bmp"))
    h, w = raw.shape
    cy, cx = int(h * 0.45), int(w * 0.50)
    y0, x0 = max(0, cy - CH // 2), max(0, cx - CW // 2)
    for j, (img, tag) in enumerate(((raw, "原始图像"), (pro, "老师处理结果"))):
        c = img[y0:y0 + CH, x0:x0 + CW]
        ax = axs[i, j]
        ax.imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        fold = "理想去噪效果" if d == IDEAL else "待处理图像"
        nm = n + ".bmp" if j == 0 else n + "-1.bmp"
        ax.set_title(f"{fold}\\{nm}  [{tag}]   V={visibility(img):.3f}  σ白={immerkaer(img):.1f}",
                     fontsize=9)
        ax.axis("off")
fig.suptitle("配对核对：左 = 原始图像（无 -1）   右 = 老师处理过后的图像（带 -1）\n"
             "同一场景、同一裁剪位置、1:1 像素", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "配对核对.png"), dpi=115)
print("saved 配对核对.png")
