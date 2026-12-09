# -*- coding: utf-8 -*-
"""单图对比：00（理想文件夹）—— 原始 / 老师结果 / 旧参数 / 新参数。

上两行是整图（各按自身 p2–p98 显示），下两行是同一处局部 4 联。
"""
import os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.metrics import modulation_visibility

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


raw = load(os.path.join(BASE, "理想去噪效果", "00.bmp"))
ref = load(os.path.join(BASE, "理想去噪效果", "00-1.bmp"))
old = load(os.path.join(ROOT, "结果", "wff", "ideal_00_wff.bmp"))
new = load(os.path.join(ROOT, "结果_v2", "wff", "ideal_00_wff.bmp"))

panels = [("原始 00", raw), ("老师结果 00-1（含强对比拉伸）", ref),
          ("旧参数 sf6/p8/th0", old), ("新参数（自动）", new)]

fig, axs = plt.subplots(2, 2, figsize=(12, 9.6), gridspec_kw=dict(hspace=0.22, wspace=0.08))
for ax, (t, im) in zip(axs.ravel(), panels):
    ax.imshow(disp(im), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    v = modulation_visibility(im)[1]
    ax.set_title(f"{t}\nV={v:.3f}  std={im.std():.1f}", fontsize=10, pad=6)
    ax.axis("off")
fig.suptitle("00.bmp：各图按自身 p2–p98 映射（未统一绝对幅度）", fontsize=11, y=0.98)
fig.tight_layout(rect=(0, 0, 1, 0.945))
p1 = os.path.join(ROOT, "结果", "对比图", "check_00_full.png")
fig.savefig(p1, dpi=120)
plt.close(fig)
print("wrote", p1)

# 局部
y0, x0, hw = 300, 700, 320
fig, axs = plt.subplots(1, 4, figsize=(13.4, 4.3))
for ax, (t, im) in zip(axs, panels):
    c = im[y0:y0 + hw, x0:x0 + hw]
    ax.imshow(disp(c), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(t, fontsize=9)
    ax.axis("off")
fig.tight_layout()
p2 = os.path.join(ROOT, "结果", "对比图", "check_00_crop.png")
fig.savefig(p2, dpi=130)
print("wrote", p2)
