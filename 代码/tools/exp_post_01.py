# -*- coding: utf-8 -*-
"""01 上试相干后处理：看钩状碎片是否消失，同时看指标代价。"""
import os
import sys
import time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
sys.path.insert(0, os.path.join(ROOT, "代码", "tools"))

from common.metrics import (noise_sigma_white, modulation_visibility,  # noqa: E402
                           artifact_density, bandpass_ncc)
from post_coherent import coherent_post  # noqa: E402

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


raw = load(os.path.join(BASE, "待处理图像", "01.bmp"))
ref = load(os.path.join(BASE, "待处理图像", "01-1.bmp"))
v2 = load(os.path.join(ROOT, "结果_v2", "wff", "task_01_wff.bmp"))

cfgs = [("σ6", 6.0, 2.0), ("σ10", 10.0, 2.0), ("σ14", 14.0, 2.5)]
outs = {}
print("基准 v2        σ白 %.3f  V %.3f  art %.5f" % (
    noise_sigma_white(v2), modulation_visibility(v2)[1], artifact_density(v2)))
print("参考 01-1      σ白 %.3f  V %.3f  art %.5f" % (
    noise_sigma_white(ref), modulation_visibility(ref)[1], artifact_density(ref)))
for name, sa, si in cfgs:
    t0 = time.time()
    o, coh, th = coherent_post(v2, sigma_along=sa, sigma_iso=si)
    dt = time.time() - t0
    outs[name] = o
    print("%-8s σ白 %.3f  V %.3f  art %.5f  (%.1fs, coh p50=%.2f)"
          % (name, noise_sigma_white(o), modulation_visibility(o)[1],
             artifact_density(o), dt, np.median(coh)))
print("bandpass_ncc(raw,v2)=%.4f  bandpass_ncc(raw,ref)=%.4f"
      % (bandpass_ncc(raw, v2), bandpass_ncc(raw, ref)))

y0, x0, s = 380, 760, 400
fig, axs = plt.subplots(2, 3, figsize=(10.5, 7))
panels = [("参考 01-1", ref), ("v2 原始输出", v2), ("v2 + 切向σ6", outs["σ6"]),
          ("v2 + 切向σ10", outs["σ10"]), ("v2 + 切向σ14", outs["σ14"]), ("原始 01", raw)]
for i, (t, im) in enumerate(panels):
    a = axs[i // 3, i % 3]
    a.imshow(disp(im[y0:y0 + s, x0:x0 + s]), cmap="gray", vmin=0, vmax=255,
             interpolation="nearest")
    a.set_title(t, fontsize=9.5)
    a.axis("off")
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "post_01_sweep.png")
fig.savefig(p, dpi=135)
plt.close(fig)
print("wrote", p)

