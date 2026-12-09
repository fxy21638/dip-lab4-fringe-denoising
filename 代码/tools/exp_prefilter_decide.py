# -*- coding: utf-8 -*-
"""决定性对照：裸 WFF vs "预滤波→WFF"，同一局部同一窗宽。

这是判断"先滤一遍再后续"到底有没有用的唯一可靠方式：
数字（尤其 σ白）在低通之后会崩溃性变小，不能作为判据。
"""
import os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from prefilter.adaptive_prefilter import impulse_guard, iso_lowpass, tangent_smooth
from 传统方法.wff import wff_denoise

WFF_KW = dict(periods=(12, 18, 26, 36, 50, 70), n_orient=8, sigma_factor=6.0, power=8.0, thresh=0.0)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUT = os.path.join(ROOT, "结果", "对比图")


def load(n):
    return np.asarray(Image.open(os.path.join(BASE, "待处理图像", n + ".bmp")).convert("L"), np.float64)


for name, y0, x0, hw in (("01", 300, 700, 320), ("9", 300, 700, 320)):
    a = load(name)
    wff_only = load_wff = np.asarray(
        Image.open(os.path.join(ROOT, "结果", "wff", f"task_{name}_wff.bmp")).convert("L"), np.float64)

    pre_a = iso_lowpass(impulse_guard(a, 3), 1.0)
    pre_b = tangent_smooth(a, 25)
    out_a = wff_denoise(pre_a, bg_radius=61, **WFF_KW)
    out_b = wff_denoise(pre_b, bg_radius=61, **WFF_KW)

    panels = [("原始", a), ("裸 WFF", wff_only),
              ("中值3+高斯1.0 → WFF", out_a), ("切向25 → WFF", out_b)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4))
    for ax, (t, im) in zip(axs.ravel(), panels):
        c = im[y0:y0 + hw, x0:x0 + hw]
        lo, hi = np.percentile(c, 2), np.percentile(c, 98)
        ax.imshow(np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255),
                  cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, f"prefilter_{name}_decide.png")
    fig.savefig(p, dpi=125)
    plt.close(fig)
    print("wrote", p)
