# -*- coding: utf-8 -*-
"""把"按噪声类型适配的 WFF 参数"用到真实图上，与现用输出并排。

白噪声图（01）：预滤波=中值3+高斯1.0，sf=6 / p=4 / th=0
有色噪声图（9/12）：sf=3 / p=8 / th=1.5，预滤波分别取 无 与 中值3+高斯1.0
"""
import os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from 传统方法.wff import wff_denoise
from prefilter.adaptive_prefilter import impulse_guard, iso_lowpass, classify
from common.metrics import modulation_visibility

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
PER = (12, 18, 26, 36, 50, 70)


def load(n, folder="待处理图像"):
    return np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)


def run(name, folder, cfg, pre=None):
    a = load(name, folder)
    src = a if pre is None else pre(a)
    out = wff_denoise(src, bg_radius=61, periods=PER, n_orient=8, **cfg)
    return a, out


CFG_W = dict(sigma_factor=6.0, power=4.0, thresh=0.0)
CFG_C = dict(sigma_factor=3.0, power=8.0, thresh=1.5)


def pre_guard(a):
    return iso_lowpass(impulse_guard(a, 3), 1.0)


for name, cfg, tag in (("01", CFG_W, "I"), ("9", CFG_C, "II"), ("12", CFG_C, "II")):
    a = load(name)
    info = classify(a)
    print(f"\n{name}: 类型={info['type']} 平坦度={info['flatness']:.2f}")
    cur = np.asarray(Image.open(os.path.join(ROOT, "结果", "wff", f"task_{name}_wff.bmp")).convert("L"), np.float64)
    _, new_nopre = run(name, "待处理图像", cfg, None)
    _, new_pre = run(name, "待处理图像", cfg, pre_guard)

    panels = [("原始", a), ("现用输出 sf6/p8/th0", cur),
              (f"适配(sf={cfg['sigma_factor']:.0f},p={cfg['power']:.0f},th={cfg['thresh']:.1f})", new_nopre),
              ("适配+预滤波(中值3+高斯1.0)", new_pre)]
    for t, im in panels[1:]:
        print(f"  {t:34s} V={modulation_visibility(im)[1]:.4f}")

    y0, x0, hw = 300, 700, 320
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 7.6))
    for ax, (t, im) in zip(axs.ravel(), panels):
        c = im[y0:y0 + hw, x0:x0 + hw]
        lo, hi = np.percentile(c, 2), np.percentile(c, 98)
        ax.imshow(np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255),
                  cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(ROOT, "结果", "对比图", f"adapted_real_{name}.png")
    fig.savefig(p, dpi=125)
    plt.close(fig)
    print("  wrote", p)
