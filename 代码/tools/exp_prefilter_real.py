# -*- coding: utf-8 -*-
"""前置滤波实测（真实图）：分型 → 三种算子 → 各自再进 WFF，全部出图 + 出数。

图先看，数字后看：每张图的 8 格是同一局部、同一窗宽，能直接判断
"噪声有没有被去掉 / 条纹有没有被抹 / 有没有方向性拖影或块状痕迹"。
"""
import os, sys, time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from prefilter.adaptive_prefilter import classify, impulse_guard, iso_lowpass, tangent_smooth
from common.metrics import nr_report
from 传统方法.wff import wff_denoise

WFF_KW = dict(periods=(12, 18, 26, 36, 50, 70), n_orient=8, sigma_factor=6.0, power=8.0, thresh=0.0)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUT = os.path.join(ROOT, "结果", "对比图")


def load(n, folder="待处理图像"):
    return np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)


def wff(a):
    return wff_denoise(a, bg_radius=61, **WFF_KW)


def sheet(name, crops, panels):
    """panels: [(标题, 图), ...]"""
    y0, x0, h, w = crops
    n = len(panels)
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 7.2))
    for ax, (title, im) in zip(axs.ravel(), panels):
        c = im[y0:y0 + h, x0:x0 + w]
        lo, hi = np.percentile(c, 2), np.percentile(c, 98)
        ax.imshow(np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255),
                  cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, f"prefilter_{name}_v2.png")
    fig.savefig(p, dpi=115)
    plt.close(fig)
    print("  wrote", p)


for name, crop in (("01", (300, 700, 320, 320)), ("9", (300, 700, 320, 320))):
    a = load(name)
    info = classify(a)
    print(f"\n=== {name} ===  类型={info['type']}  高频σ中位={info['sigma']:.1f}  平坦度={info['flatness']:.2f}")
    print("  各环比: " + " ".join(f"{v:6.1f}" for v in info["sigma_bands"]))

    t0 = time.time()
    pre_w = iso_lowpass(impulse_guard(a, 3), 1.0)      # 白噪声型：中值+高斯1.0
    pre_w2 = iso_lowpass(a, 1.5)                       # 白噪声型：纯高斯1.5
    pre_t15 = tangent_smooth(a, 15)                    # 有色型：切向15
    pre_t25 = tangent_smooth(a, 25)                    # 有色型：切向25
    print(f"  预滤波耗时 {time.time()-t0:.1f}s")

    out_w, out_w2 = wff(pre_w), wff(pre_w2)
    out_t15, out_t25 = wff(pre_t15), wff(pre_t25)

    panels = [("原始", a), ("中值3+高斯1.0", pre_w), ("高斯1.5", pre_w2),
              ("切向15", pre_t15), ("切向25", pre_t25)]
    panels += [(f"中值3+高斯1.0 → WFF\nσ白={nr_report(out_w)['sigma_white']:.2f}", out_w),
               (f"切向15 → WFF\nσ白={nr_report(out_t15)['sigma_white']:.2f}", out_t15),
               (f"切向25 → WFF\nσ白={nr_report(out_t25)['sigma_white']:.2f}", out_t25)]
    sheet(name, crop, panels)

    print(f"{'变体':16s}{'σ白(谱)':>9}{'V':>8}{'art':>9}")
    for tag, im in (("原始", a), ("中值3+高斯1.0", pre_w), ("高斯1.5", pre_w2),
                    ("切向15", pre_t15), ("切向25", pre_t25),
                    ("- → WFF", out_w), ("切向15 → WFF", out_t15), ("切向25 → WFF", out_t25)):
        r = nr_report(im)
        print(f"{tag:16s}{r['sigma_white']:9.3f}{r['V']:8.4f}{r['artifact_density']:9.5f}")
