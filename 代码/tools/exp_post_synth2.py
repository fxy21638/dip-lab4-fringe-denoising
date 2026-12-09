# -*- coding: utf-8 -*-
"""1) 合成数据中等噪声下后处理代价；2) 全图展示版对照（01 / 9）。"""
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
sys.path.insert(0, os.path.join(ROOT, "代码", "传统方法"))

from common.synth import make_pair  # noqa: E402
from wff import wff_filter  # noqa: E402
from post_coherent import coherent_post  # noqa: E402

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 255) - b) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def disp(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


print("== 合成（period 30 / sf6 p8）==")
for sig in (25.0, 45.0):
    for seed in (1, 2):
        clean, noisy, meta = make_pair(H=320, W=384, period_px=30, noise="none", seed=seed)
        cf = meta["clean_f"]
        rng = np.random.default_rng(100 + seed)
        noisy_f = np.clip(cf + rng.normal(0, sig, cf.shape), 0, 255)
        clean_f = np.clip(cf, 0, 255)
        out = wff_filter(noisy_f, sigma_factor=6.0, power=8, thresh=0.0)
        post, coh, th = coherent_post(out, sigma_along=10.0, sigma_iso=8.0,
                                      coh_lo=0.45, coh_hi=0.85)
        print("  σ=%2.0f seed%d  PSNR wff %.2f  post %.2f  (%+.2f dB)"
              % (sig, seed, psnr(out, clean_f), psnr(post, clean_f),
                 psnr(post, clean_f) - psnr(out, clean_f)))

print("== 全图对照 ==")
fig, axs = plt.subplots(2, 3, figsize=(13.2, 5.4))
rows = [
    ("01", os.path.join(BASE, "待处理图像", "01.bmp"), os.path.join(BASE, "待处理图像", "01-1.bmp")),
    ("9", os.path.join(BASE, "待处理图像", "9.bmp"), os.path.join(BASE, "待处理图像", "9-1.bmp")
     if os.path.exists(os.path.join(BASE, "待处理图像", "9-1.bmp")) else None),
]
for i, (name, raw_p, ref_p) in enumerate(rows):
    panels = [("原始", load(raw_p))]
    if ref_p:
        panels.append(("老师结果", load(ref_p)))
    else:
        panels.append(("v2 (WFF)", load(os.path.join(ROOT, "结果_v2", "wff", f"task_{name}_wff.bmp"))))
    panels.append(("v3 最终", load(os.path.join(ROOT, "结果_v2", "wff_post_usm", f"task_{name}_wff.bmp"))))
    for j, (t, im) in enumerate(panels):
        a = axs[i, j]
        a.imshow(disp(im), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        a.set_title(f"{name}.bmp  {t}", fontsize=10)
        a.axis("off")
    axs[i, 2].axis("off") if False else None
fig.tight_layout()
p = os.path.join(ROOT, "结果", "对比图", "v3_full_01_9.png")
fig.savefig(p, dpi=120)
plt.close(fig)
print("wrote", p)
