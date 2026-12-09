# -*- coding: utf-8 -*-
"""显示增强：把最终结果提亮（医学影像式窗宽窗位 / CLAHE / 伽马）。

⚠️ 这一步只改显示，不改去噪数据；指标仍用未拉伸版本。
"""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False
from skimage.exposure import equalize_adapthist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTDIR = os.path.join(ROOT, "结果", "新方法")

a = np.asarray(Image.open(os.path.join(OUTDIR, "ideal00_FINAL.png")).convert("L"), dtype=np.float64)
med = float(np.median(a))
print(f"原图: mean={a.mean():.1f} median={med:.1f} p1={np.percentile(a,1):.1f} p99={np.percentile(a,99):.1f}")


def window_level(x, level, width):
    lo = level - width / 2.0
    return np.clip((x - lo) / max(width, 1e-6) * 255.0, 0, 255)


def pct_stretch(x, lo_p, hi_p):
    lo, hi = np.percentile(x, [lo_p, hi_p])
    return np.clip((x - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255)


def gamma(x, g):
    return np.clip((x / 255.0) ** g * 255.0, 0, 255)


V = {
    "原样品(灰)": a,
    "窗宽窗位 120/150": window_level(a, med, 120),
    "窗宽窗位 100/110": window_level(a, med, 100),
    "p5-p95 拉伸": pct_stretch(a, 5, 95),
    "CLAHE clip.01": equalize_adapthist(np.clip(a, 0, 255) / 255.0, kernel_size=64, clip_limit=0.01) * 255,
    "伽马 0.7": gamma(a, 0.7),
}

print(f"\n{'版本':20s}{'mean':>8}{'std':>8}{'两端占比':>10}")
for k, v in V.items():
    print(f"{k:20s}{v.mean():8.1f}{v.std():8.2f}{100*(((v<=2).mean())+((v>=253).mean())):9.1f}%")

for k, v in V.items():
    fn = os.path.join(OUTDIR, "ideal00_disp_" + k.replace(" ", "_").replace("/", "-").replace(".", "") + ".png")
    Image.fromarray(np.clip(v, 0, 255).astype(np.uint8), "L").save(fn)

PN = list(V.items())
fig, axs = plt.subplots(2, len(PN), figsize=(3.3 * len(PN), 7.4))
for c, (lab, im) in enumerate(PN):
    axs[0, c].imshow(im[::4, ::4], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=9)
    axs[0, c].axis("off")
    axs[1, c].imshow(im[300:700, 700:1100], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("显示增强（只改显示，不改数据）—— ideal/00", fontsize=13)
fig.tight_layout()
o = os.path.join(ROOT, "结果", "对比图", "new_34_display.png")
fig.savefig(o, dpi=105)
plt.close(fig)
print("\nsaved", o)
