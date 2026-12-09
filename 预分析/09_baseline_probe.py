# -*- coding: utf-8 -*-
"""Step 9: baseline probe -- quantify how badly simple filters fail.

Not the deliverable; a diagnostic that justifies the method selection and
calibrates the expected operating point (fringe period ~20-40 px vs noise sd ~74).
"""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def visibility(img, sigma_ref=6):
    """Fringe modulation estimated after matched smoothing, plus background noise sd."""
    sm = gaussian_filter(img, sigma_ref)
    med = np.median(sm)
    # active (fringe) mask from the heavily smoothed image
    thr = 0.5 * (np.percentile(sm, 99) - np.percentile(sm, 1))
    act = np.abs(sm - med) > 0.25 * thr
    if act.sum() < 500:
        return np.nan, np.nan
    b = 0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5))
    # residual high-frequency content as a noise proxy (same band as the original noise)
    hp = img - gaussian_filter(img, 2.0)
    n = float(hp.std())
    return float(b), n

F = "01.bmp"
a = load(os.path.join(NOISY, F))

defs = [("input", a)]
for s in (1, 2, 4, 8, 12):
    defs.append((f"gauss σ={s}", gaussian_filter(a, s)))
for k in (3, 5, 9):
    defs.append((f"median {k}x{k}", median_filter(a, size=k)))
for k in (5, 9):
    defs.append((f"mean box {k}x{k}", uniform_filter(a, size=k)))

print(f"{'operator':16}{'mod_b':>9}{'noise_hp':>10}{'b/noise':>9}{'contrast_gain':>14}")
base_b, base_n = visibility(a)
rows = []
for name, img in defs:
    b, n = visibility(img)
    rows.append({"op": name, "mod_b": round(b, 2), "noise": round(n, 2),
                 "ratio": round(b / n, 3), "gain": round(b / base_b, 3)})
    print(f"{name:16}{b:9.2f}{n:10.2f}{b/n:9.3f}{b/base_b:14.3f}")

print(f"\nreference folder (ideal) for comparison:")
for f in ("00.bmp", "01.bmp", "03.bmp"):
    b, n = visibility(load(os.path.join(IDEAL, f)))
    print(f"  ideal/{f:8} mod_b={b:7.2f} noise_hp={n:7.2f} b/noise={b/n:6.3f}")

# montage
fig, axs = plt.subplots(2, 6, figsize=(20, 6.6))
axs = axs.ravel()
for k, (name, img) in enumerate(defs[:12]):
    h, w = img.shape
    c = img[400:700, 700:1000]
    axs[k].imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[k].set_title(name, fontsize=10)
    axs[k].axis("off")
fig.suptitle(f"baseline behaviour of simple filters on {F} (300x300 crop, 1:1)", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "baseline_probe.png"), dpi=100)
plt.close(fig)

with open(os.path.join(OUT, "baseline_probe.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=2)
