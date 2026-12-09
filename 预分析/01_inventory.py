# -*- coding: utf-8 -*-
"""Step 1: inventory all BMP assets -> stats table + montage for visual inspection."""
import os, json
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOISY = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))

def stat(path):
    im = Image.open(path)
    info = {"name": os.path.basename(path), "mode": im.mode, "size": im.size,
            "format": im.format, "n_frames": getattr(im, "n_frames", 1)}
    a = np.asarray(im)
    info["shape"] = list(a.shape)
    info["dtype"] = str(a.dtype)
    g = a.astype(np.float64)
    if g.ndim == 3:
        g = g[..., :3].mean(axis=2)
    info.update({
        "min": float(g.min()), "max": float(g.max()),
        "mean": round(float(g.mean()), 3), "std": round(float(g.std()), 3),
        "median": float(np.median(g)),
        "p1": float(np.percentile(g, 1)), "p99": float(np.percentile(g, 99)),
        "p999": float(np.percentile(g, 99.9)),
        "n_unique": int(np.unique(a).size),
        "saturated_frac": round(float(((a == a.max()).mean() + (a == a.min()).mean())), 5),
    })
    return info

rows = []
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in sorted(os.listdir(d)):
        if f.lower().endswith(".bmp"):
            s = stat(os.path.join(d, f))
            s["group"] = tag
            rows.append(s)

with open(os.path.join(OUT, "inventory.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=2)

print(f"{'grp':6}{'file':10}{'mode':6}{'WxH':12}{'dtype':8}{'min':>6}{'max':>6}{'mean':>9}{'std':>8}{'uniq':>7}{'sat%':>7}")
for r in rows:
    print(f"{r['group']:6}{r['name']:10}{r['mode']:6}{r['size'][0]}x{r['size'][1]:<7}{r['dtype']:8}"
          f"{r['min']:6.0f}{r['max']:6.0f}{r['mean']:9.2f}{r['std']:8.2f}{r['n_unique']:7d}{100*r['saturated_frac']:7.3f}")

# ---------- montage ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(p, w=420):
    im = Image.open(p).convert("L")
    h = int(round(w * im.size[1] / im.size[0]))
    return np.asarray(im.resize((w, h), Image.LANCZOS))

for d, tag, fname in ((NOISY, "noisy", "montage_noisy.png"), (IDEAL, "ideal", "montage_ideal.png")):
    fs = [f for f in sorted(os.listdir(d)) if f.lower().endswith(".bmp")]
    n = len(fs)
    cols = 4
    rowsn = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rowsn, cols, figsize=(cols * 4.6, rowsn * 3.3))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for i, f in enumerate(fs):
        axs[i].imshow(load(os.path.join(d, f)), cmap="gray", vmin=0, vmax=255)
        axs[i].set_title(f, fontsize=10)
    fig.suptitle(f"{tag} ({n} images)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=110)
    plt.close(fig)
print("saved montages")
