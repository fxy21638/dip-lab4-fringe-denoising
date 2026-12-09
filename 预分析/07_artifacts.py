# -*- coding: utf-8 -*-
"""Step 7: histogram fine structure (JPEG comb?), 8x8 blockiness, noisy<->noisy pairing."""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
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

def files(d):
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith(".bmp")]

# ---- 1. exact 256-bin histogram, background patch ----
print("=== exact value frequencies, background patch 300x300 ===")
for d, f in ((NOISY, "01.bmp"), (NOISY, "9.bmp"), (IDEAL, "00.bmp"), (NOISY, "3-1.bmp")):
    a = load(os.path.join(d, f))[20:320, 20:320].astype(int)
    c = np.bincount(a.ravel(), minlength=256)
    top = np.argsort(c)[::-1][:12]
    print(f"{f:8s} top values (value:count): " + ", ".join(f"{v}:{c[v]}" for v in sorted(top)))
    # comb spacing: autocorrelation of the histogram
    h = c.astype(float); h -= h.mean()
    ac = np.correlate(h, h, mode="full")[len(h) - 1:]
    ac /= ac[0]
    peaks = [(i, round(float(ac[i]), 3)) for i in range(5, 60) if ac[i] > ac[i - 1] and ac[i] > ac[i + 1] and ac[i] > 0.05]
    print(f"         comb peaks (lag, corr): {peaks[:6]}")

# ---- 2. blockiness ----
print("\n=== 8x8 blocking metric: mean |dI| across x=8k vs elsewhere ===")
rows = []
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        a = load(os.path.join(d, f))
        dx = np.abs(np.diff(a, axis=1))
        cols = np.arange(8, dx.shape[1], 8)
        bnd = dx[:, cols - 1].mean()
        all_ = dx.mean()
        dy = np.abs(np.diff(a, axis=0))
        rows8 = np.arange(8, dy.shape[0], 8)
        bndy = dy[rows8 - 1, :].mean()
        all_y = dy.mean()
        rows.append({"group": tag, "file": f,
                     "block_ratio_x": round(float(bnd / all_), 3),
                     "block_ratio_y": round(float(bndy / all_y), 3)})
        print(f"{tag:6}{f:10} ratio_x={bnd/all_:.3f}  ratio_y={bndy/all_y:.3f}")

# ---- 3. noisy <-> noisy pairing (are any frames of the same scene?) ----
from scipy.ndimage import gaussian_filter
def feat(a, factor=4, sigma=5):
    H, W = a.shape
    b = a[:H // factor * factor, :W // factor * factor]
    b = b.reshape(H // factor, factor, W // factor, factor).mean(axis=(1, 3))
    b = gaussian_filter(b, sigma)
    b = b - gaussian_filter(b, sigma * 4)      # remove illumination, keep envelope structure
    return (b - b.mean()) / (b.std() + 1e-12)

nf = files(NOISY)
F = {f: feat(load(os.path.join(NOISY, f))) for f in nf}
M = np.zeros((len(nf), len(nf)))
for i, a_ in enumerate(nf):
    for j, b_ in enumerate(nf):
        A, B = F[a_], F[b_]
        h, w = min(A.shape[0], B.shape[0]), min(A.shape[1], B.shape[1])
        M[i, j] = float((A[:h, :w] * B[:h, :w]).mean())
fig, ax = plt.subplots(figsize=(8.6, 7.4))
im = ax.imshow(M, cmap="viridis", vmin=-0.2, vmax=1.0)
ax.set_xticks(range(len(nf))); ax.set_xticklabels(nf, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(nf))); ax.set_yticklabels(nf, fontsize=8)
for i in range(len(nf)):
    for j in range(len(nf)):
        if i != j:
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="w" if M[i, j] < 0.5 else "k")
ax.set_title("noisy<->noisy envelope NCC (off-diagonal ~1 means same scene)")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pairing_noisy_noisy.png"), dpi=110)
plt.close(fig)
print("\nnoisy<->noisy envelope NCC, best match per image:")
for i, f in enumerate(nf):
    o = np.argsort(M[i])[::-1]
    o = [k for k in o if k != i]
    print(f"  {f:9s} -> {nf[o[0]]:9s} {M[i, o[0]]:+.3f} | {nf[o[1]]:9s} {M[i, o[1]]:+.3f}")

with open(os.path.join(OUT, "jpeg_blockiness.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=2)
