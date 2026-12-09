# -*- coding: utf-8 -*-
"""Step 5: noise model identification + detail crops + improved local SNR."""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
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

# ---------- block std vs mean : additive vs multiplicative ----------
rows = []
fig, axs = plt.subplots(3, 5, figsize=(18, 9))
axs = axs.ravel()
sel_all = [(NOISY, f) for f in files(NOISY)]
for k, (d, f) in enumerate(sel_all[:15]):
    a = load(os.path.join(d, f))
    H, W = a.shape
    B = 48
    nb_y, nb_x = H // B, W // B
    blocks = a[:nb_y * B, :nb_x * B].reshape(nb_y, B, nb_x, B)
    mu = blocks.mean(axis=(1, 3)).ravel()
    sd = blocks.std(axis=(1, 3)).ravel()
    # robust linear fit sd = alpha*mu + beta on the lower envelope (noise-dominated blocks)
    A = np.vstack([mu, np.ones_like(mu)]).T
    coef, *_ = np.linalg.lstsq(A, sd, rcond=None)
    r = np.corrcoef(mu, sd)[0, 1]
    rows.append({"file": f, "sd_vs_mean_slope": round(float(coef[0]), 4),
                 "sd_vs_mean_intercept": round(float(coef[1]), 2),
                 "corr": round(float(r), 3),
                 "mu_range": [round(float(mu.min()), 1), round(float(mu.max()), 1)],
                 "sd_median": round(float(np.median(sd)), 2)})
    if k < 15:
        axs[k].scatter(mu, sd, s=4, alpha=0.6)
        axs[k].set_title(f"{f} r={r:.2f} slope={coef[0]:.3f}", fontsize=8)
        axs[k].set_xlabel("block mean", fontsize=7)
        axs[k].set_ylabel("block std", fontsize=7)
for k in range(len(sel_all), len(axs)):
    axs[k].axis("off")
fig.suptitle("local std vs local mean (48x48 blocks) - tests multiplicative vs additive noise", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "noise_model.png"), dpi=100)
plt.close(fig)

print(f"{'file':10}{'slope':>8}{'intercept':>11}{'corr':>7}{'mu_min':>8}{'mu_max':>8}{'sd_med':>8}")
for r in rows:
    print(f"{r['file']:10}{r['sd_vs_mean_slope']:8.3f}{r['sd_vs_mean_intercept']:11.2f}"
          f"{r['corr']:7.2f}{r['mu_range'][0]:8.1f}{r['mu_range'][1]:8.1f}{r['sd_median']:8.2f}")

# ---------- background-region amplitude distribution ----------
print("\nbackground distribution shape (top-left 300x300):")
print(f"{'file':10}{'mean':>8}{'std':>8}{'skew':>8}{'kurt':>8}{'range':>8}")
dist = []
for d, f in sel_all:
    a = load(os.path.join(d, f))[20:320, 20:320]
    z = (a - a.mean()) / (a.std() + 1e-12)
    sk = float(np.mean(z ** 3)); ku = float(np.mean(z ** 4))
    dist.append({"file": f, "skew": round(sk, 3), "kurt": round(ku, 3)})
    print(f"{f:10}{a.mean():8.1f}{a.std():8.1f}{sk:8.3f}{ku:8.3f}{str((int(a.min()), int(a.max()))):>8}")

# ---------- detail crops at 1:1 ----------
DET = [(NOISY, "9.bmp"), (NOISY, "12.bmp"), (NOISY, "01-1.bmp"), (NOISY, "3-1.bmp"),
       (IDEAL, "00-1.bmp"), (IDEAL, "03.bmp")]
fig, axs = plt.subplots(2, 6, figsize=(21, 7.2))
for j, (d, f) in enumerate(DET):
    a = load(os.path.join(d, f))
    h, w = a.shape
    cy, cx = int(h * 0.45), int(w * 0.5)
    c = a[cy - 150:cy + 150, cx - 300:cx + 300]
    axs[0, j].imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[0, j].set_title(f"{f} 600x300 @1:1", fontsize=9)
    axs[0, j].axis("off")
    left = a[cy - 150:cy + 150, 20:140]
    axs[1, j].imshow(left, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axs[1, j].set_title(f"{f} left edge 120px wide", fontsize=9)
    axs[1, j].axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "detail_1to1.png"), dpi=100)
plt.close(fig)

# ---------- improved local peak prominence ----------
WIN, HOP = 128, 64
def local_pnr(a):
    H, W = a.shape
    ys = list(range(0, H - WIN + 1, HOP)); xs = list(range(0, W - WIN + 1, HOP))
    out = np.zeros((len(ys), len(xs)))
    wy = np.hanning(WIN)[:, None]; wx = np.hanning(WIN)[None, :]
    f = np.fft.fftfreq(WIN)
    FY, FX = np.meshgrid(f, f, indexing="ij")
    R = np.sqrt(FY ** 2 + FX ** 2)
    band = R > 4.0 / WIN
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            w = a[y:y + WIN, x:x + WIN]
            w = (w - w.mean()) * wy * wx
            F = np.abs(np.fft.fft2(w))
            Fb = F[band]
            out[i, j] = Fb.max() / (np.median(Fb) + 1e-9)
    return out

print("\nlocal peak prominence (max/median in spectrum), median & p95:")
for d, f in sel_all:
    a = load(os.path.join(d, f))
    P = local_pnr(a)
    print(f"  {f:10} med={np.median(P):6.2f}  p95={np.percentile(P, 95):6.2f}  max={P.max():6.2f}")

with open(os.path.join(OUT, "noise_model.json"), "w", encoding="utf-8") as fh:
    json.dump({"block_regression": rows, "distribution": dist}, fh, ensure_ascii=False, indent=2)
