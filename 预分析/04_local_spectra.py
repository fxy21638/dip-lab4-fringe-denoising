# -*- coding: utf-8 -*-
"""Step 4: local (windowed) spectral analysis.

For every 128x128 Hann window: find the dominant fringe peak, convert to
period + orientation, and estimate a local peak-to-noise ratio (PNR).
Produces maps + per-image statistics + scanline profiles + a stricter
pairing test using locally-normalised (envelope-free) correlation.
"""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))
WIN, HOP = 128, 64

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def files(d):
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith(".bmp")]

def local_maps(a):
    H, W = a.shape
    ys = range(0, H - WIN + 1, HOP)
    xs = range(0, W - WIN + 1, HOP)
    P = np.full((len(list(ys)), len(list(xs))), np.nan)
    O = np.full_like(P, np.nan)
    S = np.full_like(P, np.nan)
    wy = np.hanning(WIN)[:, None]
    wx = np.hanning(WIN)[None, :]
    f = np.fft.fftfreq(WIN)
    FY, FX = np.meshgrid(f, f, indexing="ij")
    R = np.sqrt(FY ** 2 + FX ** 2)
    valid = R > 3.0 / WIN
    ys = list(range(0, H - WIN + 1, HOP))
    xs = list(range(0, W - WIN + 1, HOP))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            w = a[y:y + WIN, x:x + WIN]
            w = (w - w.mean()) * wy * wx
            F = np.abs(np.fft.fft2(w))
            Fv = np.where(valid, F, 0.0)
            k = int(np.argmax(Fv))
            iy, ix = np.unravel_index(k, Fv.shape)
            if Fv[iy, ix] <= 0:
                continue
            rad = np.hypot(f[iy], f[ix])
            P[i, j] = 1.0 / rad
            O[i, j] = np.degrees(np.arctan2(f[iy], f[ix]))
            # PNR: peak energy in +-2 bin neighbourhood vs rest of band
            nb = Fv[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3]
            e = np.sum(nb ** 2)
            tot = np.sum(Fv ** 2) - e
            S[i, j] = e / tot if tot > 0 else 0.0
    return P, O, S

def roi_stats(P, O, S, pnr_thr=0.02):
    m = (S > pnr_thr) & np.isfinite(P) & (P > 8) & (P < 400)
    if m.sum() < 5:
        return {"roi_frac": 0.0}
    p = P[m]
    return {"roi_frac": round(float(m.mean()), 3),
            "period_med": round(float(np.median(p)), 1),
            "period_p10": round(float(np.percentile(p, 10)), 1),
            "period_p90": round(float(np.percentile(p, 90)), 1),
            "pnr_median": round(float(np.median(S[m])), 3),
            "orient_iqr": round(float(np.percentile(np.abs(((O[m] + 90) % 180) - 90), 75)), 2)}

res = {}
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        a = load(os.path.join(d, f))
        P, O, S = local_maps(a)
        res[(tag, f)] = (P, O, S, roi_stats(P, O, S))

print(f"{'grp':6}{'file':10}{'roi%':>7}{'T_med':>8}{'T_p10':>8}{'T_p90':>8}{'PNR':>8}")
for (tag, f), (P, O, S, st) in res.items():
    if "roi_frac" in st and st["roi_frac"] > 0:
        print(f"{tag:6}{f:10}{100*st['roi_frac']:7.1f}{st['period_med']:8.1f}"
              f"{st['period_p10']:8.1f}{st['period_p90']:8.1f}{st['pnr_median']:8.3f}")
    else:
        print(f"{tag:6}{f:10}   (no fringe bins above threshold)")

# ---------- maps for selected images ----------
SEL = [("noisy", "01.bmp"), ("noisy", "5.bmp"), ("noisy", "9.bmp"),
       ("noisy", "01-1.bmp"), ("noisy", "3-1.bmp"), ("noisy", "12.bmp"),
       ("ideal", "00.bmp"), ("ideal", "01.bmp"), ("ideal", "01-1.bmp")]
fig, axs = plt.subplots(3, len(SEL), figsize=(2.4 * len(SEL), 9))
for col, (tag, f) in enumerate(SEL):
    P, O, S, st = res[(tag, f)]
    good = (S > 0.02)
    ax = axs[0, col]
    im = ax.imshow(np.where(good, P, np.nan), cmap="turbo", vmin=10, vmax=120)
    ax.set_title(f"period px\n{tag}/{f}", fontsize=8)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[1, col]
    im = ax.imshow(np.where(good, O, np.nan), cmap="hsv", vmin=-180, vmax=180)
    ax.set_title("orientation deg", fontsize=8)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[2, col]
    im = ax.imshow(np.log10(S + 1e-6), cmap="inferno", vmin=-3, vmax=0.5)
    ax.set_title("log10 PNR", fontsize=8)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("windowed 128x128 spectral analysis: local fringe period / orientation / peak-to-noise ratio", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "local_maps.png"), dpi=100)
plt.close(fig)

# ---------- scanline profiles ----------
fig, axs = plt.subplots(3, 1, figsize=(14, 8), sharex=False)
for ax, (tag, f, y0) in zip(axs, [("noisy", "01.bmp", 600), ("ideal", "00.bmp", 600), ("ideal", "01.bmp", 600)]):
    a = load(os.path.join(IDEAL if tag == "ideal" else NOISY, f))
    h, w = a.shape
    seg = a[y0 - 2:y0 + 3, :].mean(axis=0)
    ax.plot(np.arange(300, 900), seg[300:900], lw=0.8, color="k")
    ax.set_title(f"{tag}/{f}: row {y0} profile (cols 300-900)", fontsize=9)
    ax.set_ylabel("intensity")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "scanlines.png"), dpi=110)
plt.close(fig)

# ---------- stricter pairing: envelope-free correlation ----------
from scipy.ndimage import gaussian_filter
def norm_img(a, factor=4, sigma=6):
    H, W = a.shape
    b = a[:H // factor * factor, :W // factor * factor]
    b = b.reshape(H // factor, factor, W // factor, factor).mean(axis=(1, 3))
    hp = b - gaussian_filter(b, sigma)
    return (hp - hp.mean()) / (hp.std() + 1e-12)

nf, idf = files(NOISY), files(IDEAL)
D = {(t, f): norm_img(res[(t, f)][3] and load(os.path.join(NOISY if t == "noisy" else IDEAL, f)))
     for t in ("noisy", "ideal") for f in (nf if t == "noisy" else idf)}
M = np.zeros((len(nf), len(idf)))
for i, fn in enumerate(nf):
    for j, fi in enumerate(idf):
        a, b = D[("noisy", fn)], D[("ideal", fi)]
        hh, ww = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        M[i, j] = float((a[:hh, :ww] * b[:hh, :ww]).mean())
fig, ax = plt.subplots(figsize=(9.5, 7.5))
im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=-0.1, vmax=0.3)
ax.set_xticks(range(len(idf))); ax.set_xticklabels(idf, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(nf))); ax.set_yticklabels(nf, fontsize=9)
for i in range(len(nf)):
    for j in range(len(idf)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="w" if M[i, j] < 0.12 else "k")
ax.set_title("high-pass (envelope-free) NCC  noisy (rows) x ideal (cols)")
fig.colorbar(im, ax=ax, label="NCC")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pairing_ncc_highpass.png"), dpi=110)
plt.close(fig)

print("\nhigh-pass pairing, top-2 per noisy image:")
for i, fn in enumerate(nf):
    o = np.argsort(M[i])[::-1]
    print(f"  {fn:9s} -> {idf[o[0]]:10s} {M[i, o[0]]:+.3f} | {idf[o[1]]:10s} {M[i, o[1]]:+.3f}")
print("\nmax overall high-pass NCC =", round(float(M.max()), 4))

np.save(os.path.join(OUT, "pairing_highpass.npy"), M)
with open(os.path.join(OUT, "local_stats.json"), "w", encoding="utf-8") as fh:
    json.dump({f"{t}/{f}": v[3] for (t, f), v in res.items()}, fh, ensure_ascii=False, indent=2)
