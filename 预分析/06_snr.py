# -*- coding: utf-8 -*-
"""Step 6: quantify noise distribution and true fringe modulation / SNR.

Key question: is the additive noise uniform over the full 8-bit range?
If sigma ~ 255/sqrt(12) = 73.6 with kurtosis ~1.8, the noise is
uniform-full-scale -> SNR is essentially the worst case for single-frame
filtering.  Also estimates fringe modulation amplitude b by heavy blur,
and derives the effective radiometric SNR.
"""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter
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

# ---------- 1. histogram shape ----------
SEL = [("noisy", "01.bmp"), ("noisy", "5.bmp"), ("noisy", "8.bmp"),
       ("noisy", "9.bmp"), ("noisy", "01-1.bmp"), ("noisy", "3-1.bmp"),
       ("ideal", "00.bmp"), ("ideal", "01.bmp"), ("ideal", "01-1.bmp")]
fig, axs = plt.subplots(3, 3, figsize=(15, 11))
axs = axs.ravel()
hstats = []
for k, (tag, f) in enumerate(SEL):
    a = load(os.path.join(NOISY if tag == "noisy" else IDEAL, f))
    bg = a[20:340, 20:340]
    h, e = np.histogram(bg, bins=64, range=(0, 255), density=True)
    c = 0.5 * (e[:-1] + e[1:])
    axs[k].bar(c, h, width=4.0, alpha=0.75, label="background patch")
    axs[k].axhline(1 / 255.0, color="r", ls="--", lw=1.2, label="uniform over [0,255]")
    axs[k].axvline(bg.mean(), color="g", lw=1)
    z = (bg - bg.mean()) / bg.std()
    axs[k].set_title(f"{tag}/{f}\nmean={bg.mean():.1f} sd={bg.std():.1f} "
                     f"skew={np.mean(z**3):.2f} kurt={np.mean(z**4):.2f}", fontsize=9)
    axs[k].legend(fontsize=7)
    hstats.append({"img": f"{tag}/{f}", "bg_sd": round(float(bg.std()), 2),
                   "kurt": round(float(np.mean(z ** 4)), 3),
                   "skew": round(float(np.mean(z ** 3)), 3)})
fig.suptitle("background intensity histograms vs the uniform[0,255] reference", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hist_background.png"), dpi=105)
plt.close(fig)

# ---------- 2. modulation amplitude via heavy blur ----------
print(f"{'file':10}{'sd':>7}{'kurt':>7}{'blur6_sd':>9}{'mod_b':>7}{'SNR_dB':>8}{'roi%':>6}{'vis':>7}")
rows = []
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        a = load(os.path.join(d, f))
        bg = a[20:340, 20:340]
        z = (bg - bg.mean()) / bg.std()
        sm = gaussian_filter(a, 6)
        # residual noise sd after blur (analytic for white noise)
        sigma_n = bg.std() / (2 * np.sqrt(np.pi) * 6)
        # modulation: robust spread of the smoothed image inside the active area
        med = np.median(sm)
        act = np.abs(sm - med) > 4 * sigma_n
        roi = float(act.mean())
        if act.sum() > 500:
            # b = half of (p95 - p5) of smoothed intensity over the active area
            b = 0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5))
            vis = float(b / max(med, 1e-6))
            snr = 20 * np.log10(max(b, 1e-6) / bg.std())
        else:
            b = vis = snr = float("nan")
        rows.append({"group": tag, "file": f, "bg_sd": round(float(bg.std()), 2),
                     "kurt": round(float(np.mean(z ** 4)), 3),
                     "mod_b": round(float(b), 2), "snr_db": round(float(snr), 2),
                     "roi_frac": round(roi, 4), "visibility": round(float(vis), 4)})
        print(f"{f:10}{bg.std():7.1f}{np.mean(z**4):7.2f}{sm.std():9.2f}{b:7.1f}{snr:8.2f}{100*roi:6.1f}{vis:7.3f}")

with open(os.path.join(OUT, "snr_modulation.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=2)

# ---------- 3. how much averaging is needed ----------
print("\nnoise after averaging N independent pixels: sd = %.1f/sqrt(N)" % 74)
for N in (1, 4, 16, 64, 100, 256, 400, 900):
    print(f"  N={N:4d} -> sd={74/np.sqrt(N):6.2f}  (modulation 20 needs sd<7 -> N>={int(np.ceil((74/7)**2))})")

# ---------- 4. spectral noise floor vs fringe peak in a good window ----------
a = load(os.path.join(IDEAL, "01.bmp"))
print(f"\nreference: ideal/01.bmp  sd={a.std():.2f}  immerkaer-like white noise retained")
