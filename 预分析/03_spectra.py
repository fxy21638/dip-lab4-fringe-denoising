# -*- coding: utf-8 -*-
"""Step 3: spectral + auto-correlation analysis.

Determines: noise type (white vs correlated/low-frequency), fringe carrier
frequency & orientation, and whether noisy<->ideal images are the same scenes.
"""
import os, json
import numpy as np
from PIL import Image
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

def block_mean(a, fy, fx):
    H, W = a.shape
    H2, W2 = H // fy * fy, W // fx * fx
    return a[:H2, :W2].reshape(H2 // fy, fy, W2 // fx, fx).mean(axis=(1, 3))

def radial_psd(a, nbins=160):
    a = a - a.mean()
    H, W = a.shape
    # window to limit edge leakage
    wy = np.hanning(H)[:, None]
    wx = np.hanning(W)[None, :]
    F = np.fft.fftshift(np.fft.fft2(a * wy * wx))
    P = (F.real ** 2 + F.imag ** 2)
    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    bins = np.linspace(0, 0.5 * np.sqrt(2), nbins + 1)
    idx = np.digitize(r.ravel(), bins) - 1
    Pb = np.bincount(idx, weights=P.ravel(), minlength=nbins + 1)
    cnt = np.bincount(idx, minlength=nbins + 1)
    prof = np.where(cnt > 0, Pb / np.maximum(cnt, 1), np.nan)[:nbins]
    centres = 0.5 * (bins[:-1] + bins[1:])
    return centres, prof

def acf(a, maxlag=40):
    a = a - a.mean()
    var = a.var()
    out = []
    for dy, dx in [(0, 1), (1, 0)]:
        vals = []
        for L in range(1, maxlag + 1):
            if dy:
                x, y = a[:-L, :], a[L:, :]
            else:
                x, y = a[:, :-L], a[:, L:]
            vals.append((x * y).mean() / var)
        out.append(np.array(vals))
    return out  # [acf_x, acf_y]

def immerkaer(a):
    """Fast additive white-noise sigma estimate (Immerkaer 1996)."""
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    c = a[1:-1, 1:-1] * M[1, 1] + a[:-2, 1:-1] * M[0, 1] + a[2:, 1:-1] * M[2, 1] \
        + a[1:-1, :-2] * M[1, 0] + a[1:-1, 2:] * M[1, 2] \
        + a[:-2, :-2] * M[0, 0] + a[:-2, 2:] * M[0, 2] \
        + a[2:, :-2] * M[2, 0] + a[2:, 2:] * M[2, 2]
    return float(np.sqrt(np.pi / 2) / 6 * np.mean(np.abs(c)))

def carrier_peak(a):
    """Dominant non-DC spectral peak -> fringe frequency vector and period."""
    a = a - a.mean()
    wy = np.hanning(a.shape[0])[:, None]
    wx = np.hanning(a.shape[1])[None, :]
    F = np.fft.fft2(a * wy * wx)
    A = np.abs(np.fft.fftshift(F))
    H, W = a.shape
    fy = np.fft.fftshift(np.fft.fftfreq(H))
    fx = np.fft.fftshift(np.fft.fftfreq(W))
    # mask out very low frequencies (envelope / illumination)
    Y, X = np.meshgrid(fy, fx, indexing="ij")
    r = np.sqrt(Y ** 2 + X ** 2)
    A = A * (r > 0.01)
    k = int(np.argmax(A))
    iy, ix = np.unravel_index(k, A.shape)
    pfy, pfx = float(fy[iy]), float(fx[ix])
    period = float(1.0 / np.hypot(pfx, pfy)) if (pfx or pfy) else np.inf
    ang = float(np.degrees(np.arctan2(pfy, pfx)))
    tot = A.sum()
    return {"fx": round(pfx, 5), "fy": round(pfy, 5),
            "period_px": round(period, 2), "angle_deg": round(ang, 2),
            "peak_frac": round(float(A[iy, ix] / tot), 5)}

def hf_energy_ratio(a, cutoff=0.15):
    a = a - a.mean()
    wy = np.hanning(a.shape[0])[:, None]
    wx = np.hanning(a.shape[1])[None, :]
    F = np.abs(np.fft.fft2(a * wy * wx)) ** 2
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    return float(F[r > cutoff].sum() / F.sum())

rows = []
store = {}
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        a = load(os.path.join(d, f))
        store[(tag, f)] = a
        cx, cy = acf(a, 30)
        sig = immerkaer(a)
        r = {"group": tag, "file": f, "std": round(float(a.std()), 2),
             "immerkaer_sigma": round(sig, 2),
             "snr_db_immerkaer": round(20 * np.log10(a.std() / sig), 2) if sig > 0 else None,
             "acf_x_zero_lag": int(np.argmax(cx < 0)) if np.any(cx < 0) else -1,
             "acf_x_lag8": round(float(cx[7]), 3),
             "acf_y_lag8": round(float(cy[7]), 3),
             "hf_ratio_gt015": round(hf_energy_ratio(a), 3),
             "carrier": carrier_peak(a)}
        rows.append(r)

with open(os.path.join(OUT, "spectral_metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=2)

print(f"{'grp':6}{'file':10}{'std':>7}{'immσ':>7}{'acf0':>6}{'acf@8':>7}{'hf>':>7}"
      f"{'fs_px':>7}{'ang':>8}{'peak%':>7}")
for r in rows:
    print(f"{r['group']:6}{r['file']:10}{r['std']:7.1f}{r['immerkaer_sigma']:7.1f}"
          f"{r['acf_x_zero_lag']:6d}{r['acf_x_lag8']:7.2f}{r['hf_ratio_gt015']:7.2f}"
          f"{r['carrier']['period_px']:7.1f}{r['carrier']['angle_deg']:8.1f}"
          f"{100 * r['carrier']['peak_frac']:7.2f}")

# ---------- PSD radial profiles ----------
fig, axs = plt.subplots(1, 2, figsize=(15, 5.2))
for tag, ax, cmap in (("noisy", axs[0], "tab:red"), ("ideal", axs[1], "tab:blue")):
    for f in files(NOISY if tag == "noisy" else IDEAL):
        fr, prof = radial_psd(store[(tag, f)])
        ax.loglog(fr[1:], prof[1:], lw=1.0, alpha=0.8, label=f)
    ax.set_title(f"{tag}: radial power spectral density")
    ax.set_xlabel("spatial frequency (cycles/pixel)")
    ax.set_ylabel("PSD (a.u.)")
    ax.axvline(0.5, color="k", ls=":", lw=1)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "psd_radial.png"), dpi=110)
plt.close(fig)

# ---------- 2D log spectra montage ----------
def spec_img(a, out_w=384):
    a = a - a.mean()
    wy = np.hanning(a.shape[0])[:, None]
    wx = np.hanning(a.shape[1])[None, :]
    S = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a * wy * wx))))
    H, W = S.shape
    fy = max(1, H // (out_w * H // W))
    fx = max(1, W // out_w)
    return block_mean(S, fy, fx)

for tag, d, fname in (("noisy", NOISY, "fft_noisy.png"), ("ideal", IDEAL, "fft_ideal.png")):
    fs = files(d)
    n = len(fs)
    cols = 4
    rn = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rn, cols, figsize=(cols * 4.2, rn * 2.9))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for i, f in enumerate(fs):
        axs[i].imshow(spec_img(store[(tag, f)]), cmap="magma")
        axs[i].set_title(f, fontsize=9)
        axs[i].axis("off")
    fig.suptitle(f"{tag}: log |FFT| (DC centred)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=105)
    plt.close(fig)

# ---------- pairing test ----------
def down_blur(a, factor=4, sigma=3):
    from scipy.ndimage import gaussian_filter
    b = block_mean(a, factor, factor)
    b = gaussian_filter(b, sigma)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return b

nf, idf = files(NOISY), files(IDEAL)
D = {(t, f): down_blur(store[(t, f)]) for t in ("noisy", "ideal") for f in (nf if t == "noisy" else idf)}
M = np.zeros((len(nf), len(idf)))
for i, fn in enumerate(nf):
    for j, fi in enumerate(idf):
        a, b = D[("noisy", fn)], D[("ideal", fi)]
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        M[i, j] = float((a[:h, :w] * b[:h, :w]).mean())

fig, ax = plt.subplots(figsize=(9.5, 7.5))
im = ax.imshow(M, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(idf)))
ax.set_xticklabels(idf, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(nf)))
ax.set_yticklabels(nf, fontsize=9)
for i in range(len(nf)):
    for j in range(len(idf)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                fontsize=7, color="w" if M[i, j] < M.max() * 0.75 else "k")
ax.set_title("normalised cross-correlation of blurred (envelope) images\nnoisy (rows) x ideal (cols)")
fig.colorbar(im, ax=ax, label="NCC")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pairing_ncc.png"), dpi=110)
plt.close(fig)

print("\nbest ideal match per noisy image:")
for i, fn in enumerate(nf):
    j = int(np.argmax(M[i]))
    print(f"  {fn:9s} -> {idf[j]:10s}  NCC={M[i, j]:.3f}   (2nd: {idf[np.argsort(M[i])[-2]]}, {np.sort(M[i])[-2]:.3f})")
