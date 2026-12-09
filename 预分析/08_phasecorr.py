# -*- coding: utf-8 -*-
"""Step 8: shift-invariant (phase correlation) test on band-passed fringes.

Settles whether 待处理 与 理想去噪 存在同一场景（哪怕平移/缩放），
i.e. whether pixel-wise PSNR/SSIM against the reference folder is legitimate.
"""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def files(d):
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith(".bmp")]

def bandpass(a, lo=0.008, hi=0.12):
    """Keep only the fringe band (removes DC envelope and pixel noise)."""
    F = np.fft.fft2(a - a.mean())
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    m = (r >= lo) & (r <= hi)
    out = np.real(np.fft.ifft2(F * m))
    return out

def phase_corr(a, b):
    A = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    A /= np.abs(A) + 1e-12
    c = np.real(np.fft.ifft2(A))
    k = int(np.argmax(c))
    iy, ix = np.unravel_index(k, c.shape)
    sy = iy if iy < c.shape[0] // 2 else iy - c.shape[0]
    sx = ix if ix < c.shape[1] // 2 else ix - c.shape[1]
    peak = float(c[iy, ix])
    floor = float(np.median(np.abs(c)))
    return sy, sx, peak, peak / (floor + 1e-12)

nf, idf = files(NOISY), files(IDEAL)
print("phase correlation on fringe-band-passed images")
print(f"{'noisy':10}{'ideal':10}{'shift(y,x)':>14}{'peak':>9}{'peak/med':>10}")
best = []
for fn in nf:
    a = load(os.path.join(NOISY, fn))
    for fi in idf:
        b = load(os.path.join(IDEAL, fi))
        h = min(a.shape[0], b.shape[0]); w = min(a.shape[1], b.shape[1])
        sy, sx, pk, ratio = phase_corr(bandpass(a[:h, :w]), bandpass(b[:h, :w]))
        best.append((ratio, fn, fi, sy, sx, pk))

best.sort(reverse=True)
for r in best[:15]:
    ratio, fn, fi, sy, sx, pk = r
    print(f"{fn:10}{fi:10}{f'({sy},{sx})':>14}{pk:9.4f}{ratio:10.2f}")

print("\nnoisy <-> noisy (same-scene control, should be high):")
for fn, fi in (("01.bmp", "01-1.bmp"), ("3.bmp", "3-1.bmp"), ("01.bmp", "6.bmp")):
    a = load(os.path.join(NOISY, fn)); b = load(os.path.join(NOISY, fi))
    h = min(a.shape[0], b.shape[0]); w = min(a.shape[1], b.shape[1])
    sy, sx, pk, ratio = phase_corr(bandpass(a[:h, :w]), bandpass(b[:h, :w]))
    print(f"  {fn:9s} vs {fi:9s} shift=({sy},{sx}) peak={pk:.4f} peak/med={ratio:.2f}")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "phasecorr.json"), "w", encoding="utf-8") as fh:
    json.dump([{"ratio": float(r[0]), "noisy": r[1], "ideal": r[2],
                "shift": [int(r[3]), int(r[4])], "peak": float(r[5])} for r in best],
              fh, ensure_ascii=False, indent=2)
