# -*- coding: utf-8 -*-
"""Step 12: adjudicate the disagreements with the Doubao pre-analysis.

Four questions:
  Q1  Are the BMPs palette-indexed (cv2.imread -> None)?
  Q2  Is the "ideal" folder really much cleaner than the noisy input?
      -> separate OUTER background (outside fringes) from INNER processed area.
  Q3  sigma_flat with Doubao's exact estimator (1.4826*MAD(I-median5) on low-gradient
      blocks) vs my plain std, and where does the region-selection bias come from?
  Q4  Zero-clipping fraction at 0 and at 255 separately.
"""
import os, struct, json
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def files(d):
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith(".bmp")]

# ---------------- Q1: BMP header ----------------
print("=" * 74)
print("Q1  BMP 头解析（是否调色板 / 位深）")
print("=" * 74)
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d)[:3]:
        p = os.path.join(d, f)
        with open(p, "rb") as fh:
            hdr = fh.read(54)
        sig = hdr[:2]
        off = struct.unpack_from("<I", hdr, 10)[0]
        bpp = struct.unpack_from("<H", hdr, 28)[0]
        comp = struct.unpack_from("<I", hdr, 30)[0]
        clrused = struct.unpack_from("<I", hdr, 46)[0]
        palette_bytes = off - 54
        n_pal = palette_bytes // 4 if palette_bytes > 0 else 0
        im = Image.open(p)
        print(f"  {tag}/{f:10s} sig={sig} bpp={bpp} compression={comp} "
              f"像素数据偏移={off} 调色板项数={n_pal} PIL.mode={im.mode}")

# ---------------- region masks ----------------
def regions(a):
    """Return (outer_bg_mask, inner_active_mask)."""
    big = gaussian_filter(a, 20)
    lo, hi = np.percentile(big, 1), np.percentile(big, 99)
    med = np.median(big)
    inner = np.abs(big - med) > 0.35 * (hi - lo)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    corner = (yy < 340) & (xx < 340)
    return corner, inner & ~corner

# ---------------- Q2 + Q3 ----------------
def robust_sigma(x):
    """1.4826 * MAD  (Gaussian consistency), x already residual."""
    m = np.median(x)
    return 1.4826 * np.median(np.abs(x - m))

def sigma_flat_doubao(a, block=24, grad_thr=6.0):
    """Doubao's estimator: 1.4826*MAD(I - median5(I)) over low-gradient blocks."""
    med5 = median_filter(a, size=5)
    r = a - med5
    gy, gx = np.gradient(gaussian_filter(a, 1.0))
    g = np.hypot(gy, gx)
    H, W = a.shape
    vals = []
    for y in range(0, H - block + 1, block):
        for x in range(0, W - block + 1, block):
            if g[y:y + block, x:x + block].mean() > grad_thr:
                continue
            vals.append(robust_sigma(r[y:y + block, x:x + block]))
    return float(np.median(vals)) if vals else float("nan")

print()
print("=" * 74)
print("Q2/Q3  参考图到底干净多少？外围背景 vs 条纹内区")
print("=" * 74)
hdr = f"{'img':10s}{'全局std':>9}{'外围std':>9}{'内区std':>9}{'Doubaoσ_flat':>13}{'外围内 σ_flat':>14}"
print(hdr)
print("-" * len(hdr))

rows = []
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        a = load(os.path.join(d, f))
        outer, inner = regions(a)
        sf = sigma_flat_doubao(a)
        # Doubao estimator restricted to the outer background only
        med5 = median_filter(a, size=5)
        r = a - med5
        gy, gx = np.gradient(gaussian_filter(a, 1.0))
        g = np.hypot(gy, gx)
        H, W = a.shape
        vals = []
        for y in range(0, H - 24 + 1, 24):
            for x in range(0, W - 24 + 1, 24):
                blk = np.s_[y:y + 24, x:x + 24]
                if g[blk].mean() > 6.0 or not outer[blk].mean() > 0.9:
                    continue
                vals.append(robust_sigma(r[blk]))
        sf_outer = float(np.median(vals)) if vals else float("nan")
        row = {
            "group": tag, "file": f,
            "std_all": round(float(a.std()), 2),
            "std_outer": round(float(a[outer].std()), 2) if outer.sum() > 1000 else float("nan"),
            "std_inner": round(float(a[inner].std()), 2) if inner.sum() > 1000 else float("nan"),
            "sigma_flat": round(sf, 2),
            "sigma_flat_outer": round(sf_outer, 2),
        }
        rows.append(row)
        print(f"{f:10s}{row['std_all']:9.1f}{row['std_outer']:9.1f}{row['std_inner']:9.1f}"
              f"{row['sigma_flat']:13.1f}{row['sigma_flat_outer']:14.1f}")

# ---------------- Q4: clipping ----------------
print()
print("=" * 74)
print("Q4  截断率（0 端 / 255 端分开统计）")
print("=" * 74)
clip = []
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        a = np.asarray(Image.open(os.path.join(d, f)).convert("L"))
        n0 = int((a == 0).sum()); n1 = int((a == a.max()).sum())
        tot = a.size
        clip.append({"group": tag, "file": f, "zero_pct": round(100 * n0 / tot, 2),
                     "top_pct": round(100 * n1 / tot, 2), "max": int(a.max())})
        print(f"  {tag:6s}{f:10s} at0={100*n0/tot:6.2f}%   at{int(a.max()):3d}={100*n1/tot:6.2f}%")

with open(os.path.join(OUT, "adjudication.json"), "w", encoding="utf-8") as fh:
    json.dump({"sigma": rows, "clipping": clip}, fh, ensure_ascii=False, indent=2)
print("\nsaved adjudication.json")
