# -*- coding: utf-8 -*-
"""Step 17: identify the reference processor in the BAND-PASS domain.

Plain NCC is dominated by the common low-frequency envelope, which inflates
the score (that was a mistake in v2).  Here every candidate is scored on the
fringe band only, which is what actually matters.
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
IDEAL = os.path.join(BASE, "理想去噪效果")

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def bp(a, lo=0.008, hi=0.12):
    F = np.fft.fft2(a - a.mean())
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))

def ncc(x, y):
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    return float((x * y).mean())

CAND = []
for k in range(3, 42, 2):
    CAND.append((f"median {k}x{k}", lambda a, k=k: median_filter(a, size=k)))
for s in range(1, 25, 1):
    CAND.append((f"gauss σ={s}", lambda a, s=s: gaussian_filter(a, s)))
for k in range(3, 32, 2):
    CAND.append((f"mean {k}x{k}", lambda a, k=k: uniform_filter(a, size=k)))
for k in (9, 15, 21, 31):
    for s in (2, 4, 6):
        CAND.append((f"median{k}+gauss{s}",
                     lambda a, k=k, s=s: gaussian_filter(median_filter(a, size=k), s)))
for k1 in (5, 9, 15):
    for k2 in (15, 21, 31):
        CAND.append((f"median{k1},median{k2}",
                     lambda a, k1=k1, k2=k2: median_filter(median_filter(a, size=k1), size=k2)))

for name in ("00", "03", "01"):
    raw = load(os.path.join(IDEAL, name + ".bmp"))
    out = load(os.path.join(IDEAL, name + "-1.bmp"))
    h, w = raw.shape
    cy, cx = h // 2, w // 2
    c = 300
    cr = raw[cy - c:cy + c, cx - c:cx + c]
    co = out[cy - c:cy + c, cx - c:cx + c]
    tgt_bp = bp(co)
    rows = []
    for label, fn in CAND:
        try:
            g = fn(cr)
        except Exception:
            continue
        rows.append((ncc(bp(g), tgt_bp), ncc(g, co), label))
    rows.sort(reverse=True)
    print("=" * 70)
    print(f"ideal/{name}  ->  ideal/{name}-1   带通域识别（排名前 8）")
    print("=" * 70)
    print(f"{'rank':5s}{'带通NCC':>10}{'普通NCC':>10}  {'算子':20s}")
    for i, (b, p, lab) in enumerate(rows[:8], 1):
        print(f"{i:<5d}{b:10.4f}{p:10.4f}  {lab:20s}")
    print(f"  (共评估 {len(rows)} 个算子；带通 NCC 最高 = {rows[0][0]:.4f}，算子 = {rows[0][2]})")
    print()

print("=" * 70)
print("说明：带通 NCC 才是判断“条纹结构一致度”的正确口径。")
print("      普通 NCC 会被两图共有的低频包络抬高，不能用来识别算子。")
