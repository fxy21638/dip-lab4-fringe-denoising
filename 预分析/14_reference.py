# -*- coding: utf-8 -*-
"""Step 14: with 0k <-> 0k-1 confirmed as (raw, processed) pairs, characterise
the REFERENCE processor so we know what bar must be beaten.

For each pair:
  - noise / modulation / visibility before vs after
  - which simple operator best reproduces the reference output?
  - how much fringe structure did it destroy? (bandpass NCC in->out)
"""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def immerkaer(a):
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    c = (a[:-2, :-2] * M[0, 0] + a[:-2, 1:-1] * M[0, 1] + a[:-2, 2:] * M[0, 2]
         + a[1:-1, :-2] * M[1, 0] + a[1:-1, 1:-1] * M[1, 1] + a[1:-1, 2:] * M[1, 2]
         + a[2:, :-2] * M[2, 0] + a[2:, 1:-1] * M[2, 1] + a[2:, 2:] * M[2, 2])
    return float(np.sqrt(np.pi / 2) / 6 * np.mean(np.abs(c)))

def modulation(a, sigma=6):
    sm = gaussian_filter(a, sigma)
    med = np.median(sm)
    thr = 0.5 * (np.percentile(sm, 99) - np.percentile(sm, 1))
    act = np.abs(sm - med) > 0.25 * thr
    if act.sum() < 500:
        return float("nan"), float("nan")
    b = 0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5))
    return float(b), float(b / (med + 1e-9))

def bandpass(a, lo=0.008, hi=0.12):
    F = np.fft.fft2(a - a.mean())
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))

def ncc(x, y):
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    return float((x * y).mean())

PAIRS = [("ideal", "00"), ("ideal", "01"), ("ideal", "02"),
         ("ideal", "03"), ("ideal", "04"), ("ideal", "05"),
         ("noisy", "01"), ("noisy", "3")]

def path_of(group, name):
    return os.path.join(IDEAL if group == "ideal" else NOISY, name + ".bmp")

print("=" * 96)
print("A. 配对指标：输入(0k) vs 参考输出(0k-1)")
print("=" * 96)
hdr = f"{'pair':12s}{'σ白_入':>9}{'σ白_出':>9}{'b_入':>8}{'b_出':>8}{'V_入':>8}{'V_出':>8}{'条纹结构NCC':>13}"
print(hdr); print("-" * len(hdr))
rows = []
for g, n in PAIRS:
    a = load(path_of(g, n))
    b = load(path_of(g, n + "-1"))
    ia, ib = immerkaer(a), immerkaer(b)
    ba, va = modulation(a)
    bb, vb = modulation(b)
    struct = ncc(bandpass(a), bandpass(b))
    rows.append({"pair": f"{g}/{n}", "sigma_white_in": round(ia, 2), "sigma_white_out": round(ib, 2),
                 "b_in": round(ba, 2), "b_out": round(bb, 2),
                 "V_in": round(va, 4), "V_out": round(vb, 4),
                 "fringe_struct_ncc": round(struct, 4)})
    print(f"{g + '/' + n:12s}{ia:9.1f}{ib:9.1f}{ba:8.1f}{bb:8.1f}{va:8.3f}{vb:8.3f}{struct:13.3f}")

print()
print("=" * 96)
print("B. 反推参考输出的等效算子（512x512 中心裁剪，NCC 越高越像）")
print("=" * 96)
for g, n in [("ideal", "00"), ("ideal", "03")]:
    a = load(path_of(g, n))
    b = load(path_of(g, n + "-1"))
    h, w = a.shape
    cy, cx = h // 2, w // 2
    ca = a[cy - 256:cy + 256, cx - 256:cx + 256]
    cb = b[cy - 256:cy + 256, cx - 256:cx + 256]
    best = []
    for s in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40):
        best.append((ncc(gaussian_filter(ca, s), cb), f"gauss σ={s}"))
    for k in (3, 5, 7, 9, 11, 15, 21, 31, 41):
        best.append((ncc(median_filter(ca, size=k), cb), f"median {k}x{k}"))
    for k in (5, 9, 15, 21, 31):
        best.append((ncc(uniform_filter(ca, size=k), cb), f"mean {k}x{k}"))
    best.sort(reverse=True)
    print(f"\n  {g}/{n}: 最像的操作")
    for sc, nm in best[:6]:
        print(f"      {nm:16s} NCC={sc:.4f}")

print()
print("=" * 96)
print("C. 参考输出丢了多少条纹调制？(相对输入的可见度增益)")
print("=" * 96)
for r in rows:
    gain = r["V_out"] / r["V_in"] if r["V_in"] else float("nan")
    print(f"  {r['pair']:12s} V: {r['V_in']:.3f} -> {r['V_out']:.3f}  "
          f"增益={gain:.2f}x   白噪声: {r['sigma_white_in']:.1f} -> {r['sigma_white_out']:.1f}")

with open(os.path.join(OUT, "reference_characterisation.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=2)
print("\nsaved reference_characterisation.json")
