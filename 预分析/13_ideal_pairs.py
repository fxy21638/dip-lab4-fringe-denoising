# -*- coding: utf-8 -*-
"""Step 13: DECISIVE test -- are ideal/0k and ideal/0k-1 the SAME scene
(i.e. a noisy input and its denoised reference)?

If yes, we do have paired reference data and PSNR/SSIM becomes legitimate.
Also tests whether 01-1 is literally a low-pass of 01.
"""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def files(d):
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith(".bmp")]

def bandpass(a, lo=0.008, hi=0.12):
    F = np.fft.fft2(a - a.mean())
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))

def phase_corr(a, b):
    A = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    A /= np.abs(A) + 1e-12
    c = np.real(np.fft.ifft2(A))
    k = int(np.argmax(c)); iy, ix = np.unravel_index(k, c.shape)
    sy = iy if iy < c.shape[0] // 2 else iy - c.shape[0]
    sx = ix if ix < c.shape[1] // 2 else ix - c.shape[1]
    return sy, sx, float(c[iy, ix]), float(c[iy, ix] / (np.median(np.abs(c)) + 1e-12))

print("=" * 78)
print("A. 参考文件夹内部配对：ideal/0k  vs  ideal/0k-1")
print("=" * 78)
print(f"{'pair':22s}{'shift':>14}{'peak/med':>12}{'判定':>10}")
res = []
for k in ["00", "01", "02", "03", "04", "05"]:
    a = load(os.path.join(IDEAL, k + ".bmp"))
    b = load(os.path.join(IDEAL, k + "-1.bmp"))
    h = min(a.shape[0], b.shape[0]); w = min(a.shape[1], b.shape[1])
    sy, sx, pk, ratio = phase_corr(bandpass(a[:h, :w]), bandpass(b[:h, :w]))
    verdict = "同场景!" if ratio > 30 else ("可疑" if ratio > 15 else "不同")
    res.append({"pair": f"{k} vs {k}-1", "shift": [sy, sx], "ratio": round(ratio, 2)})
    print(f"{k + ' vs ' + k + '-1':22s}{f'({sy},{sx})':>14}{ratio:12.1f}{verdict:>10}")

print()
print("=" * 78)
print("B. 参考文件夹全交叉（含所有 00..05 与 00-1..05-1）")
print("=" * 78)
idf = files(IDEAL)
I = {f: bandpass(load(os.path.join(IDEAL, f))) for f in idf}
M = np.zeros((len(idf), len(idf)))
for i, fa in enumerate(idf):
    for j, fb in enumerate(idf):
        if i == j:
            continue
        h = min(I[fa].shape[0], I[fb].shape[0]); w = min(I[fa].shape[1], I[fb].shape[1])
        M[i, j] = phase_corr(I[fa][:h, :w], I[fb][:h, :w])[3]
print("每行最高匹配：")
for i, f in enumerate(idf):
    o = int(np.argmax(M[i]))
    print(f"  {f:10s} -> {idf[o]:10s}  peak/med={M[i, o]:8.1f}")

print()
print("=" * 78)
print("C. 待处理的 01-1 是不是 01 的低通版本？（扫不同滤波半径）")
print("=" * 78)
a = load(os.path.join(NOISY, "01.bmp"))
b = load(os.path.join(NOISY, "01-1.bmp"))
print(f"{'算子':18s}{'NCC(归一化互相关)':>20}")
for s in (2, 4, 6, 8, 12, 16, 20, 30):
    g = gaussian_filter(a, s)
    x = (g - g.mean()) / g.std(); y = (b - b.mean()) / b.std()
    print(f"{'gauss σ=' + str(s):18s}{(x * y).mean():20.3f}")
for k in (5, 9, 15, 25, 35):
    m = median_filter(a, size=k)
    x = (m - m.mean()) / m.std(); y = (b - b.mean()) / b.std()
    print(f"{'median ' + str(k) + 'x' + str(k):18s}{(x * y).mean():20.3f}")

print()
print("=" * 78)
print("D. 白噪声分量（Immerkær）总表：区分 '原始' 与 '已去噪'")
print("=" * 78)
def immerkaer(a):
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    c = (a[:-2, :-2] * M[0, 0] + a[:-2, 1:-1] * M[0, 1] + a[:-2, 2:] * M[0, 2]
         + a[1:-1, :-2] * M[1, 0] + a[1:-1, 1:-1] * M[1, 1] + a[1:-1, 2:] * M[1, 2]
         + a[2:, :-2] * M[2, 0] + a[2:, 1:-1] * M[2, 1] + a[2:, 2:] * M[2, 2])
    return float(np.sqrt(np.pi / 2) / 6 * np.mean(np.abs(c)))

print(f"{'group':7s}{'file':10s}{'Immerkær σ':>12}")
for d, tag in ((NOISY, "noisy"), (IDEAL, "ideal")):
    for f in files(d):
        print(f"{tag:7s}{f:10s}{immerkaer(load(os.path.join(d, f))):12.2f}")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ideal_pairs.json"), "w", encoding="utf-8") as fh:
    json.dump({"pairs": res}, fh, ensure_ascii=False, indent=2)
