# -*- coding: utf-8 -*-
"""Step 16: is the low band-pass NCC an SNR ceiling rather than structure loss?

Compare NCC(raw,teacher_out) vs NCC(raw,median11(raw)). If they are similar,
the low value is set by the input SNR, NOT by the teacher destroying structure.
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
NOISY = os.path.join(BASE, "待处理图像")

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

hdr = f"{'pair':8s}{'NCC(输入,老师)':>16}{'NCC(输入,med11)':>18}{'NCC(老师,med11)':>18}"
print(hdr)
print("-" * len(hdr))
for d, n, tag in [(IDEAL, "00", "ideal"), (IDEAL, "01", "ideal"), (IDEAL, "02", "ideal"),
                  (IDEAL, "03", "ideal"), (IDEAL, "04", "ideal"), (IDEAL, "05", "ideal"),
                  (NOISY, "01", "noisy"), (NOISY, "3", "noisy")]:
    raw = load(os.path.join(d, n + ".bmp"))
    out = load(os.path.join(d, n + "-1.bmp"))
    med = median_filter(raw, size=11)
    a1 = ncc(bp(raw), bp(out))
    a2 = ncc(bp(raw), bp(med))
    a3 = ncc(bp(out), bp(med))
    print(f"{tag + '/' + n:8s}{a1:16.4f}{a2:18.4f}{a3:18.4f}")

print()
print("解读：")
print("  NCC(输入,老师) 与 NCC(输入,med11) 若接近 → 低值是输入 SNR 上限，不是结构破坏。")
print("  NCC(老师,med11) 高 → 反推 median11 成立。")
