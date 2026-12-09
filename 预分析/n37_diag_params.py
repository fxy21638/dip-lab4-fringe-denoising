# -*- coding: utf-8 -*-
"""诊断：同一套参数为什么在不同图上崩。统计各图的 b / C / amp_bp / gate 覆盖。"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def bandpass(a, lo=0.008, hi=0.12):
    F = np.fft.fft2(a)
    fy = np.fft.fftfreq(a.shape[0])[:, None]; fx = np.fft.fftfreq(a.shape[1])[None, :]
    r = np.hypot(fy, fx)
    return np.real(np.fft.ifft2(F * ((r >= lo) & (r <= hi))))


hdr = f"{'img':6s}{'条纹调制b':>10}{'噪声sd':>9}{'MNR dB':>8}{'C=p99.5|m|':>12}{'b/C':>7}{'ampbp50':>10}{'ampbp80':>10}{'gate%':>8}"
print(hdr)
print("-" * len(hdr))
rows = []
for n in ["01", "5", "9", "10", "11", "12"]:
    raw = load(os.path.join(TASK, n + ".bmp"))
    med = median_filter(raw, size=3)
    bg = gaussian_filter(med, 30.0)
    m = med - bg
    sm = gaussian_filter(med, 6)
    thr = 0.5 * (np.percentile(sm, 99) - np.percentile(sm, 1))
    act = np.abs(sm - np.median(sm)) > 0.25 * thr
    b = 0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5)) if act.sum() > 500 else float("nan")
    sig = float(raw.std())
    C = float(np.percentile(np.abs(m), 99.5))
    amp_bp = np.sqrt(np.maximum(2 * gaussian_filter(bandpass(m) ** 2, 10.0), 1e-6))
    lo, hi = np.percentile(amp_bp, 50), np.percentile(amp_bp, 80)
    g = np.clip((amp_bp - lo) / max(hi - lo, 1e-6), 0, 1)
    cov = 100 * (g > 0.5).mean()
    rows.append((b, C, cov))
    print(f"{n:6s}{b:10.1f}{sig:9.1f}{20*np.log10(max(b,1e-6)/sig):8.2f}"
          f"{C:12.1f}{b/C:7.3f}{lo:10.1f}{hi:10.1f}{cov:7.1f}%")

print()
bs = np.array([r[0] for r in rows]); Cs = np.array([r[1] for r in rows])
print(f"条纹调制 b   范围 {bs.min():.1f} – {bs.max():.1f}   (差 {bs.max()/bs.min():.1f} 倍)")
print(f"C = |m|p99.5 范围 {Cs.min():.1f} – {Cs.max():.1f}   (差 {Cs.max()/Cs.min():.1f} 倍)")
