# -*- coding: utf-8 -*-
"""标定自适应阈值：thresh* 与 (σ_noise / b) 的关系。

扫描维度：
  噪声类型 × 噪声档 × 条纹幅度 × sigma_factor × power × thresh
判据：合成真值 PSNR（唯一可靠的口径）。
运行时可得的量：σ（谱底噪法）、b_meas（带内 RMS），噪声在带内的贡献可解析扣除
（环带 0.008–0.12 cyc/px 的面积占比 ≈ 0.045，故 b_true² ≈ b_meas² − 0.045σ²）。
"""
import os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.metrics import bandpass
from 传统方法.wff import gabor_responses, fuse_fringe_multi
from prefilter.adaptive_prefilter import impulse_guard, iso_lowpass

H = W = 320
PER = (12, 18, 26, 36, 50)
BAND_AREA = 0.045          # π(0.12²-0.008²)


def pattern(amp, H=H, W=W):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r = np.hypot(yy - H / 2, xx - W / 2)
    th = np.arctan2(yy - H / 2, xx - W / 2)
    phase = (2 * np.pi / 0.12) * np.log1p(0.018 * r) + th
    return 60 + amp * (0.5 + 0.5 * np.cos(phase))


def pink(rng, H=H, W=W, slope=1.0):
    F = np.fft.fft2(rng.normal(size=(H, W)))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    F *= f ** (-slope)
    F[0, 0] = 0.0
    return np.real(np.fft.ifft2(F))


def band_sigma(a, lo=0.15, hi=0.20):
    size = a.shape[0]
    p = a - a.mean()
    P = np.abs(np.fft.fft2(p)) ** 2 / (size * size)
    fy = np.fft.fftfreq(size)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    return float(np.sqrt(np.median(P[(R >= lo) & (R < hi)])))


def psnr(a, b):
    return float(10 * np.log10(255.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12)))


def run_case(clean, noisy, sf, cfgs):
    pre = iso_lowpass(impulse_guard(noisy, 3), 1.0)
    resps = list(gabor_responses(pre, PER, 8, sf))
    base = pre.mean()
    fused = fuse_fringe_multi(resps, cfgs)
    out = {}
    for cfg, fringe in fused.items():
        o = base + fringe
        b = bandpass(o, 0.008, 0.12)
        bc = bandpass(clean, 0.008, 0.12)
        ncc = float((b * bc).mean() / (b.std() * bc.std() + 1e-12))
        out[cfg] = (psnr(o, clean), ncc)
    return out


rng = np.random.default_rng(11)
CFGS = [(p, t) for p in (4.0, 8.0) for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)]
SFS = (3.0, 4.0, 6.0)

cases = []
for amp in (70.0, 110.0, 140.0):
    clean = pattern(amp)
    b_true = float(np.sqrt((bandpass(clean, 0.008, 0.12) ** 2).mean()))
    for sig in (45.0, 62.0, 80.0):
        n = rng.normal(0, sig, (H, W))
        noisy = np.clip(clean + n, 0, 255)
        cases.append(("white", sig, amp, b_true, clean, noisy))
    for sig in (45.0, 90.0, 110.0):
        n = pink(rng)
        n *= sig / band_sigma(n)
        noisy = np.clip(clean + n, 0, 255)
        cases.append(("colored", sig, amp, b_true, clean, noisy))

print(f"{'type':8s}{'σ':>6}{'amp':>6}{'σ/b':>7}{'最佳sf':>6}{'p':>4}{'th':>5}{'PSNR':>7}{'ncc':>6}  "
      f"{'现用(sf6/p8/th0)':>16}")
fits = {"white": [], "colored": []}
for typ, sig, amp, b_true, clean, noisy in cases:
    ratio = sig / b_true
    best = (-1e9, None)
    allcfg = {}
    for sf in SFS:
        r = run_case(clean, noisy, sf, CFGS)
        for (p, t), (ps, ncc) in r.items():
            allcfg[(sf, p, t)] = (ps, ncc)
            if ps > best[0]:
                best = (ps, (sf, p, t, ncc))
    prod = allcfg[(6.0, 8.0, 0.0)]
    sf, p, t, ncc = best[1]
    print(f"{typ:8s}{sig:6.0f}{amp:6.0f}{ratio:7.2f}{sf:6.0f}{p:4.0f}{t:5.1f}{best[0]:7.2f}{ncc:6.3f}  {prod[0]:16.2f}")
    fits[typ].append((ratio, t, best[0]))

for typ, pts in fits.items():
    x = np.asarray([p[0] for p in pts])
    y = np.asarray([p[1] for p in pts])
    if len(x) >= 2:
        a = np.polyfit(x, y, 1)
        pred = np.polyval(a, x)
        print(f"\n{typ}: τ* ≈ {a[0]:.3f}·(σ/b) + {a[1]:.3f}   "
              f"（实测 τ: {list(np.round(y,2))}，拟合: {list(np.round(pred,2))}）")
