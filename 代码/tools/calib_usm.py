# -*- coding: utf-8 -*-
"""边缘增强（USM）在合成数据上定强度：k 与半径 r 的扫描。

边缘增强必然抬高高频能量，所以 σ白/art 这两个高频指标本来就会变差；
真正的判据只有两个：合成真值 PSNR（不许变差太多）+ 边缘锐度是否回到真值水平。
"""
import os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.metrics import bandpass
from 传统方法.wff import wff_filter, wff_denoise
from prefilter.auto_params import estimate_params, prefilter_for

H = W = 320
PER = (12, 18, 26, 36, 50)


def pattern(amp):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r = np.hypot(yy - H / 2, xx - W / 2)
    th = np.arctan2(yy - H / 2, xx - W / 2)
    phase = (2 * np.pi / 0.12) * np.log1p(0.018 * r) + th
    return 60 + amp * (0.5 + 0.5 * np.cos(phase))


def pink(rng):
    F = np.fft.fft2(rng.normal(size=(H, W)))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    F *= f ** (-1.0)
    F[0, 0] = 0.0
    return np.real(np.fft.ifft2(F))


def band_sigma(a, lo=0.15, hi=0.20):
    p = a - a.mean()
    P = np.abs(np.fft.fft2(p)) ** 2 / (H * W)
    fy = np.fft.fftfreq(H)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    return float(np.sqrt(np.median(P[(R >= lo) & (R < hi)])))


def psnr(a, b):
    return float(10 * np.log10(255.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12)))


def usm(img, k, r):
    return img + k * (img - gaussian_filter(img, r))


def edge_ratio(out, clean):
    g_o = np.hypot(sobel(out, 0), sobel(out, 1))
    g_c = np.hypot(sobel(clean, 0), sobel(clean, 1))
    sel = g_c > np.percentile(g_c, 95)
    return float(g_o[sel].mean() / max(g_c[sel].mean(), 1e-9))


rng = np.random.default_rng(11)
KS = (0.0, 0.3, 0.5, 0.8, 1.2)
RS = (1.0, 1.5, 2.0)

cases = []
for tag, amp, sig, kind in (("white σ62", 110.0, 62.0, "white"),
                            ("white σ45", 70.0, 45.0, "white"),
                            ("colored σ90", 110.0, 90.0, "colored")):
    clean = pattern(amp)
    if kind == "white":
        noise = rng.normal(0, sig, (H, W))
    else:
        noise = pink(rng)
        noise *= sig / band_sigma(noise)
    cases.append((tag, clean, np.clip(clean + noise, 0, 255)))

for tag, clean, noisy in cases:
    pr = estimate_params(noisy, wff_filter, PER)
    pre = prefilter_for(pr["type"], noisy)
    base = wff_denoise(pre, bg_radius=61, periods=PER, n_orient=8,
                       sigma_factor=pr["sigma_factor"], power=pr["power"], thresh=pr["thresh"])
    print(f"\n=== {tag} ===  base PSNR={psnr(base, clean):.2f}  边缘比={edge_ratio(base, clean):.2f}"
          f"  (sf={pr['sigma_factor']:.0f},p={pr['power']:.0f},τ={pr['thresh']:.1f})")
    print(f"{'k':>5}{'r':>5}{'PSNR':>8}{'ΔPSNR':>7}{'边缘比':>7}{'ncc':>7}")
    bc = bandpass(clean, 0.008, 0.12)
    for r_ in RS:
        for k in KS:
            o = usm(base, k, r_)
            b = bandpass(o, 0.008, 0.12)
            ncc = float((b * bc).mean() / (b.std() * bc.std() + 1e-12))
            print(f"{k:5.1f}{r_:5.1f}{psnr(o, clean):8.2f}{psnr(o, clean)-psnr(base, clean):7.2f}"
                  f"{edge_ratio(o, clean):7.2f}{ncc:7.3f}")
