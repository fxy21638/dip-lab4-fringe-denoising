# -*- coding: utf-8 -*-
"""联合扫描：预滤波 × WFF 参数（sigma_factor / power / thresh），在有真值的合成数据上。

合成数据按实测噪声画像生成：
  Type-I  白噪声 σ=62
  Type-II 有色噪声 谱 ∝ f^-1，标定到 0.15–0.20 cyc/px 处 σ=90
条纹周期从核区 12 px 单调长到外圈 ~50 px（和真实图一致），并做 0 端截断。
评价：PSNR（vs 真值）、带内 NCC、带内幅度比。
"""
import os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.metrics import bandpass, bandpass_ncc
from 传统方法.wff import gabor_responses, fuse_fringe_multi, wff_denoise
from prefilter.adaptive_prefilter import impulse_guard, iso_lowpass, tangent_smooth

H = W = 384
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
cy, cx = H / 2, W / 2
r = np.hypot(yy - cy, xx - cx)
th = np.arctan2(yy - cy, xx - cx)
phase = (2 * np.pi / 0.15) * np.log1p(0.015 * r) + th          # 周期 12 → ~50 px 的螺旋
clean = 55 + 110 * (0.5 + 0.5 * np.cos(phase))


def pink(rng, slope=1.0):
    F = np.fft.fft2(rng.normal(size=(H, W)))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    F *= f ** (-slope)
    F[0, 0] = 0.0
    n = np.real(np.fft.ifft2(F))
    return n


def band_sigma(a, lo=0.15, hi=0.20):
    size = 384
    p = a - a.mean()
    P = np.abs(np.fft.fft2(p)) ** 2 / (size * size)
    fy = np.fft.fftfreq(size)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    return float(np.sqrt(np.median(P[(R >= lo) & (R < hi)])))


rng = np.random.default_rng(2024)
n_w = rng.normal(0, 62.0, (H, W))
n_p = pink(rng)
n_p *= 90.0 / band_sigma(n_p)              # 标定到实测的低频噪声水平
cases = {
    "I-白噪声": np.clip(clean + n_w, 0, 255),
    "II-有色f⁻¹": np.clip(clean + n_p, 0, 255),
}

PRE = {
    "无": lambda a: a,
    "高斯1.0": lambda a: iso_lowpass(a, 1.0),
    "中值3+高斯1.0": lambda a: iso_lowpass(impulse_guard(a, 3), 1.0),
    "切向15": lambda a: tangent_smooth(a, 15),
}
SF = (3.0, 4.0, 6.0)
CFG = [(p, t) for p in (2.0, 4.0, 8.0) for t in (0.0, 1.5)]


def psnr(a, b):
    return float(10 * np.log10(255.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12)))


band_clean = bandpass(clean, 0.008, 0.12)
amp_clean = float(np.sqrt((band_clean ** 2).mean()))

for cname, noisy in cases.items():
    print(f"\n===== {cname} =====  输入 PSNR={psnr(noisy, clean):.2f} dB")
    rows = []
    for pname, pf in PRE.items():
        pre = pf(noisy)
        for sf in SF:
            resps = gabor_responses(pre, (12, 18, 26, 36, 50, 70), 8, sf)
            fused = fuse_fringe_multi(resps, CFG)
            for (p, t), fringe in fused.items():
                out = pre.mean() + fringe        # 与 wff_denoise 同构（合成图背景近似为常数）
                b = bandpass(out, 0.008, 0.12)
                ncc = float((b * band_clean).mean() / (b.std() * band_clean.std() + 1e-12))
                ar = float(b.std() / amp_clean)
                rows.append((psnr(out, clean), ncc, ar, pname, sf, p, t))
        print(f"  [{pname}] 完成")
    rows.sort(key=lambda r: -r[0])
    print(f"{'PSNR':>7}{'ncc':>7}{'幅比':>7}  预滤波 / sf / power / thresh")
    for r in rows[:10]:
        print(f"{r[0]:7.2f}{r[1]:7.3f}{r[2]:7.2f}  {r[3]} / sf={r[4]:.0f} / p={r[5]:.0f} / th={r[6]:.1f}")
    print("  ... 末位 4 个：")
    for r in rows[-4:]:
        print(f"{r[0]:7.2f}{r[1]:7.3f}{r[2]:7.2f}  {r[3]} / sf={r[4]:.0f} / p={r[5]:.0f} / th={r[6]:.1f}")
