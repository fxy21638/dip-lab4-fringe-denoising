# -*- coding: utf-8 -*-
"""谱白化 + 带通滤波 + 再着色：针对 f^-1 有色噪声的行业做法（对比空域预滤波）。

思路（arXiv:1810.11778 的 pre-whitening）：先估计噪声的径向幅度谱 σ(f)，把图像谱按
1/σ(f) 白化，使噪声在频域变平，滤完再按 σ(f) 还原（re-color）。这样阈值不再被低频
噪声主导，也不像空域低通那样把条纹一起磨平。
"""
import os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from prefilter.adaptive_prefilter import spectral_sigma
from 传统方法.wff import wff_denoise

WFF_KW = dict(periods=(12, 18, 26, 36, 50, 70), n_orient=8, sigma_factor=6.0, power=8.0, thresh=0.0)
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUT = os.path.join(ROOT, "结果", "对比图")


def fit_noise(freqs, sigs):
    """σ(f) = a f^-b 的最小二乘拟合（双对数）。"""
    lf, ls = np.log(freqs), np.log(np.maximum(sigs, 1e-6))
    b, la = np.polyfit(lf, ls, 1)
    return float(np.exp(la)), float(-b)      # a, b


def make_tf(shape, a, b, f_floor=0.004):
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    f = np.hypot(fy, fx)
    f[f == 0] = f_floor
    return f, a * f ** (-b)                  # 噪声幅度谱


def whiten_filter_recolor(img, bands=((0.15, 0.20), (0.20, 0.25), (0.25, 0.30),
                                      (0.30, 0.35), (0.35, 0.40), (0.40, 0.50))):
    size = min(768, img.shape[0], img.shape[1])
    y0, x0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2
    p = img[y0:y0 + size, x0:x0 + size]
    p = p - p.mean()
    P = np.abs(np.fft.fft2(p)) ** 2 / (size * size)
    fy = np.fft.fftfreq(size)
    FX, FY = np.meshgrid(fy, fy)
    R = np.hypot(FX, FY)
    sig, cen = [], []
    for lo, hi in bands:
        sel = (R >= lo) & (R < hi)
        sig.append(float(np.sqrt(np.median(P[sel]))))
        cen.append(0.5 * (lo + hi))
    a, b = fit_noise(np.asarray(cen), np.asarray(sig))
    return a, b


def whiten_denoise(img, a, b):
    f, nspec = make_tf(img.shape, a, b)
    bg = img.mean()
    X = np.fft.fft2(img - bg)
    Xw = X / nspec                          # 白化
    iw = np.real(np.fft.ifft2(Xw)) + bg
    out_w = wff_denoise(iw, bg_radius=61, **WFF_KW)
    X2 = np.fft.fft2(out_w - out_w.mean())
    out = np.real(np.fft.ifft2(X2 * nspec)) + out_w.mean()   # 再着色
    sup = np.real(np.fft.ifft2(Xw * nspec)) + bg             # 白化-还原的一致性检查
    return out, sup, iw


def load(n):
    return np.asarray(Image.open(os.path.join(BASE, "待处理图像", n + ".bmp")).convert("L"), np.float64)


for name, y0, x0, hw in (("9", 300, 700, 320), ("12", 300, 700, 320)):
    a_img = load(name)
    ab = whiten_denoise_a = None
    a_coef, b_coef = whiten_filter_recolor(a_img)
    print(f"\n{name}: 噪声谱拟合 σ(f)={a_coef:.1f}·f^-{b_coef:.2f}")
    out, sup, iw = whiten_denoise(a_img, a_coef, b_coef)
    print(f"  白化-还原往返误差 max|Δ|={np.abs(sup-a_img).max():.2f} "
          f"rms={np.sqrt(((sup-a_img)**2).mean()):.3f}")
    wff_only = load(name)
    wff_only = np.asarray(Image.open(os.path.join(ROOT, "结果", "wff", f"task_{name}_wff.bmp")).convert("L"), np.float64)

    panels = [("原始", a_img), ("裸 WFF", wff_only),
              (f"白化→WFF→还原/  b={b_coef:.2f}", out), ("白化后图像（供检查）", iw)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4))
    for ax, (t, im) in zip(axs.ravel(), panels):
        c = im[y0:y0 + hw, x0:x0 + hw]
        lo, hi = np.percentile(c, 2), np.percentile(c, 98)
        ax.imshow(np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255),
                  cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(t, fontsize=9.5)
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, f"whiten_{name}.png")
    fig.savefig(p, dpi=125)
    plt.close(fig)
    print("  wrote", p)
