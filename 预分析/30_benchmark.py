# -*- coding: utf-8 -*-
"""Step 30: 系统重跑 —— 统一基准，所有候选方法正面对比。

评价分两层
  A 合成真值（8 例：周期 12/20/30/45 × 均匀/高斯噪声）→ PSNR、SSIM，客观排名
  B 真实图（01/5/9）→ σ白、plateau_fraction + 并排图，人工确认

候选方法（都接受灰度图，返回同尺寸 float）
  gauss4            高斯 σ=4
  median11          中值 11×11（复刻老师路线）
  med3_gauss4       中值 3 预滤 → 高斯 σ=4
  med3_oriented     中值 3 → 背景 → **方向平均直接作用于 m（不做归一化）**
  med3_oriented_bp  中值 3 → 背景 → **带通包络归一化 + 门控**（上一轮说的"最后一次"）
  swt               平稳小波 + BayesShrink
  wff               复 Gabor 滤波器组（旧主方案）
"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "代码"))
sys.path.insert(0, os.path.join(ROOT, "代码", "传统方法"))

from common.io_preprocess import read_bmp
from common.metrics import noise_sigma_white, bandpass, bandpass_ncc
from common.synth import make_pair
from common.preprocess import clip_mask, masked_median
from wff import wff_filter
from wavelet_denoise import swt_denoise

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")


# ---------------- 基础算子 ----------------
def oriented_avg(x, theta, n_ang=12, sig_long=12.0, sig_short=1.0, power=4.0):
    R = int(np.ceil(3 * sig_long))
    ax = np.arange(-R, R + 1, dtype=float)
    Y, X = np.meshgrid(ax, ax, indexing="ij")
    acc = np.zeros_like(x); wsum = np.zeros_like(x)
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = X * c + Y * s
        v = -X * s + Y * c
        ker = np.exp(-0.5 * (u ** 2 / sig_long ** 2 + v ** 2 / sig_short ** 2))
        ker /= ker.sum()
        resp = fftconvolve(x, ker, mode="same")
        w = (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** power
        acc += w * resp; wsum += w
    return acc / (wsum + 1e-12)


def structure_orientation(x, sigma=6.0):
    xs = gaussian_filter(x, sigma)
    gy, gx = np.gradient(xs)
    Jxx = gaussian_filter(gx * gx, sigma * 2)
    Jyy = gaussian_filter(gy * gy, sigma * 2)
    Jxy = gaussian_filter(gx * gy, sigma * 2)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


# ---------------- 方法 ----------------
def m_gauss4(img):
    return gaussian_filter(img.astype(float), 4)


def m_median11(img):
    return median_filter(img.astype(float), size=11)


def m_med3_gauss4(img):
    return gaussian_filter(median_filter(img.astype(float), size=3), 4)


def _med3_bg_m(img, bg_sigma=30.0):
    v = clip_mask(img)
    pf = masked_median(img, v, 3)
    bg = gaussian_filter(pf, bg_sigma)
    return pf, bg, pf - bg


def m_med3_oriented(img, sig_long=12.0, sig_short=1.0):
    pf, bg, m = _med3_bg_m(img)
    th = structure_orientation(m)
    return bg + oriented_avg(m, th, sig_long=sig_long, sig_short=sig_short)


def m_med3_oriented_bp(img, sig_long=12.0, sig_short=1.0, gate_k=0.5, amp_sigma=8.0):
    pf, bg, m = _med3_bg_m(img)
    m_bp = bandpass(m, 0.008, 0.12)                    # 只留条纹频段
    amp = np.sqrt(np.maximum(2.0 * gaussian_filter(m_bp ** 2, amp_sigma), 1.0))
    th = structure_orientation(m_bp)
    cos_p = np.clip(m_bp / amp, -1.0, 1.0)
    sin_p = np.sqrt(np.clip(1.0 - cos_p ** 2, 0.0, 1.0))
    for _ in range(2):
        cf = oriented_avg(cos_p, th, sig_long=sig_long, sig_short=sig_short)
        sf = oriented_avg(sin_p, th, sig_long=sig_long, sig_short=sig_short)
        nrm = np.hypot(cf, sf) + 1e-12
        cos_p, sin_p = cf / nrm, sf / nrm
    a_typ = float(np.percentile(amp, 90))
    gate = gaussian_filter(np.clip((amp - gate_k * a_typ) / (a_typ + 1e-9), 0, 1), 6.0)
    return bg + amp * cos_p * gate


def m_swt(img):
    return swt_denoise(img, "sym4", 3)


def m_wff(img):
    return wff_filter(img.astype(float), periods=(12, 18, 26, 36, 50, 70),
                      n_orient=8, sigma_factor=6.0, power=8.0, thresh=0.0) + np.median(img)


METHODS = {
    "gauss4": m_gauss4,
    "median11": m_median11,
    "med3_gauss4": m_med3_gauss4,
    "med3_oriented": m_med3_oriented,
    "med3_oriented_bp": m_med3_oriented_bp,
    "swt": m_swt,
    "wff": m_wff,
}


def psnr(x, y):
    mse = np.mean((np.asarray(x, float) - np.asarray(y, float)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))


# ================= A. 合成真值 =================
print("=" * 96)
print("A. 合成真值基准（PSNR dB，越高越好；输入是噪声图相对干净图的基线）")
print("=" * 96)
cases = []
for period in (12, 20, 30, 45):
    for noise in ("uniform", "gauss"):
        clean, noisy, meta = make_pair(384, 384, period_px=period, noise=noise, seed=21)
        cases.append((f"T{period}/{noise[:3]}", clean, noisy))

hdr = f"{'case':14s}{'input':>8}" + "".join(f"{k[:12]:>14s}" for k in METHODS)
print(hdr)
scores = {k: [] for k in METHODS}
for lab, clean, noisy in cases:
    row = f"{lab:14s}{psnr(noisy, clean):8.2f}"
    for k, fn in METHODS.items():
        try:
            p = psnr(fn(noisy), clean)
        except Exception as e:
            p = float("nan")
        scores[k].append(p)
        row += f"{p:14.2f}"
    print(row)
print("-" * len(hdr))
print(f"{'mean':14s}{'':8s}" + "".join(f"{np.nanmean(scores[k]):14.2f}" for k in METHODS))

# ================= B. 真实图 =================
print()
print("=" * 96)
print("B. 真实图（01 / 5 / 9）—— σ白 与 plateau_fraction")
print("=" * 96)
from scipy.ndimage import maximum_filter, minimum_filter
from common.metrics import fringe_region_mask


def plateau_fraction(img, win=5, tol=2.0):
    """条纹区内 5x5 邻域极差<=tol 的像素占比。中值会把正弦削成平台，该值高。"""
    a = np.asarray(img, float)
    r = maximum_filter(a, size=win) - minimum_filter(a, size=win)
    m = fringe_region_mask(a)
    n = int(m.sum())
    return float(((r <= tol) & m).sum() / n) if n else float("nan")
real_rows = []
for name in ("01", "5", "9"):
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    cy, cx = int(H * 0.45), int(W * 0.50)
    c = 280
    crop = full[cy - c:cy + c, cx - c:cx + c]
    for k, fn in METHODS.items():
        out = fn(crop)
        real_rows.append((name, k, noise_sigma_white(out), plateau_fraction(out)))
    real_rows.append((name, "input", noise_sigma_white(crop), plateau_fraction(crop)))

print(f"{'img':5s}{'method':20s}{'σ白':>9}{'plateau':>10}")
for r in real_rows:
    print(f"{r[0]:5s}{r[1]:20s}{r[2]:9.2f}{r[3]:10.4f}")

# ---- 拼图 ----
name = "01"
full = read_bmp(os.path.join(BASE, name + ".bmp"))
H, W = full.shape
cy, cx = int(H * 0.45), int(W * 0.50)
c = 280
crop = full[cy - c:cy + c, cx - c:cx + c]
panels = [("输入", crop)] + [(k, fn(crop)) for k, fn in METHODS.items()]
fig, axs = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 4.4))
for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
    lo, hi = np.percentile(im, [2, 98])
    ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle(f"{name}.bmp：所有候选方法同尺度对比（各自 p2-p98 显示）", fontsize=13)
fig.tight_layout()
outp = os.path.join(ROOT, "结果", "对比图", "bench_all_methods_01.png")
fig.savefig(outp, dpi=110)
plt.close(fig)
print("\nsaved", outp)

