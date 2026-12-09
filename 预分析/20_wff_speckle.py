# -*- coding: utf-8 -*-
"""Step 20: 诊断 WFF 输出的"麻点/拼布"，并验证两个修法。

现象（结果/对比图/task_01_compare.png 的 wff 格）：条纹在，但满屏小尺度麻点，
呈拼布状。原因假设：
  H1 融合权重是逐像素 winner-take-all（power=8），相邻像素在几个通道间跳变
     → 相位来源在像素间不连续 → 拼布
  H2 窗太小：sigma_factor=6 时 σ=T/6，对 T=12 只有 2 px，有效平均面积 ~50 px，
     不足以压住 σ=74 的白噪声 → 带内残噪
  H3 两者兼有

验证：在同一块 real crop 上并排比较
  A 现状 (sf=6, p=8, 权重不平滑)
  B 权重空间平滑 (sigma_w=4)
  C 加大窗 (sf=3)
  D B+C
"""
import sys, os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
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

from common.io_preprocess import read_bmp, list_bmps
from wff import gabor_bank

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")


def wff_v2(m, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
           sigma_factor=6.0, power=8.0, w_sigma=0.0, pad=64):
    """与 wff_filter 相同，但融合权重可选做空间平滑。

    w_sigma > 0 时，对 |c_k|^p 先做高斯平滑再归一化 —— 等价于"邻域内同频段
    一起投票"，避免逐像素在通道间跳变造成的拼布。
    """
    a = m.astype(np.float64)
    a = a - a.mean()
    ap = np.pad(a, pad, mode="reflect")
    shape = ap.shape
    F = np.fft.fft2(ap)

    numer = np.zeros(shape, np.complex128)
    denom = np.zeros(shape, np.float64)

    for ker, size, T, th in gabor_bank(periods, n_orient, sigma_factor):
        k = np.zeros(shape, np.complex128)
        kh, kw = ker.shape
        k[:kh, :kw] = ker
        k = np.roll(k, (-(kh // 2), -(kw // 2)), axis=(0, 1))
        c = np.fft.ifft2(F * np.fft.fft2(k))
        w = np.abs(c) ** power
        if w_sigma > 0:
            w = gaussian_filter(w.real, w_sigma).astype(np.float64)
        numer += w * c
        denom += w

    z = numer / (denom + 1e-12)
    out = 2.0 * np.real(z)
    return out[pad:-pad, pad:-pad]


def band_rms(x):
    """带通 RMS，用作"可见麻点"的粗代理。"""
    from common.metrics import bandpass
    b = bandpass(x)
    return float(np.sqrt(np.mean(b ** 2)))


name = "01"
full = read_bmp(os.path.join(NOISY, name + ".bmp"))
H, W = full.shape
cy, cx = int(H * 0.45), int(W * 0.50)
c = 300
crop = full[cy - c:cy + c, cx - c:cx + c]
m = crop - gaussian_filter(crop, 25.0)      # 粗略去背景，只留条纹

variants = [
    ("A 现状 sf=6 p=8 ws=0", dict(sigma_factor=6.0, power=8.0, w_sigma=0.0)),
    ("B 权重平滑 ws=4", dict(sigma_factor=6.0, power=8.0, w_sigma=4.0)),
    ("C 大窗 sf=3 p=4", dict(sigma_factor=3.0, power=4.0, w_sigma=0.0)),
    ("D 大窗+平滑 sf=3 p=4 ws=4", dict(sigma_factor=3.0, power=4.0, w_sigma=4.0)),
]

imgs = [("输入", crop)]
print(f"{'variant':30s}{'输出标准差':>10}{'带通RMS':>10}")
for lab, kw in variants:
    out = wff_v2(m, **kw)
    imgs.append((lab, out))
    print(f"{lab:30s}{out.std():10.2f}{band_rms(out):10.2f}")

fig, axs = plt.subplots(1, len(imgs), figsize=(4.0 * len(imgs), 4.4))
for ax, (lab, im) in zip(np.atleast_1d(axs), imgs):
    lo, hi = np.percentile(im, [2, 98])
    ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle(f"{name}.bmp {2*c}x{2*c} crop：WFF 麻点诊断与两种修法（各自 p2-p98 显示）", fontsize=12)
fig.tight_layout()
outp = os.path.join(ROOT, "结果", "对比图", "wff_speckle_diagnosis.png")
fig.savefig(outp, dpi=110)
plt.close(fig)
print("saved", outp)
