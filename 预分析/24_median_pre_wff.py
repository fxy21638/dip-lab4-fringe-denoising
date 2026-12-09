# -*- coding: utf-8 -*-
"""Step 24: 中值预滤 → WFF 精修。按用户建议直接试。

假设：WFF 的蠕虫/拼布来自"输入噪声太强，Gabor 在纯噪声区乱选通道"。
若先用小核中值把噪声压一个数量级（median3: σ白 74->14，median5: ->6），
WFF 的输入变干净，就不该再产生蠕虫。
"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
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
from common.metrics import noise_sigma_white
from wff import gabor_bank


def wff_gated(m, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
              sigma_factor=6.0, power=8.0, w_sigma=4.0,
              gate_a=8.0, gate_k=2.0, pad=64):
    a = m.astype(np.float64) - m.mean()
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
            w = gaussian_filter(w.real, w_sigma)
        numer += w * c
        denom += w
    z = (numer / (denom + 1e-12))[pad:-pad, pad:-pad]
    fringe = 2.0 * np.real(z)
    amp = 2.0 * np.abs(z)
    amp_s = gaussian_filter(amp, gate_a)
    t = gate_k * float(np.percentile(amp_s, 50))
    gate = amp_s ** 2 / (amp_s ** 2 + t ** 2 + 1e-12)
    return fringe * gate


name = "01"
full = read_bmp(os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像",
                             "待处理图像", name + ".bmp"))
H, W = full.shape
cy, cx = int(H * 0.45), int(W * 0.50)
c = 300
crop = full[cy - c:cy + c, cx - c:cx + c]
bg = gaussian_filter(crop, 25.0)

panels = [("输入", crop), ("高斯 σ=4", gaussian_filter(crop, 4))]
print(f"{'method':26s}{'σ白':>8}")

for k in (3, 5):
    med = median_filter(crop, size=k)
    panels.append((f"中值 {k}×{k}（预滤）", med))
    print(f"{'median ' + str(k):26s}{noise_sigma_white(med):8.2f}")

    m = med - bg
    out = bg + wff_gated(m)
    panels.append((f"中值 {k} + WFF 门控", out))
    print(f"{'median ' + str(k) + ' + wff':26s}{noise_sigma_white(out):8.2f}")

    m2 = med - gaussian_filter(med, 25.0)
    out2 = bg + wff_gated(m2, sigma_factor=3.0, power=4.0)
    panels.append((f"中值 {k} + WFF(大窗)", out2))
    print(f"{'median ' + str(k) + ' + wff(sf=3)':26s}{noise_sigma_white(out2):8.2f}")

fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.3))
for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
    lo, hi = np.percentile(im, [2, 98])
    ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle(f"{name}.bmp 600x600：中值预滤 → WFF 精修（各自 p2-p98 显示）", fontsize=12)
fig.tight_layout()
outp = os.path.join(ROOT, "结果", "对比图", "median_pre_wff.png")
fig.savefig(outp, dpi=110)
plt.close(fig)
print("saved", outp)
