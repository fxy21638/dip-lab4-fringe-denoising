# -*- coding: utf-8 -*-
"""Step 21: 给 WFF 加置信度门控，压掉背景里的"毛刷/蠕虫"纹理。

诊断（step 20 的图）：条纹本身恢复得好，但纯噪声背景被 Gabor 滤成
各向异性的蠕虫状斑块。原因是融合后没有做"低幅响应抑制"——
WFF 原始定义里这一步就是阈值，执行者因为合成数据(信噪比高)上阈值有害而关掉了，
但真实图 55%~89% 的面积是无条纹背景，那里必须门控。

门控形式（Wiener 型，连续、不产生硬边）：
    gate = A² / (A² + t²),   A = 2|z| 为融合后的条纹幅度
    out  = 2Re(z) · gate
t 用全图 A 的低分位数估计噪声地板，t = k · P(p)  (默认 p=50, k 由扫描定)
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
sys.path.insert(0, HERE)

from common.io_preprocess import read_bmp
from wff import gabor_bank


def wff_gated(m, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
              sigma_factor=6.0, power=8.0, w_sigma=4.0,
              gate_pct=50.0, gate_k=2.0, pad=64):
    """返回 (out, amp, gate)，out 已乘门控。"""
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
            w = gaussian_filter(w.real, w_sigma)
        numer += w * c
        denom += w

    z = numer / (denom + 1e-12)
    z = z[pad:-pad, pad:-pad]
    amp = 2.0 * np.abs(z)

    t = gate_k * float(np.percentile(amp, gate_pct))
    gate = amp ** 2 / (amp ** 2 + t ** 2 + 1e-12)
    return 2.0 * np.real(z) * gate, amp, gate


name = "01"
full = read_bmp(os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像",
                             "待处理图像", name + ".bmp"))
H, W = full.shape
cy, cx = int(H * 0.45), int(W * 0.50)
c = 300
crop = full[cy - c:cy + c, cx - c:cx + c]
m = crop - gaussian_filter(crop, 25.0)

base, amp, _ = wff_gated(m, gate_k=0.0, gate_pct=0.0)
print(f"{'variant':28s}{'out.std':>9}{'amp 中位':>10}{'amp p90':>9}{'门控后背景 std':>14}")

# 背景区域 = 全图中门控值很小的位置
imgs = [("输入", crop), ("无门控 (A现状+平滑)", base)]
for k in (1.0, 2.0, 3.0, 5.0):
    out, amp, gate = wff_gated(m, gate_k=k, gate_pct=50.0)
    bg = gate < 0.05
    bg_std = float(out[bg].std()) if bg.sum() > 1000 else float("nan")
    imgs.append((f"门控 k={k:g}", out))
    print(f"{'门控 k=' + str(k):28s}{out.std():9.2f}{np.median(amp):10.2f}"
          f"{np.percentile(amp, 90):9.2f}{bg_std:14.3f}")

fig, axs = plt.subplots(1, len(imgs), figsize=(3.8 * len(imgs), 4.3))
for ax, (lab, im) in zip(np.atleast_1d(axs), imgs):
    lo, hi = np.percentile(im, [2, 98])
    ax.imshow(np.clip(im, lo, hi), cmap="gray", interpolation="nearest")
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle(f"{name}.bmp 600x600：置信度门控压背景蠕虫纹理（各自 p2-p98 显示）", fontsize=12)
fig.tight_layout()
outp = os.path.join(ROOT, "结果", "对比图", "wff_gating_diagnosis.png")
fig.savefig(outp, dpi=110)
plt.close(fig)
print("saved", outp)
