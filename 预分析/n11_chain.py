# -*- coding: utf-8 -*-
"""方向滤波作为 baseline，四种方法接在其后（ideal/00）。

stage0 = 中值3 → 方向各向异性高斯(20/1.5)          ← baseline
a = stage0 → WFF
b = stage0 → SWT
c = stage0 → SCT（sin/cos 归一化 + 方向平均再精修）
题目：每种方法在"已经干净"的输入上还能不能再加分，还是会过度平滑。
"""
import os, sys
import numpy as np
from PIL import Image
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
from wff import wff_filter
from wavelet_denoise import swt_denoise

IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def orientation(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma); Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def ori_gauss(x, theta, big=20.0, small=1.5, n_ang=16):
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128); wsum = np.zeros((H, W))
    for k in range(n_ang):
        t = np.pi * k / n_ang
        c, s = np.cos(t), np.sin(t)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        acc += np.fft.ifft2(F * Hk)
        wsum += (0.5 * (1.0 + np.cos(2.0 * (theta - t)))) ** 2
    return np.real(acc) / (wsum + 1e-9)


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))

# stage0
med = median_filter(raw, size=3)
th = orientation(med)
base = ori_gauss(med, th, 20.0, 1.5)

print("a: stage0 → WFF ...")
a = wff_filter(base, periods=(10, 16, 24, 34, 48), n_orient=8,
               sigma_factor=6.0, power=6.0, thresh=0.3) + np.median(base)

print("b: stage0 → SWT ...")
b = swt_denoise(base, "sym4", 3, thr_scale=0.6)

print("c: stage0 → SCT 精修 ...")
bg = gaussian_filter(base, 30.0)
m = base - bg
cp = np.clip(m / (np.abs(m).max() + 1e-9) * 1.0, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
th2 = orientation(m)
for _ in range(1):
    cf, sf = ori_gauss(cp, th2, 20, 1.5), ori_gauss(sp, th2, 20, 1.5)
    nn = np.hypot(cf, sf) + 1e-12
    cp = cf / nn
c = bg + np.abs(m).max() * cp

PN = [("原始", raw), ("stage0 方向滤波(baseline)", base), ("a stage0→WFF", a),
      ("b stage0→SWT", b), ("c stage0→SCT", c), ("老师 00-1", ref)]

for tag, im in (("base", base), ("base_wff", a), ("base_swt", b), ("base_sct", c)):
    p1, p99 = np.percentile(im, [1, 99])
    Image.fromarray(np.clip((im - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8), "L") \
        .save(os.path.join(OUTDIR, f"ideal00_{tag}.png"))

fig, axs = plt.subplots(2, len(PN), figsize=(3.2 * len(PN), 7.4))
for cc, (lab, im) in enumerate(PN):
    s = im[::4, ::4]
    a1, b1 = np.percentile(s, [1, 99])
    axs[0, cc].imshow(np.clip(s, a1, b1), cmap="gray", interpolation="nearest")
    axs[0, cc].set_title(lab, fontsize=9)
    axs[0, cc].axis("off")
    cr = im[400:800, 700:1100]
    a1, b1 = np.percentile(cr, [1, 99])
    axs[1, cc].imshow(np.clip(cr, a1, b1), cmap="gray", interpolation="nearest")
    axs[1, cc].set_title("1:1", fontsize=8)
    axs[1, cc].axis("off")
fig.suptitle("方向滤波作 baseline，四种方法接在其后（ideal/00）", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_11_chain.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
