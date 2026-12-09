# -*- coding: utf-8 -*-
"""四种方法正面对比（同一张 ideal/00）。

a 加窗傅里叶 WFF   —— 吃"频谱位置"：只保留条纹瞬时频率附近的系数
b 平稳小波 SWT     —— 吃"稀疏性"：小系数阈值收缩
c 正余弦 SCT       —— 吃"相位连续性"：sin/cos 双通道 + 方向平均
d 深度学习         —— 吃"数据先验"：需要配对数据，本任务只有 6 对（下面单独讨论）

本方法（中值3 + 方向各向异性高斯）作为参照放在最后一格。
WFF 这次喂的是"中值预滤后"的图，而不是原始噪声图（这是上一轮失败的根因）。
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


def hst(m, r1=0.0, pad=64):
    p = np.pad(m, pad, mode="reflect")
    H, W = p.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    r = np.hypot(fy, fx)
    win = np.ones_like(r) * (1.0 - np.exp(-(r / 0.02) ** 2))
    if r1 > 0:
        win *= np.exp(-(r / r1) ** 2)
    z = np.fft.ifft2(np.fft.fft2(p) * np.exp(1j * np.arctan2(fy, fx)) * win)
    return z[pad:-pad, pad:-pad]


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)

print("计算 a: WFF（喂中值预滤后的图）...")
a_wff = wff_filter(med, periods=(12, 18, 26, 36, 50, 70), n_orient=8,
                   sigma_factor=6.0, power=8.0, thresh=0.0) + np.median(med)

print("计算 b: 平稳小波 SWT ...")
b_wav = swt_denoise(med, "sym4", 3)

print("计算 c: SCT（sin/cos 双通道 + 方向平均）...")
m = med - gaussian_filter(med, 30.0)
z = hst(m, r1=0.25)
amp = np.maximum(gaussian_filter(2 * np.abs(z), 10.0), 1.0)
cp = np.clip(m / amp, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
th = orientation(m)
for _ in range(2):
    cf, sf = ori_gauss(cp, th), ori_gauss(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn
c_sct = gaussian_filter(med, 30.0) + amp * cp

print("计算 d: 本方法（方向平均）...")
d_ours = ori_gauss(med, th)

PN = [("原始 00.bmp", raw), ("a 加窗傅里叶 WFF", a_wff), ("b 平稳小波 SWT", b_wav),
      ("c 正余弦 SCT", c_sct), ("本方法 方向平均", d_ours), ("老师 00-1.bmp", ref)]

for tag, im in (("wff", a_wff), ("swt", b_wav), ("sct", c_sct), ("ours", d_ours)):
    p1, p99 = np.percentile(im, [1, 99])
    Image.fromarray(np.clip((im - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8), "L") \
        .save(os.path.join(OUTDIR, f"ideal00_{tag}.png"))

fig, axs = plt.subplots(2, len(PN), figsize=(3.2 * len(PN), 7.4))
for c, (lab, im) in enumerate(PN):
    s = im[::4, ::4]
    a, b = np.percentile(s, [1, 99])
    axs[0, c].imshow(np.clip(s, a, b), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=9)
    axs[0, c].axis("off")
    cr = im[400:800, 700:1100]
    a, b = np.percentile(cr, [1, 99])
    axs[1, c].imshow(np.clip(cr, a, b), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("ideal/00：四种方法正面对比（上=全图缩略，下=同一 400x400 区域 1:1）", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_10_four_methods.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
