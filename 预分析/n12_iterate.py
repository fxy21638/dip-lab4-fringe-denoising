# -*- coding: utf-8 -*-
"""按用户指出的思路验证：在归一化的 sin/cos 域里迭代，幅度不会衰减。

对比两条路（同一张 ideal/00）：
  路线 A（灰度域）：对灰度反复方向滤波 —— 预期越滤越糊（幅度衰减）
  路线 B（SCT 域）：cos/sin 双通道 → 滤波 → 重归一化 → 迭代 —— 预期不糊

量化"糊"：统计条纹调制幅度 b（以中值为中心的 p95-p5 / 2），b 掉得越快越糊。
"""
import os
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
        w = (0.5 * (1.0 + np.cos(2.0 * (theta - t)))) ** 2
        acc += w * np.fft.ifft2(F * Hk)
        wsum += w
    return np.real(acc) / (wsum + 1e-9)


def modulation(im, act_sigma=6):
    sm = gaussian_filter(im, act_sigma)
    med = np.median(sm)
    thr = 0.5 * (np.percentile(sm, 99) - np.percentile(sm, 1))
    act = np.abs(sm - med) > 0.25 * thr
    if act.sum() < 500:
        return float("nan")
    return float(0.5 * (np.percentile(sm[act], 95) - np.percentile(sm[act], 5)))


raw = load(os.path.join(IDEAL, "00.bmp"))
bg = gaussian_filter(raw, 30.0)
med = median_filter(raw, size=3)
th = orientation(med)
m0 = med - bg

# ---- 路线 A：灰度域反复滤波 ----
A = {}
cur = med.copy()
for it in (1, 2, 4):
    while True:
        cur = ori_gauss(cur, orientation(cur), 20, 1.5)
        break
for it in (1, 2, 4):
    cur = med.copy()
    for _ in range(it):
        cur = ori_gauss(cur, orientation(cur), 20, 1.5)
    A[it] = cur

# ---- 路线 B：SCT 域迭代 + 重归一化 ----
amp = np.maximum(gaussian_filter(np.sqrt(2 * gaussian_filter(m0 ** 2, 8.0)), 8.0), 1.0)
cp = np.clip(m0 / amp, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
B = {}
theta0 = orientation(m0)
cp_cur, sp_cur = cp.copy(), sp.copy()
for it in (1, 2, 4):
    for _ in range(1):
        pass
for it in (1, 2, 4):
    cp_cur, sp_cur = cp.copy(), sp.copy()
    for _ in range(it):
        cf = ori_gauss(cp_cur, theta0, 12, 2.5)
        sf = ori_gauss(sp_cur, theta0, 12, 2.5)
        nn = np.hypot(cf, sf) + 1e-12
        cp_cur, sp_cur = cf / nn, sf / nn
    B[it] = bg + amp * cp_cur

print(f"{'':6s}{'灰度域 b':>10}{'SCT域 b':>10}")
print(f"{'原始':6s}{modulation(med):10.2f}{modulation(bg + amp * cp):10.2f}")
for it in (1, 2, 4):
    print(f"{'第'+str(it)+'次':6s}{modulation(A[it]):10.2f}{modulation(B[it]):10.2f}")

PN = [("原始 1:1", med), ("老师 00-1", load(os.path.join(IDEAL, "00-1.bmp")))]
for it in (1, 2, 4):
    PN.append((f"灰度域 迭代{it}", A[it]))
for it in (1, 2, 4):
    PN.append((f"SCT域 迭代{it}", B[it]))

fig, axs = plt.subplots(2, len(PN), figsize=(2.9 * len(PN), 6.8))
for c, (lab, im) in enumerate(PN):
    cr = im[380:780, 680:1080]
    a, b = np.percentile(cr, [1, 99])
    axs[0, c].imshow(np.clip(cr, a, b), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=8.5)
    axs[0, c].axis("off")
    s = im[::4, ::4]
    a, b = np.percentile(s, [1, 99])
    axs[1, c].imshow(np.clip(s, a, b), cmap="gray", interpolation="nearest")
    axs[1, c].axis("off")
fig.suptitle("灰度域反复滤波 vs SCT 域迭代（重归一化）—— 上=1:1，下=全图", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_12_iterate.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)

