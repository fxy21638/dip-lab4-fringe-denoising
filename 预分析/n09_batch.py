# -*- coding: utf-8 -*-
"""批量：6 组配对（00-05）+ 11 张题目图。参数 sigma_long=20, sigma_short=1.5。

产出
  结果/新方法/<name>_full.png                    11 张题目图全尺寸
  结果/新方法/pair_<k>_ours.png                  6 组配对的本方法输出
  结果/对比图/new_09_pairs.png                   6 组配对三联图（原始/本方法/老师）
"""
import os, time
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
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
NOISY = os.path.join(BASE, "待处理图像")
OUTDIR = os.path.join(ROOT, "结果", "新方法")
os.makedirs(OUTDIR, exist_ok=True)

SIG_LONG, SIG_SHORT = 20.0, 1.5


def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)


def orientation(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma); Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def denoise(a):
    med = median_filter(a, size=3)
    th = orientation(med)
    H, W = med.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(med)
    acc = np.zeros((H, W), np.complex128); wsum = np.zeros((H, W))
    for k in range(16):
        t = np.pi * k / 16
        c, s = np.cos(t), np.sin(t)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (SIG_LONG ** 2 * u ** 2 + SIG_SHORT ** 2 * v ** 2))
        acc += np.fft.ifft2(F * Hk)
        wsum += (0.5 * (1.0 + np.cos(2.0 * (th - t)))) ** 2
    return np.real(acc) / (wsum + 1e-9)


def save8(im, path):
    p1, p99 = np.percentile(im, [1, 99])
    Image.fromarray(np.clip((im - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8), "L").save(path)


def shrink(a, f=4):
    H, W = a.shape
    H2, W2 = H // f * f, W // f * f
    return a[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean(axis=(1, 3))


# ---------- 6 组配对 ----------
pairs = ["00", "01", "02", "03", "04", "05"]
fig, axs = plt.subplots(len(pairs), 3, figsize=(13.5, 3.0 * len(pairs)))
for r, k in enumerate(pairs):
    t0 = time.time()
    raw = load(os.path.join(IDEAL, k + ".bmp"))
    ref = load(os.path.join(IDEAL, k + "-1.bmp"))
    ours = denoise(raw)
    save8(ours, os.path.join(OUTDIR, f"pair_{k}_ours.png"))
    for c, (lab, im) in enumerate([("原始", raw), ("本方法", ours), ("老师", ref)]):
        s = shrink(im, 4)
        a, b = np.percentile(s, [1, 99])
        axs[r, c].imshow(np.clip(s, a, b), cmap="gray", interpolation="nearest")
        axs[r, c].set_title(f"{k}.bmp {lab}" if c == 0 else lab, fontsize=9)
        axs[r, c].axis("off")
    print(f"pair {k}: {time.time()-t0:.1f}s")
fig.suptitle(f"6 组配对：原始 / 本方法(σ {SIG_LONG:g}/{SIG_SHORT:g}) / 老师结果（各自 p1-p99 显示）", fontsize=14)
fig.tight_layout()
p1 = os.path.join(ROOT, "结果", "对比图", "new_09_pairs.png")
fig.savefig(p1, dpi=105)
plt.close(fig)
print("saved", p1)

# ---------- 11 张题目图 ----------
for name in ["01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12"]:
    t0 = time.time()
    a = load(os.path.join(NOISY, name + ".bmp"))
    save8(denoise(a), os.path.join(OUTDIR, f"{name}_full.png"))
    print(f"task {name}: {time.time()-t0:.1f}s")
print("all done")
