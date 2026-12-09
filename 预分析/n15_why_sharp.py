# -*- coding: utf-8 -*-
"""回答"老师那张为什么那么锋利"：把同样的拉伸+截断套到我们的软输出上。"""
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


def orient(x, sigma=5.0):
    gy, gx = np.gradient(x)
    Jxx = gaussian_filter(gx * gx, sigma); Jyy = gaussian_filter(gy * gy, sigma)
    Jxy = gaussian_filter(gx * gy, sigma)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2


def og(x, th, big=20.0, small=1.5, n=16):
    H, W = x.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    F = np.fft.fft2(x)
    acc = np.zeros((H, W), np.complex128); ws = np.zeros((H, W))
    for k in range(n):
        t = np.pi * k / n
        c, s = np.cos(t), np.sin(t)
        u = fx * c + fy * s; v = -fx * s + fy * c
        Hk = np.exp(-2 * np.pi ** 2 * (big ** 2 * u ** 2 + small ** 2 * v ** 2))
        w = (0.5 * (1.0 + np.cos(2.0 * (th - t)))) ** 2
        acc += w * np.fft.ifft2(F * Hk)
        ws += w
    return np.real(acc) / (ws + 1e-12)


def usm(im, amount=0.6, radius=2.0):
    return im + amount * (im - gaussian_filter(im, radius))


def hard_stretch(im, lo_pct=20.0, hi_pct=80.0):
    """模拟老师的"强拉伸+截断"：把中间 60% 的灰度拉满 0-255。"""
    lo, hi = np.percentile(im, [lo_pct, hi_pct])
    return np.clip((im - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255)


raw = load(os.path.join(IDEAL, "00.bmp"))
ref = load(os.path.join(IDEAL, "00-1.bmp"))
med = median_filter(raw, size=3)
bg = gaussian_filter(med, 30.0)
m = med - bg
amp = np.maximum(np.sqrt(2 * gaussian_filter(m ** 2, 10.0)), 1.0)
th = orient(m)
cp = np.clip(m / amp, -1, 1)
sp = np.sqrt(np.clip(1 - cp ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cp, th), og(sp, th)
    nn = np.hypot(cf, sf) + 1e-12
    cp, sp = cf / nn, sf / nn
soft = bg + amp * cp
sharp_soft = usm(soft, 0.6, 2.0)
hard = hard_stretch(sharp_soft)

for tag, im, pct in (("iters2_soft", soft, (1, 99)), ("usm", sharp_soft, (1, 99)),
                     ("usm_hardstretch", hard, (0, 100))):
    if pct == (0, 100):
        out = np.clip(im, 0, 255)
    else:
        p1, p99 = np.percentile(im, pct)
        out = np.clip((im - p1) / max(p99 - p1, 1e-6) * 255, 0, 255)
    Image.fromarray(out.astype(np.uint8), "L").save(os.path.join(OUTDIR, f"ideal00_{tag}.png"))

print("截断比例（=0 的像素占比）:")
for tag, im in (("我们 软输出", soft), ("我们 +USM", sharp_soft),
                ("我们 +USM+硬拉伸", hard), ("老师 00-1", ref)):
    a = np.clip(np.rint(im), 0, 255)
    print(f"  {tag:16s} at0={100*(a<=1).mean():6.2f}%   at255={100*(a>=254).mean():5.2f}%")

PN = [("原始", raw), ("我们 迭代2(软)", soft), ("+USM 0.6/2", sharp_soft),
      ("+USM+强拉伸截断", hard), ("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.0 * len(PN), 7.2))
for c, (lab, im) in enumerate(PN):
    s = im[::4, ::4]
    a, b = np.percentile(s, [1, 99])
    axs[0, c].imshow(np.clip(s, a, b), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=8.5)
    axs[0, c].axis("off")
    cr = im[400:800, 680:1080]
    a, b = np.percentile(cr, [1, 99])
    axs[1, c].imshow(np.clip(cr, a, b), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("老师那张的\"锋利\"是拉伸+截断造的：把我们软输出做同样处理", fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_15_why_sharp.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
