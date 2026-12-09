# -*- coding: utf-8 -*-
"""把本方法输出转成"归一化相位"表示（127.5 + 127.5·cosφ̂），与老师 00-1 同表示对比。

这一步的假设：老师的输出是归一化条纹（cosφ 直接当图像），
我们输出强度所以显"软"；改成同表示后应当一样"锋利"，且更干净。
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

intensity = bg + amp * cp                 # 强度表示（物理幅度）
norm_phase = 127.5 + 127.5 * cp           # 归一化相位表示（与老师同）

Image.fromarray(np.clip(intensity, 0, 255).astype(np.uint8), "L").save(
    os.path.join(OUTDIR, "ideal00_intensity.png"))
Image.fromarray(np.clip(norm_phase, 0, 255).astype(np.uint8), "L").save(
    os.path.join(OUTDIR, "ideal00_normphase.png"))

# 与老师的拟合度（同表示下）
def r2(x, t):
    X = np.column_stack([x.ravel(), np.ones(x.size)])
    c, *_ = np.linalg.lstsq(X, t.ravel(), rcond=None)
    pred = (X @ c).reshape(t.shape)
    return 1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2), c, pred


cy, cx, C = raw.shape[0] // 2, raw.shape[1] // 2, 256
cr = raw[cy - C:cy + C, cx - C:cx + C]
ct = ref[cy - C:cy + C, cx - C:cx + C]
mn = median_filter(cr, size=3)
bgn = gaussian_filter(mn, 30.0)
mm = mn - bgn
ampn = np.maximum(np.sqrt(2 * gaussian_filter(mm ** 2, 10.0)), 1.0)
thn = orient(mm)
cpn = np.clip(mm / ampn, -1, 1)
spn = np.sqrt(np.clip(1 - cpn ** 2, 0, 1))
for _ in range(2):
    cf, sf = og(cpn, thn), og(spn, thn)
    nn2 = np.hypot(cf, sf) + 1e-12
    cpn, spn = cf / nn2, sf / nn2
nrm = 127.5 + 127.5 * cpn

r2_med, _, _ = r2(median_filter(cr, size=11), ct)
r2_norm, _, _ = r2(nrm, ct)
print(f"R2 vs 老师:  中值11 {r2_med:.4f}   本方法(归一化) {r2_norm:.4f}")

# 直方图对比
def hist(a, mask=None):
    v = a[mask] if mask is not None else a.ravel()
    h, e = np.histogram(v, bins=40, range=(0, 255))
    return h / max(h.sum(), 1)

h_ours, h_ref = hist(np.clip(norm_phase, 0, 255)), hist(ref)
print(f"两端占比  本方法 {100*(h_ours[:5].sum()+h_ours[-5:].sum()):.1f}%   "
      f"老师 {100*(h_ref[:5].sum()+h_ref[-5:].sum()):.1f}%")

PN = [("原始", raw), ("本方法 强度表示", intensity),
      ("本方法 归一化相位", np.clip(norm_phase, 0, 255)), ("老师 00-1", ref)]
fig, axs = plt.subplots(2, len(PN), figsize=(3.6 * len(PN), 7.4))
for c, (lab, im) in enumerate(PN):
    s = im[::4, ::4]
    a, b = 0, 255
    axs[0, c].imshow(np.clip(s, a, b), cmap="gray", interpolation="nearest")
    axs[0, c].set_title(lab, fontsize=9.5)
    axs[0, c].axis("off")
    crp = im[400:800, 680:1080]
    axs[1, c].imshow(np.clip(crp, a, b), cmap="gray", interpolation="nearest")
    axs[1, c].set_title("1:1  (统一 0-255 显示，不各自拉伸)", fontsize=8)
    axs[1, c].axis("off")
fig.suptitle("same-representation 对比：强度表示 vs 归一化相位表示（统一 0-255，不per-image拉伸）",
             fontsize=12.5)
fig.tight_layout()
out = os.path.join(ROOT, "结果", "对比图", "new_18_normphase.png")
fig.savefig(out, dpi=105)
plt.close(fig)
print("saved", out)
