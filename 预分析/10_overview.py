# -*- coding: utf-8 -*-
"""Step 10: single-page diagnostic overview figure."""
import os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")
OUT = os.path.dirname(os.path.abspath(__file__))

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def dn(a, w=560):
    im = Image.fromarray(a.astype(np.uint8))
    h = int(round(w * im.size[1] / im.size[0]))
    return np.asarray(im.resize((w, h), Image.LANCZOS))

a = load(os.path.join(NOISY, "01.bmp"))
blur = gaussian_filter(a, 2.5)

fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05])

ax = fig.add_subplot(gs[0, 0])
ax.imshow(dn(a), cmap="gray", vmin=0, vmax=255)
ax.set_title("(a) 输入 01.bmp（缩略）\n看起来只有噪声", fontsize=11)
ax.axis("off")

ax = fig.add_subplot(gs[0, 1])
ax.imshow(dn(blur), cmap="gray", vmin=0, vmax=255)
ax.set_title("(b) 同一图 σ=2.5 轻平滑\n条纹浮现 → 信号确实被噪声淹没而非缺失", fontsize=11)
ax.axis("off")

ax = fig.add_subplot(gs[0, 2])
S = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]))))
S = S[::5, ::5]
ax.imshow(S, cmap="magma", extent=[-0.5, 0.5, -0.5, 0.5])
ax.set_title("(c) 对数幅度谱：平底=白噪声\n中央旁的小亮斑=仅存的条纹能量", fontsize=11)
ax.set_xlim(-0.25, 0.25); ax.set_ylim(-0.15, 0.15)

# ---- MNR bar chart ----
mnr = json.load(open(os.path.join(OUT, "snr_modulation.json"), encoding="utf-8"))
noisy = [r for r in mnr if r["group"] == "noisy"]
ideal = [r for r in mnr if r["group"] == "ideal"]
noisy.sort(key=lambda r: r["snr_db"])
ax = fig.add_subplot(gs[1, :])
names = [r["file"].replace(".bmp", "") for r in noisy]
vals = [r["snr_db"] for r in noisy]
colors = ["#c0392b" if v < -7 else ("#e67e22" if v < -2 else "#27ae60") for v in vals]
ax.bar(names, vals, color=colors, alpha=0.85)
lo = min(r["snr_db"] for r in ideal); hi = max(r["snr_db"] for r in ideal)
ax.axhspan(lo, hi, color="tab:blue", alpha=0.18, label=f"参考图(理想)区间 {lo:.1f}~{hi:.1f} dB")
ax.axhline(0, color="k", lw=1, ls="--")
ax.set_ylabel("调制-噪声比 MNR (dB)", fontsize=11)
ax.set_title("(d) 13 张待处理图的调制-噪声比：红=被噪声淹没(<-7dB)，橙=勉强，绿=可见；蓝带=参考图水平", fontsize=11)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=10)
ax.tick_params(axis="x", labelsize=10)

# ---- histogram ----
ax = fig.add_subplot(gs[2, 0])
bg = a[20:340, 20:340]
ax.hist(bg.ravel(), bins=128, range=(0, 255), density=True, color="tab:gray", alpha=0.8)
ax.axhline(1 / 255, color="r", ls="--", lw=1.5, label="U(0,255) 理论")
ax.set_title(f"(e) 背景直方图：σ={bg.std():.1f}, 峰度={np.mean(((bg-bg.mean())/bg.std())**4):.2f}\n均匀分布理论 σ=73.6, 峰度=1.8", fontsize=10)
ax.set_xlabel("灰度"); ax.set_ylabel("概率密度")
ax.legend(fontsize=9)

# ---- ACF ----
ax = fig.add_subplot(gs[2, 1])
for f, c in (("01.bmp", "tab:red"), ("01-1.bmp", "tab:purple"), ("9.bmp", "tab:green")):
    im = load(os.path.join(NOISY, f))
    p = im[20:520, 20:520]
    p = p - p.mean()
    v = p.var()
    ac = [(p[:, :-L] * p[:, L:]).mean() / v for L in range(1, 31)]
    ax.plot(range(1, 31), ac, "-o", ms=2.5, lw=1.2, color=c, label=f)
ax.axhline(0, color="k", lw=0.8)
ax.set_title("(f) 背景自相关：01 在 lag=1 就掉到 0（白噪声）；\n01-1 / 9 有长尾（低频斑块）", fontsize=10)
ax.set_xlabel("lag (px)"); ax.set_ylabel("ACF"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

# ---- local period vs radius schematic (measured p10..p90) ----
ax = fig.add_subplot(gs[2, 2])
ax.axis("off")
txt = (
    "噪声：加性、白、满量程均匀   σ≈74 (=255/√12)\n"
    "调制幅度 b：25 ~ 111 灰阶\n"
    "MNR：−9.4 ~ +0.7 dB（参考线 −2.9~+1.6）\n"
    "局部条纹周期：6 ~ ≥40 px（跨场 ≥4 倍）\n"
    "条纹区占画面：11% ~ 45%\n"
    "8bit 截断：约 9% 像素\n"
    "无 8×8 块效应；无同场景真值配对\n\n"
    "→ 结论：固定通带线性滤波无解\n"
    "→ 必须用「局部载频自适应」的变换域方法"
)
ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.5", fc="#f4f6f7", ec="#bdc3c7"))

fig.suptitle("高噪声激光干涉条纹图 —— 噪声诊断总览", fontsize=16, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(os.path.join(OUT, "诊断总览.png"), dpi=115)
print("saved 诊断总览.png")
