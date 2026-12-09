# -*- coding: utf-8 -*-
"""Step 34: 只跑 01.bmp —— 门控版 ③ 的沿脊长度 L 扫描。

33 轮结论：门控必需；L=12 明显糊掉细环（条纹区 8–18px 能量 3.07 vs L=6 的 5.46）。
这里在同一门控、同一掩膜下扫 L ∈ {4,6,8,12}，看"细节保留 / 背景干净"的折中位置。
判据（都看图为准）：
  背景伪纹理 ↓ 好；条纹细环 ↑ 好；plateau ↑ 差（削平）；σ白 只作参考。
"""
import sys, os, json
import numpy as np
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

from common.io_preprocess import read_bmp
from common.metrics import bandpass, noise_sigma_white
from pipeline import (Params, run_chain, oriented_avg, structure_tensor_info,
                      smoothstep, plateau_fraction)

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTD = os.path.join(ROOT, "结果", "对比图")
NAME = "01"
C0, C1, GS = 0.35, 0.65, 4.0
P = Params(bg_sigma=80.0, sig_long=12.0, sig_short=1.0)

full = read_bmp(os.path.join(BASE, NAME + ".bmp"))
st = run_chain(full, P)
bg, m, pf = st["bg"], st["m"], st["pf"]
theta, coh = structure_tensor_info(m, P.theta_sigma)
g = gaussian_filter(smoothstep(coh, C0, C1), GS)
bgmask, fgmask = coh < 0.15, coh > 0.60
f_iso = gaussian_filter(m, 4.0)


def avg_band(img, mask):
    b = bandpass(img, 0.055, 0.125)
    return float(b[mask].std()) if mask.sum() > 200 else float("nan")


rows = []
outs = {}
for L in (4.0, 6.0, 8.0, 12.0):
    f_or = oriented_avg(m, theta, 12, L, 1.0, 4.0)
    out = bg + g * f_or + (1 - g) * f_iso
    outs[L] = out
    rows.append(dict(L=L,
                     sigma_bg=round(avg_band(out, bgmask), 2),
                     sigma_fg=round(avg_band(out, fgmask), 2),
                     sigma_white=round(noise_sigma_white(out), 2),
                     plateau=round(plateau_fraction(out), 4)))
outs["G"] = bg + f_iso
rows.append(dict(L="G(σ4)", sigma_bg=round(avg_band(outs["G"], bgmask), 2),
                 sigma_fg=round(avg_band(outs["G"], fgmask), 2),
                 sigma_white=round(noise_sigma_white(outs["G"]), 2),
                 plateau=round(plateau_fraction(outs["G"]), 4)))
print(f"01.bmp 门控区：背景 {100*bgmask.mean():.1f}% / 条纹 {100*fgmask.mean():.1f}%")
for r in rows:
    print(f"  L={str(r['L']):>6s}  背景伪纹理={r['sigma_bg']:6.2f}  条纹细环={r['sigma_fg']:6.2f}  "
          f"σ白={r['sigma_white']:5.2f}  plateau={r['plateau']:.4f}")

half = 280
cy, cx = 785, 1050
sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
a, b = np.percentile(st["input"][sl], [2, 98])
panels = [("输入", st["input"]), ("① 掩膜中值3", pf),
          ("③g L=4", outs[4.0]), ("③g L=6", outs[6.0]),
          ("③g L=8", outs[8.0]), ("③g L=12", outs[12.0]),
          ("G 各向同性σ4", outs["G"])]
fig, axs = plt.subplots(1, len(panels), figsize=(2.95 * len(panels), 4.0))
for ax, (lab, im) in zip(axs, panels):
    ax.imshow(np.clip(im[sl], a, b), cmap="gray", interpolation="nearest", vmin=a, vmax=b)
    ax.set_title(lab, fontsize=10)
    ax.axis("off")
fig.suptitle(f"01.bmp 560px 细节区（同一显示窗口 {a:.0f}–{b:.0f}）：门控版 ③ 的沿脊长度 L 扫描", fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "sweepL_01.png")
fig.savefig(outp, dpi=104, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

# 原生分辨率
half = 110
sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
v = np.percentile(st["input"][sl], [5, 95])
fig, axs = plt.subplots(1, len(panels), figsize=(3.05 * len(panels), 3.6))
for ax, (lab, im) in zip(axs, panels):
    ax.imshow(np.clip(im[sl], *v), cmap="gray", interpolation="nearest", vmin=v[0], vmax=v[1])
    ax.set_title(lab, fontsize=10)
    ax.axis("off")
fig.suptitle("01.bmp 原生分辨率 220×220（p5–p95，未缩放）", fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "sweepL_zoom_01.png")
fig.savefig(outp, dpi=112, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

with open(os.path.join(OUTD, "sweepL_01.json"), "w", encoding="utf-8") as f:
    json.dump({"image": NAME, "rows": rows}, f, ensure_ascii=False, indent=2)
