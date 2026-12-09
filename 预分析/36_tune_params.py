# -*- coding: utf-8 -*-
"""Step 36: 只跑 01.bmp —— 给"可调但上轮欠参数"的方法补扫描。

35 轮里双边(σc=25)、导向滤波(eps=.01)对 σ≈74 的白噪声几乎不动作，
NLM(h=70)、TV(w=.12) 也偏保守，直接横向比较不公平。这里各扫一组参数。
"""
import sys, os, json
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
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
from common.metrics import bandpass, noise_sigma_white
from pipeline import (Params, run_chain, structure_tensor_info, smoothstep,
                      plateau_fraction)
from skimage import restoration

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTD = os.path.join(ROOT, "结果", "对比图")
NAME = "01"
CY, CX, HALF, DISP = 785, 1050, 384, 104
full = read_bmp(os.path.join(BASE, NAME + ".bmp"))
img = full[CY - HALF:CY + HALF, CX - HALF:CX + HALF]
sl = (slice(DISP, DISP + 560), slice(DISP, DISP + 560))

P = Params(bg_sigma=80.0)
st = run_chain(img, P)
pf, m = st["pf"], st["m"]
theta, coh = structure_tensor_info(m, P.theta_sigma)
bgmask, fgmask = coh < 0.15, coh > 0.60


def bilateral(x, sc, ss):
    return 255.0 * restoration.denoise_bilateral(
        np.clip(x, 0, 255) / 255.0, sigma_color=sc / 255.0, sigma_spatial=ss,
        channel_axis=None)


def nlm(x, h):
    return 255.0 * restoration.denoise_nl_means(
        np.clip(x, 0, 255) / 255.0, h=h / 255.0, patch_size=5, patch_distance=6,
        fast_mode=True)


def tv(x, w):
    return 255.0 * restoration.denoise_tv_chambolle(
        np.clip(x, 0, 255) / 255.0, weight=w)


def guided(x, r, eps):
    mI = uniform_filter(x, 2 * r + 1)
    var = uniform_filter(x * x, 2 * r + 1) - mI * mI
    a = var / (var + eps * 255 ** 2)
    b = mI - a * mI
    return uniform_filter(a, 2 * r + 1) * x + uniform_filter(b, 2 * r + 1)


CANDS = [
    ("双边 σc60 σs3", lambda x: bilateral(x, 60, 3)),
    ("双边 σc120 σs3", lambda x: bilateral(x, 120, 3)),
    ("双边 σc180 σs5", lambda x: bilateral(x, 180, 5)),
    ("双边 σc240 σs5", lambda x: bilateral(x, 240, 5)),
    ("NLM h=100", lambda x: nlm(x, 100)),
    ("NLM h=150", lambda x: nlm(x, 150)),
    ("NLM h=220", lambda x: nlm(x, 220)),
    ("①→NLM h40", lambda x: nlm(pf, 40)),
    ("①→NLM h60", lambda x: nlm(pf, 60)),
    ("①→NLM h80", lambda x: nlm(pf, 80)),
    ("TV w=0.20", lambda x: tv(x, 0.20)),
    ("TV w=0.35", lambda x: tv(x, 0.35)),
    ("导向 r8 eps.05", lambda x: guided(x, 8, 0.05)),
    ("导向 r12 eps.20", lambda x: guided(x, 12, 0.20)),
    ("导向 r16 eps.40", lambda x: guided(x, 16, 0.40)),
    ("中值 7×7", lambda x: median_filter(x, 7)),
]

rows, outs = [], {}
for lab, fn in CANDS:
    out = fn(img)
    outs[lab] = out
    b = bandpass(out, 0.055, 0.125)
    rows.append(dict(name=lab, sigma_white=round(noise_sigma_white(out), 2),
                     noise_bg=round(float(b[bgmask].std()), 2),
                     detail_fg=round(float(b[fgmask].std()), 2),
                     plateau=round(plateau_fraction(out), 4)))
print(f"{'设置':<20s}{'σ白':>7s}{'背景伪纹理':>10s}{'条纹细节':>9s}{'plateau':>9s}")
for r in rows:
    print(f"{r['name']:<20s}{r['sigma_white']:7.2f}{r['noise_bg']:10.2f}"
          f"{r['detail_fg']:9.2f}{r['plateau']:9.4f}")

v = np.percentile(pf, [2, 98])
VAL = (float(v[0]), float(v[1]))
panels = [("输入", img)] + [(k, outs[k]) for k, _ in CANDS]
ncol = 5
fig, axs = plt.subplots(int(np.ceil(len(panels) / ncol)), ncol,
                        figsize=(3.0 * ncol, 3.3 * int(np.ceil(len(panels) / ncol))),
                        squeeze=False)
for ax, (lab, im) in zip(axs.ravel(), panels):
    ax.imshow(np.clip(im[sl], *VAL), cmap="gray", interpolation="nearest",
              vmin=VAL[0], vmax=VAL[1])
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
for ax in axs.ravel()[len(panels):]:
    ax.axis("off")
fig.suptitle(f"01.bmp 560px —— 双边/NLM/TV/导向/中值7 的参数扫描（同一显示窗口 {VAL[0]:.0f}–{VAL[1]:.0f}）",
             fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "tune_params_01.png")
fig.savefig(outp, dpi=100, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

with open(os.path.join(OUTD, "tune_params_01.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
