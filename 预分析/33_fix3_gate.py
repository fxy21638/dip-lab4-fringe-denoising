# -*- coding: utf-8 -*-
"""Step 33: 只跑 01.bmp —— 修 ③ 的背景大理石纹（单组件：置信门控）。

诊断（来自 32 轮）
  ③ 直接方向平均在**无条纹区**按随机方向拉长噪声 → 大理石/漩涡纹。
  σ白 掉到 0.07 是假象：沿脊低通使 Immerkær 算子测不到高频，
  方向性残留（跨脊方向的条纹状噪声）测不出来 → 必须看图。

修法（对照交接说明 三.5 的失败点）
  三.5 失败用的是 amp 权重：残余噪声把背景 amp 抬高 → 门控恒为 1 → 失效。
  这里改用结构张量**相干度** C = (λ1-λ2)/(λ1+λ2)：
  噪声在两个特征值上被同等抬高，比值不掉，所以背景 C→0 能真的分开。
  门控 g = smoothstep(C, c0, c1) 后再高斯平滑：
      out = bg + [ g·f_oriented + (1-g)·f_gauss4 ]
  条纹区走方向平均（保细环），无条纹区退回各向同性平滑（不编造结构）。

A/B
  V0 = 32 轮的 ③（无门控）
  V1 = V0 + 相干度门控（L=12, W=1）
  V2 = 相干度门控 + 沿脊长度缩短 L=6（细环更短的周期也能跟上）
  G  = 各向同性基线 ①+高斯σ4
指标：背景区(相干度<0.15) 8–18px 带通能量 = 大理石伪纹理；
      条纹区(相干度>0.6) 同频带能量 = 细环保留。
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
                      smoothstep, stage_report, plateau_fraction, fine_band_energy)

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTD = os.path.join(ROOT, "结果", "对比图")
os.makedirs(OUTD, exist_ok=True)
NAME = "01"

C0, C1 = 0.35, 0.65          # 相干度门控的两个拐点
GATE_SIGMA = 4.0


def gated_oriented(m, theta, coh, g, sig_long=12.0, sig_short=1.0, gauss_sig=4.0):
    f_or = oriented_avg(m, theta, 12, sig_long, sig_short, 4.0)
    f_iso = gaussian_filter(m, gauss_sig)
    return g * f_or + (1.0 - g) * f_iso, f_or, f_iso


def avg_band(img, mask, lo=0.055, hi=0.125):
    b = bandpass(img, lo, hi)
    return float(b[mask].std()) if mask.sum() > 200 else float("nan")


P = Params(bg_sigma=80.0, sig_long=12.0, sig_short=1.0)
full = read_bmp(os.path.join(BASE, NAME + ".bmp"))
st = run_chain(full, P)
bg, m, pf = st["bg"], st["m"], st["pf"]
theta, coh = structure_tensor_info(m, P.theta_sigma)
g = gaussian_filter(smoothstep(coh, C0, C1), GATE_SIGMA)

f_v0 = st["f"]
v0 = bg + f_v0
f_v1, f_or, f_iso = gated_oriented(m, theta, coh, g, 12.0, 1.0)
v1 = bg + f_v1
f_v2, _, _ = gated_oriented(m, theta, coh, g, 6.0, 1.0)
v2 = bg + f_v2
gauss4 = bg + f_iso

# ---- 掩膜：背景/条纹（用固定分位数阈值，保证四张图同一掩膜，A/B 才可比） ----
bgmask = coh < 0.15
fgmask = coh > 0.60
print(f"01.bmp  背景掩膜 {100*bgmask.mean():.1f}%  条纹掩膜 {100*fgmask.mean():.1f}%  "
      f"门控均值 {g.mean():.3f}  条纹区门控均值 {g[fgmask].mean():.3f}  "
      f"背景区门控均值 {g[bgmask].mean():.3f}")

rows = []
for lab, im in (("V0 方向平均(无门控)", v0), ("V1 门控 L=12", v1),
                ("V2 门控 L=6", v2), ("G 高斯σ4", gauss4)):
    rows.append(dict(method=lab,
                     sigma_bg=round(avg_band(im, bgmask), 2),
                     sigma_fg=round(avg_band(im, fgmask), 2),
                     sigma_white=round(noise_sigma_white(im), 2),
                     plateau=round(plateau_fraction(im), 4)))
for r in rows:
    print(f"  {r['method']:<22s} 背景伪纹理={r['sigma_bg']:6.2f}  "
          f"条纹细环={r['sigma_fg']:6.2f}  σ白={r['sigma_white']:5.2f}  plateau={r['plateau']:.4f}")

# ---- 面板 ----
half = 280
cy, cx = 785, 1050
sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
a, b = np.percentile(st["input"][sl], [2, 98])


def panel(ax, im, lab, vlim=(a, b), fs=9):
    ax.imshow(np.clip(im[sl], *vlim), cmap="gray", interpolation="nearest",
              vmin=vlim[0], vmax=vlim[1])
    ax.set_title(lab, fontsize=fs)
    ax.axis("off")


fig = plt.figure(figsize=(15.5, 10.2))
gs = fig.add_gridspec(2, 3, hspace=0.08, wspace=0.03)
panel(fig.add_subplot(gs[0, 0]), st["input"], "输入")
panel(fig.add_subplot(gs[0, 1]), pf, "① 掩膜中值3")
panel(fig.add_subplot(gs[0, 2]), v0, "V0 ③ 无门控（背景大理石）")
panel(fig.add_subplot(gs[1, 0]), v1, "V1 ③ + 相干度门控 L=12")
panel(fig.add_subplot(gs[1, 1]), v2, "V2 门控 + L=6")
panel(fig.add_subplot(gs[1, 2]), gauss4, "G 各向同性 高斯σ4")
fig.suptitle(f"01.bmp  560px 细节区（同一显示窗口 {a:.0f}–{b:.0f}，未拉伸）", fontsize=13)
outp = os.path.join(OUTD, "fix3_gate_01.png")
fig.savefig(outp, dpi=100, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

# ---- 原生分辨率细节 ----
half = 110
sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
v = np.percentile(st["input"][sl], [5, 95])
fig, axs = plt.subplots(1, 6, figsize=(19.2, 3.7))
for ax, (lab, im) in zip(axs, (("输入", st["input"]), ("① 中值3", pf), ("V0 无门控", v0),
                               ("V1 门控L12", v1), ("V2 门控L6", v2), ("G 高斯σ4", gauss4))):
    ax.imshow(np.clip(im[sl], *v), cmap="gray", interpolation="nearest", vmin=v[0], vmax=v[1])
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle("01.bmp 原生分辨率 220×220（p5–p95，未缩放）", fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "fix3_gate_zoom_01.png")
fig.savefig(outp, dpi=110, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

# ---- 门控是否真的分开了：相干度直方图 + 门控图 ----
fig, axs = plt.subplots(1, 3, figsize=(16, 3.9))
axs[0].hist(coh.ravel()[::5], bins=120, range=(0, 1), color="0.35")
axs[0].axvline(C0, color="r", ls="--"); axs[0].axvline(C1, color="r", ls="--")
axs[0].set_title("结构张量相干度 C 直方图（红=门控拐点）", fontsize=10)
axs[0].set_yscale("log")
axs[0].set_xlabel("C"); axs[0].set_ylabel("像素数(对数)")
im0 = axs[1].imshow(coh[sl], cmap="magma", vmin=0, vmax=1); axs[1].set_title("C（细节区）", fontsize=10)
axs[1].axis("off")
axs[2].imshow(g[sl], cmap="viridis", vmin=0, vmax=1); axs[2].set_title(f"门控 g = smoothstep(C,{C0},{C1})", fontsize=10)
axs[2].axis("off")
fig.colorbar(im0, ax=axs[1], fraction=0.046)
fig.tight_layout()
outp = os.path.join(OUTD, "fix3_gate_maps_01.png")
fig.savefig(outp, dpi=112, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

with open(os.path.join(OUTD, "fix3_gate_01.json"), "w", encoding="utf-8") as f:
    json.dump({"image": NAME, "c0": C0, "c1": C1, "gate_sigma": GATE_SIGMA,
               "gate_mean": float(g.mean()), "gate_fg": float(g[fgmask].mean()),
               "gate_bg": float(g[bgmask].mean()), "rows": rows},
              f, ensure_ascii=False, indent=2)
