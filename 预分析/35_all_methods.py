# -*- coding: utf-8 -*-
"""Step 35: 只跑 01.bmp —— 全域方法普查（经典算子 + 组合串接 + 本链路变体）。

用户要求："中值、均值、高斯等都试试，还有结合的滤波算法都试一下。"
所以这里不再挑 2-3 个，而是把能拿到的常规路线全跑一遍，出并排图。

评价约定（避免 PSNR 陷阱，见交接说明 四.1）
  * 主判据是图；数字只辅助。
  * 同图固定显示窗口（取 ① 输出的 p2–p98），不做逐面板拉伸 ——
    这样"更平滑"的算法看起来就更平滑，不会被各自的拉伸抹平差别。
  * 背景伪纹理 / 条纹细环用同一套掩膜（来自本链路的结构张量相干度），
    只做相对比较，不当绝对分数。

方法分三族
  S 单个：均值、高斯、中值、Wiener、双边、NLM、TV、Perona-Malik、小波、导向滤波
  C 组合：中值+高斯、中值+均值、高斯+中值、双边+中值 …
  O 本链路：① / ①+高斯 / ①②③ 无门控 / ①②③ 门控(L=4/6/8) / ①+NLM
"""
import sys, os, json, time
import numpy as np
from scipy.ndimage import (gaussian_filter, median_filter, uniform_filter,
                           gaussian_filter)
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
from common.preprocess import clip_mask, masked_median
from pipeline import (Params, run_chain, oriented_avg, structure_tensor_info,
                      smoothstep, plateau_fraction)
from scipy.signal import wiener
from skimage import restoration

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTD = os.path.join(ROOT, "结果", "对比图")
os.makedirs(OUTD, exist_ok=True)
NAME = "01"

# ---------------- 统一输入：768² 窗口（显示其内 560²） ----------------
CY, CX, HALF = 785, 1050, 384
full = read_bmp(os.path.join(BASE, NAME + ".bmp"))
img = full[CY - HALF:CY + HALF, CX - HALF:CX + HALF]
disp = 104                       # 显示时向内裁到 560
sl = (slice(disp, disp + 560), slice(disp, disp + 560))


def crop(half=110):
    c = 384
    return (slice(c - half, c + half), slice(c - half, c + half))


# ---------------- 基础算子 ----------------
def mean_f(x, k):
    return uniform_filter(x, size=k)


def pm_diffusion(x, niter=10, kappa=20.0, lam=0.2):
    """Perona–Malik 各向异性扩散（skimage 里没有现成的，手写 12 行）。"""
    im = x.astype(float).copy()
    for _ in range(niter):
        gy, gx = np.gradient(im)
        g = np.hypot(gx, gy)
        c = 1.0 / (1.0 + (g / kappa) ** 2)          # 边缘停止函数
        fy, fx = np.gradient(im)
        fl = np.zeros_like(im)
        fl[:, :-1] += c[:, :-1] * (im[:, 1:] - im[:, :-1])
        fl[:, 1:] += c[:, 1:] * (im[:, :-1] - im[:, 1:])
        fl[:-1, :] += c[:-1, :] * (im[1:, :] - im[:-1, :])
        fl[1:, :] += c[1:, :] * (im[:-1, :] - im[1:, :])
        im = im + lam * fl
    return im


def guided_filter(guide, src, r=4, eps=1e-2):
    """He 等导向滤波；guide=src=I 时退化为保边平滑。"""
    I, p = guide.astype(float), src.astype(float)
    mI = uniform_filter(I, 2 * r + 1)
    mp = uniform_filter(p, 2 * r + 1)
    cov = uniform_filter(I * p, 2 * r + 1) - mI * mp
    var = uniform_filter(I * I, 2 * r + 1) - mI * mI
    a = cov / (var + eps * 255 ** 2)
    b = mp - a * mI
    return uniform_filter(a, 2 * r + 1) * I + uniform_filter(b, 2 * r + 1)


def nlm(x, h=70.0, patch=5, pdist=6):
    return 255.0 * restoration.denoise_nl_means(
        np.clip(x, 0, 255) / 255.0, h=h / 255.0, patch_size=patch,
        patch_distance=pdist, fast_mode=True)


def bilateral(x, sc=25.0, ss=3.0):
    return 255.0 * restoration.denoise_bilateral(
        np.clip(x, 0, 255) / 255.0, sigma_color=sc / 255.0,
        sigma_spatial=ss, channel_axis=None)


def tv(x, weight=0.12):
    return 255.0 * restoration.denoise_tv_chambolle(
        np.clip(x, 0, 255) / 255.0, weight=weight)


def wavelet(x):
    from wavelet_denoise import swt_denoise
    return swt_denoise(x, "sym4", 3)


# ---------------- 本链路 ----------------
P = Params(bg_sigma=80.0)
st = run_chain(img, P)
valid, pf, bg, m = st["valid"], st["pf"], st["bg"], st["m"]
theta, coh = structure_tensor_info(m, P.theta_sigma)
g_gate = gaussian_filter(smoothstep(coh, 0.35, 0.65), 4.0)
f_iso = gaussian_filter(m, 4.0)
bgmask, fgmask = coh < 0.15, coh > 0.60


def chain_out(L):
    f_or = oriented_avg(m, theta, 12, L, 1.0, 4.0)
    return bg + g_gate * f_or + (1 - g_gate) * f_iso


# ---------------- 方法表 ----------------
METHODS = {}


def add(name, fam, fn):
    METHODS[name] = (fam, fn)


add("均值 3×3", "S", lambda x: mean_f(x, 3))
add("均值 5×5", "S", lambda x: mean_f(x, 5))
add("高斯 σ=1", "S", lambda x: gaussian_filter(x, 1))
add("高斯 σ=2", "S", lambda x: gaussian_filter(x, 2))
add("高斯 σ=4", "S", lambda x: gaussian_filter(x, 4))
add("中值 3×3", "S", lambda x: median_filter(x, 3))
add("中值 5×5", "S", lambda x: median_filter(x, 5))
add("中值 11×11（复刻老师）", "S", lambda x: median_filter(x, 11))
add("Wiener 7×7", "S", lambda x: wiener(x, mysize=7))
add("双边 σc25 σs3", "S", lambda x: bilateral(x, 25, 3))
add("NLM 直接", "S", lambda x: nlm(x, 70))
add("TV 全变差 w=.12", "S", lambda x: tv(x, 0.12))
add("Perona-Malik", "S", lambda x: pm_diffusion(x, 10, 20.0))
add("小波 BayesShrink", "S", lambda x: wavelet(x))
add("导向滤波 r4 eps.01", "S", lambda x: guided_filter(x, x, 4, 1e-2))

# 组合（串接）
add("中值3 → 高斯4", "C", lambda x: gaussian_filter(median_filter(x, 3), 4))
add("中值3 → 均值3", "C", lambda x: uniform_filter(median_filter(x, 3), 3))
add("中值5 → 高斯2", "C", lambda x: gaussian_filter(median_filter(x, 5), 2))
add("高斯2 → 中值5", "C", lambda x: median_filter(gaussian_filter(x, 2), 5))
add("中值3 → 双边", "C", lambda x: bilateral(median_filter(x, 3), 30, 2))
add("中值3 → NLM", "C", lambda x: nlm(median_filter(x, 3), 50))
add("中值3 → 小波", "C", lambda x: wavelet(median_filter(x, 3)))

# 本链路
add("① 掩膜中值3", "O", lambda x: pf)
add("① → 高斯σ4", "O", lambda x: gaussian_filter(pf, 4))
add("①②③ 门控 L=4", "O", lambda x: chain_out(4.0))
add("①②③ 门控 L=6", "O", lambda x: chain_out(6.0))
add("①②③ 门控 L=8", "O", lambda x: chain_out(8.0))
add("① → NLM h50", "O", lambda x: nlm(pf, 50))

# ---------------- 跑 ----------------
rows, outs = [], {}
t_all = time.time()
for name, (fam, fn) in METHODS.items():
    t0 = time.time()
    try:
        out = fn(img)
    except Exception as e:                                  # 单个方法失败不影响全局
        print(f"  !! {name} 失败: {type(e).__name__}: {e}")
        continue
    dt = time.time() - t0
    outs[name] = out
    b = bandpass(out, 0.055, 0.125)
    rows.append(dict(name=name, fam=fam, sec=round(dt, 2),
                     sigma_white=round(noise_sigma_white(out), 2),
                     noise_bg=round(float(b[bgmask].std()), 2),
                     detail_fg=round(float(b[fgmask].std()), 2),
                     plateau=round(plateau_fraction(out), 4)))
print(f"共 {len(rows)} 个方法，总耗时 {time.time()-t_all:.1f}s")
print(f"{'方法':<24s}{'族':>3s}{'σ白':>7s}{'背景伪纹理':>10s}{'条纹细节':>9s}{'plateau':>9s}{'秒':>6s}")
for r in sorted(rows, key=lambda r: (-r["detail_fg"], r["noise_bg"])):
    print(f"{r['name']:<24s}{r['fam']:>3s}{r['sigma_white']:7.2f}{r['noise_bg']:10.2f}"
          f"{r['detail_fg']:9.2f}{r['plateau']:9.4f}{r['sec']:6.2f}")

# ---------------- 固定显示窗口 ----------------
v = np.percentile(pf, [2, 98])
VAL = (float(v[0]), float(v[1]))


def grid(names, title, outfile, ncol=4, fs=10, region=sl):
    n = len(names)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.25 * ncol, 3.55 * nrow), squeeze=False)
    for k, ax in enumerate(axs.ravel()):
        if k >= n:
            ax.axis("off"); continue
        lab, im = names[k]
        ax.imshow(np.clip(im[region], *VAL), cmap="gray", interpolation="nearest",
                  vmin=VAL[0], vmax=VAL[1])
        ax.set_title(lab, fontsize=fs)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(outfile, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print("saved", outfile)


# 1) 单个算子
s_names = [("输入（原始）", img)] + [(k, outs[k]) for k, (f, _) in METHODS.items() if f == "S"]
grid(s_names, f"01.bmp 560px 细节区 —— 单个经典算子（同一显示窗口 {VAL[0]:.0f}–{VAL[1]:.0f}，未拉伸）",
     os.path.join(OUTD, "all_single_01.png"), ncol=4)

# 2) 组合 + 本链路
c_names = [(k, outs[k]) for k, (f, _) in METHODS.items() if f == "C"] + \
          [("输入（原始）", img)] + [(k, outs[k]) for k, (f, _) in METHODS.items() if f == "O"]
grid(c_names, f"01.bmp 560px 细节区 —— 组合串接 vs 本链路（同一显示窗口 {VAL[0]:.0f}–{VAL[1]:.0f}）",
     os.path.join(OUTD, "all_combo_01.png"), ncol=4)

# 3) 原生分辨率短名单
short = ["输入（原始）", "中值 5×5", "中值 11×11（复刻老师）", "中值3 → 高斯4",
         "① → 高斯σ4", "①②③ 门控 L=6", "① → NLM h50", "NLM 直接"]
fig, axs = plt.subplots(1, len(short), figsize=(3.15 * len(short), 3.5))
vv = np.percentile(pf[crop()], [5, 95])
for ax, lab in zip(axs, short):
    im = img if lab.startswith("输入") else outs[lab]
    ax.imshow(np.clip(im[crop()], *vv), cmap="gray", interpolation="nearest",
              vmin=vv[0], vmax=vv[1])
    ax.set_title(lab, fontsize=9)
    ax.axis("off")
fig.suptitle(f"01.bmp 原生分辨率 220×220（p5–p95={vv[0]:.0f}–{vv[1]:.0f}，未缩放）", fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "all_zoom_01.png")
fig.savefig(outp, dpi=112, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

with open(os.path.join(OUTD, "all_methods_01.json"), "w", encoding="utf-8") as f:
    json.dump({"image": NAME, "window": [CY, CX, HALF], "rows": rows},
              f, ensure_ascii=False, indent=2)
print("saved all_methods_01.json")
