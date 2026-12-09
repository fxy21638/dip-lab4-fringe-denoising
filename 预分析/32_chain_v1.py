# -*- coding: utf-8 -*-
"""Step 32: 最小链路 ①②③ 在 01 / 5 / 9 上的并排图与分步指标。

产出（结果/对比图/）
  chain_v1_<name>.png    2×3 分步图：输入 / ① / ③  +  背景 / 残余 / 高斯基线
  chain_v1_zoom.png      三张图的原生分辨率细节区（输入 / ① / ③ / 高斯σ4）
  chain_v1_teacher_01.png  01 与老师结果 01-1 的同尺度对比
  chain_v1_metrics.json  分步指标

显示约定
  * 每个面板的显示窗口写在副标题里；同一行内"电平类"面板用同一窗口，
    这样亮度/对比度的差别是真实的，不是各自拉伸出来的。
  * 不做任何对比拉伸后再存盘：存盘图就是链路输出本身。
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

from common.io_preprocess import read_bmp
from common.metrics import bandpass, fringe_region_mask, noise_sigma_white
from pipeline import Params, run_chain, oriented_avg, structure_orientation
from pipeline import stage_report

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
OUTD = os.path.join(ROOT, "结果", "对比图")
os.makedirs(OUTD, exist_ok=True)

NAMES = ("01", "5", "9")
P = Params(bg_sigma=80.0, sig_long=12.0, sig_short=1.0)


# ---------------- 显示辅助 ----------------
def win(im, lo=2, hi=98):
    a, b = np.percentile(np.asarray(im, float), [lo, hi])
    if b - a < 1e-6:
        b = a + 1.0
    return a, b


def show(ax, im, title, vlim=None, note=None):
    a, b = win(im) if vlim is None else vlim
    ax.imshow(np.clip(im, a, b), cmap="gray", interpolation="nearest",
              vmin=a, vmax=b)
    ax.set_title(f"{title}\n[{a:.0f},{b:.0f}]", fontsize=9)
    ax.axis("off")


def densest_window(pf, half):
    """在条纹区里找"短周期条纹能量最集中"的窗口中心（数据驱动，避免拍脑袋选点）。"""
    H, W = pf.shape
    e = bandpass(pf, 0.05, 0.125) ** 2
    e = uniform_filter(e, 48)
    f = fringe_region_mask(pf).astype(float)
    f = uniform_filter(f, 48)
    score = e * (f > 0.5)
    # 去掉靠边的 1/6，避免截断边界伪影主导
    m = half + 24
    score[:m, :] = -1; score[-m:, :] = -1
    score[:, :m] = -1; score[:, -m:] = -1
    y, x = np.unravel_index(np.argmax(score), score.shape)
    y = int(np.clip(y, m, H - m)); x = int(np.clip(x, m, W - m))
    return y, x


# ---------------- 主循环 ----------------
records = []
CACHE = {}
for name in NAMES:
    full = read_bmp(os.path.join(BASE, name + ".bmp"))
    H, W = full.shape
    st = run_chain(full, P)
    CACHE[name] = st
    print(f"\n[{name}.bmp] {H}x{W}  截断无效像素 {100*(1-st['valid'].mean()):.1f}%")

    rep = []
    for key, lab in (("input", "输入"), ("pf", "① 掩膜中值3"),
                     ("bg", "② 背景bg"), ("m", "② 残余m"), ("out", "③ ①②③输出")):
        r = stage_report(lab, st[key])
        rep.append(r)
    # 基线：① 之后直接高斯 σ=4（各向同性）
    base = gaussian_filter(st["pf"], 4)
    st["base_g4"] = base
    rep.append(stage_report("基线 ①+高斯σ4", base))
    for r in rep:
        print(f"  {r['stage']:<16s} σ白={r['sigma_white']:7.2f}  "
              f"plateau={r['plateau']:.4f}  fine={r['fine']:6.2f}")
    records.append({"image": name, "shape": [H, W],
                    "clip_frac": round(float(1 - st["valid"].mean()), 4),
                    "stages": rep})

    # ---- 2×3 分步图（560 px 细节区，数据驱动选点） ----
    half = 280
    cy, cx = densest_window(st["pf"], half)
    sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    vmain = win(st["input"][sl])
    fig = plt.figure(figsize=(15.5, 10.6))
    gs = fig.add_gridspec(2, 3, hspace=0.10, wspace=0.04)
    show(fig.add_subplot(gs[0, 0]), st["input"][sl], "输入（原始）", vmain)
    show(fig.add_subplot(gs[0, 1]), st["pf"][sl], "① 掩膜中值 3×3", vmain)
    show(fig.add_subplot(gs[0, 2]), st["out"][sl], "③ 本方法：①②③", vmain)
    show(fig.add_subplot(gs[1, 0]), st["bg"][sl], "② 慢变背景 σ=80")
    show(fig.add_subplot(gs[1, 1]), st["m"][sl], "② 残余 m = ① − 背景")
    show(fig.add_subplot(gs[1, 2]), base[sl], "各向同性基线 ①+高斯σ4", vmain)
    fig.suptitle(f"{name}.bmp  最小链路 ①②③ 分步（{560}px 细节区，中心 y={cy}, x={cx}；"
                 f"上排三图同一显示窗口）", fontsize=13)
    outp = os.path.join(OUTD, f"chain_v1_{name}.png")
    fig.savefig(outp, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print("  saved", outp)

# ---------------- 原生分辨率细节带：三张图 × 4 列 ----------------
fig, axs = plt.subplots(len(NAMES), 4, figsize=(13.6, 3.55 * len(NAMES)), squeeze=False)
for i, name in enumerate(NAMES):
    st = CACHE[name]
    base = st["base_g4"]
    half = 120
    cy, cx = densest_window(st["pf"], 280)
    sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    v = win(st["input"][sl], 5, 95)
    for j, (lab, im) in enumerate((("输入", st["input"]), ("① 掩膜中值3", st["pf"]),
                                   ("③ ①②③", st["out"]), ("基线 高斯σ4", base))):
        ax = axs[i, j]
        ax.imshow(np.clip(im[sl], *v), cmap="gray", interpolation="nearest", vmin=v[0], vmax=v[1])
        ax.set_title(f"{name}.bmp {lab}" if j == 0 else lab, fontsize=9)
        ax.axis("off")
fig.suptitle("原生分辨率细节（240×240，未缩放；每行同一显示窗口 p5–p95）", fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "chain_v1_zoom.png")
fig.savefig(outp, dpi=115, bbox_inches="tight")
plt.close(fig)
print("\nsaved", outp)

# ---------------- 01 与老师结果同尺度对比 ----------------
name = "01"
st = CACHE[name]
base = st["base_g4"]
tpath = os.path.join(BASE, "01-1.bmp")
teach = read_bmp(tpath) if os.path.exists(tpath) else None
half = 200
cy, cx = densest_window(st["pf"], half)
sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
panels = [("输入", st["input"]), ("① 掩膜中值3", st["pf"]),
          ("③ 本方法 ①②③", st["out"]), ("①+高斯σ4", base),
          ("中值 11×11（复刻老师）", median_filter(st["input"], 11))]
if teach is not None:
    panels.append(("老师 01-1（各自窗口）", teach))
fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 4.1))
v = win(st["input"][sl])
for ax, (lab, im) in zip(np.atleast_1d(axs), panels):
    if lab.startswith("老师"):
        show(ax, im[sl], lab)
    else:
        show(ax, im[sl], lab, v)
fig.suptitle("01.bmp 与老师结果 01-1 同尺度对比（400px 细节区；老师结果含强对比拉伸，故单独窗口）",
             fontsize=12)
fig.tight_layout()
outp = os.path.join(OUTD, "chain_v1_teacher_01.png")
fig.savefig(outp, dpi=115, bbox_inches="tight")
plt.close(fig)
print("saved", outp)

with open(os.path.join(OUTD, "chain_v1_metrics.json"), "w", encoding="utf-8") as f:
    json.dump({"params": P.__dict__ | {"extras": []}, "records": records},
              f, ensure_ascii=False, indent=2)
print("saved chain_v1_metrics.json")
