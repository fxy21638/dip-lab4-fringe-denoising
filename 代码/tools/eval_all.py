# -*- coding: utf-8 -*-
"""三条评价线 + 展示图 + 配对对标。

T0 无参考（指标表，由 run_traditional.py 产出）
T1 8 组配对对标（含 stretch：参考相比输入被拉伸了多少倍）
T2 与老师结果的结构/伪影比较
所有指标只在**主输出**（结果/{method}/*.bmp，零拉伸）上算；
展示图另存 结果/展示图/{tag}_{name}_{who}_display.png，各图按自身 p2/p98 映射。
"""
import sys, os, csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

from PIL import Image
from common.io_preprocess import read_bmp
from common.metrics import nr_report, bandpass_ncc, bandpass, modulation_visibility

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUT = os.path.join(ROOT, "结果")
IDEAL_DIR = os.path.join(BASE, "理想去噪效果")
TASK_DIR = os.path.join(BASE, "待处理图像")
METHODS = ("median", "wavelet", "sct", "wff")

PAIRS = [(IDEAL_DIR, "00", "ideal"), (IDEAL_DIR, "01", "ideal"), (IDEAL_DIR, "02", "ideal"),
         (IDEAL_DIR, "03", "ideal"), (IDEAL_DIR, "04", "ideal"), (IDEAL_DIR, "05", "ideal"),
         (TASK_DIR, "01", "task"), (TASK_DIR, "3", "task")]


def our_result(tag, name, method="wff"):
    return os.path.join(OUT, method, f"{tag}_{name}_{method}.bmp")


def fringe_band_energy(img, lo=0.008, hi=0.12):
    """条纹带内的 RMS 能量，用来量化"参考被拉伸了多少倍"。"""
    b = bandpass(img, lo, hi)
    return float(np.sqrt(np.mean(b ** 2)))


def to_display(a):
    """按自身 p2/p98 线性映射到 [0,255]（各图独立，不统一绝对幅度）。"""
    a = np.asarray(a, np.float64)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255)


def save_display(a, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(to_display(a).round().astype(np.uint8), mode="L").save(path)


# ---------------- T1: 8 组配对 ----------------
rows = []
for folder, name, tag in PAIRS:
    raw = read_bmp(os.path.join(folder, name + ".bmp"))
    ref = read_bmp(os.path.join(folder, name + "-1.bmp"))
    ours_p = our_result(tag, name, "wff")
    if not os.path.exists(ours_p):
        print(f"[skip] {tag}/{name}: 找不到 {ours_p}")
        continue
    ours = read_bmp(ours_p)
    r_raw, r_ref, r_ours = nr_report(raw), nr_report(ref), nr_report(ours)
    e_raw, e_ref = fringe_band_energy(raw), fringe_band_energy(ref)
    rows.append({
        "scene": f"{tag}/{name}",
        "stretch": round(e_ref / max(e_raw, 1e-9), 3),
        "e_raw": round(e_raw, 3),
        "e_ref": round(e_ref, 3),
        "V_raw": r_raw["V"], "V_ref": r_ref["V"], "V_ours": r_ours["V"],
        "sw_raw": r_raw["sigma_white"], "sw_ref": r_ref["sigma_white"], "sw_ours": r_ours["sigma_white"],
        "art_ref": r_ref["artifact_density"], "art_ours": r_ours["artifact_density"],
        "ncc_ref": round(bandpass_ncc(raw, ref), 4),
        "ncc_ours": round(bandpass_ncc(raw, ours), 4),
    })

if rows:
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "配对对标.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'scene':12s}{'stretch':>8}{'sw_ref':>8}{'sw_ours':>9}{'art_ref':>9}{'art_ours':>9}"
          f"{'ncc_ref':>9}{'ncc_ours':>10}")
    for r in rows:
        print(f"{r['scene']:12s}{r['stretch']:8.3f}{r['sw_ref']:8.2f}{r['sw_ours']:9.2f}"
              f"{r['art_ref']:9.5f}{r['art_ours']:9.5f}{r['ncc_ref']:9.4f}{r['ncc_ours']:10.4f}")

    n_sw = sum(r["sw_ours"] <= r["sw_ref"] for r in rows)
    n_art = sum(r["art_ours"] < r["art_ref"] for r in rows)
    n_ncc = sum(r["ncc_ours"] >= r["ncc_ref"] for r in rows)
    print(f"\n判据1 σ白_ours ≤ σ白_ref : {n_sw}/{len(rows)}  (要求 8/8)")
    print(f"判据2 art_ours < art_ref : {n_art}/{len(rows)}  (要求 ≥6/8)")
    print(f"判据3 ncc(raw,ours) ≥ ncc(raw,ref) : {n_ncc}/{len(rows)}  (要求 ≥6/8)")
    print(f"stretch 范围 {min(r['stretch'] for r in rows):.2f}–{max(r['stretch'] for r in rows):.2f}，"
          f"中位 {np.median([r['stretch'] for r in rows]):.2f}")

# ---------------- 展示图 + 对比图 ----------------
DISP = os.path.join(OUT, "展示图")
os.makedirs(os.path.join(OUT, "对比图"), exist_ok=True)

ALL = [(IDEAL_DIR, n, "ideal") for n in ("00", "01", "02", "03", "04", "05")] + \
      [(TASK_DIR, n, "task") for n in ("01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12")]

CAPTION = ("各图均按自身 p2–p98 线性映射显示，未统一绝对幅度；参考图含强对比拉伸"
           "（条纹带能量约为输入的 3 倍），本方法输出保持真实调制幅度。")

for folder, name, tag in ALL:
    raw = read_bmp(os.path.join(folder, name + ".bmp"))
    panels = [("raw", raw)]
    ref_p = os.path.join(folder, name + "-1.bmp")
    if os.path.exists(ref_p):
        panels.append(("ref", read_bmp(ref_p)))
    for m in METHODS:
        p = os.path.join(OUT, m, f"{tag}_{name}_{m}.bmp")
        if os.path.exists(p):
            panels.append((m, read_bmp(p)))
    for who, im in panels:
        save_display(im, os.path.join(DISP, f"{tag}_{name}_{who}_display.png"))

    H, W = raw.shape
    cy, cx = int(H * 0.45), int(W * 0.5)
    h, w = 300, 300
    y0, x0 = max(0, cy - h // 2), max(0, cx - w // 2)
    fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 4.2))
    for ax, (who, im) in zip(np.atleast_1d(axs), panels):
        c = im[y0:y0 + min(h, H - y0), x0:x0 + min(w, W - x0)]
        ax.imshow(to_display(c), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        label = {"raw": "原始", "ref": "老师结果"}.get(who, who)
        ax.set_title(f"{label}\nV={modulation_visibility(im)[1]:.3f}", fontsize=9)
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.suptitle(f"{tag}/{name}   " + CAPTION, fontsize=7.5)
    fig.savefig(os.path.join(OUT, "对比图", f"{tag}_{name}_compare.png"), dpi=110)
    plt.close(fig)

print("展示图与对比图已写入 结果/展示图/ 与 结果/对比图/")

# ---------------- 方法汇总（11 张题目图的中位数） ----------------
tab = []
if os.path.exists(os.path.join(OUT, "指标表.csv")):
    with open(os.path.join(OUT, "指标表.csv"), encoding="utf-8-sig") as fh:
        all_rows = list(csv.DictReader(fh))
    task_rows = [r for r in all_rows if r["tag"] == "task"]
    print(f"\n{'method':8s}{'σ白 中位':>10}{'V 中位':>10}{'art 中位':>11}{'σ_flat 中位':>13}{'耗时 中位':>11}")
    for m in ("input",) + METHODS:
        sub = [r for r in task_rows if r["method"] == m]
        if not sub:
            continue
        sw = np.median([float(r["sigma_white"]) for r in sub])
        vv = np.median([float(r["V"]) for r in sub])
        ad = np.median([float(r["artifact_density"]) for r in sub])
        sf = np.median([float(r["sigma_flat"]) for r in sub])
        ts = [float(r["time_s"]) for r in sub if r["time_s"]]
        tt = np.median(ts) if ts else float("nan")
        tab.append({"method": m, "sigma_white_med": round(sw, 2), "V_med": round(vv, 4),
                    "artifact_med": round(ad, 5), "sigma_flat_med": round(sf, 2),
                    "time_med_s": round(tt, 1) if ts else ""})
        print(f"{m:8s}{sw:10.2f}{vv:10.4f}{ad:11.5f}{sf:13.2f}{tt:11.1f}")
    with open(os.path.join(OUT, "方法汇总.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tab[0].keys()))
        w.writeheader()
        w.writerows(tab)
    print("wrote 结果/方法汇总.csv")
