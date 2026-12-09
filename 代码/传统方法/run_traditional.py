# -*- coding: utf-8 -*-
"""批量处理 17 张（11 张待处理 + 6 张理想文件夹里的原始图），四种方法各存一份，并输出指标表。

主输出一律**零拉伸**（保持真实幅度），所有指标都在主输出上算；展示版另由 eval_all.py 生成。
"""
import sys, os, time, csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from common.io_preprocess import read_bmp, write_bmp, list_bmps
from common.metrics import nr_report
from wff import wff_denoise
from median_baseline import median_denoise
from wavelet_denoise import swt_denoise
from sct import sct_dct_denoise

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")
BASE_IDEAL = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "理想去噪效果")
OUT = os.path.join(ROOT, "结果")
TARGETS = ["01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12"]

# Task 4 Step 5 扫描最优：sigma_factor=6, power=8, thresh=0（gain 12.75 dB, psnr_out 24.85）
WFF_KW = dict(periods=(12, 18, 26, 36, 50, 70), n_orient=8,
              sigma_factor=6.0, power=8.0, thresh=0.0)

METHODS = {
    "wff": lambda a: wff_denoise(a, bg_radius=61, **WFF_KW),
    "median": lambda a: median_denoise(a, 11),
    # SWT 的 σ 单次估计（最细层）+ 逐层 2^(j-1) 缩放，见 wavelet_denoise.py 注释
    "wavelet": lambda a: swt_denoise(a, "sym4", 4),
    # SCT 的分块 DCT 保留比例 0.03 是在合成数据上调出的（0.15 基本等于不滤波，见验收日志）
    "sct": lambda a: sct_dct_denoise(a, 16, 0.03),
}

rows = []


def _run_one(img, src_name, tag):
    out_rows = [{"file": src_name, "method": "input", "tag": tag, **nr_report(img)}]
    for mname, fn in METHODS.items():
        t0 = time.time()
        try:
            out = fn(img)
        except Exception as e:
            print(f"[FAIL] {src_name} / {mname}: {type(e).__name__}: {e}", flush=True)
            continue
        dt = time.time() - t0
        write_bmp(os.path.join(OUT, mname, f"{tag}_{src_name}_{mname}.bmp"), out)
        out_rows.append({"file": src_name, "method": mname, "tag": tag,
                         "time_s": round(dt, 2), **nr_report(out)})
        print(f"  {tag}/{src_name} {mname:8s} {dt:6.1f}s", flush=True)
    return out_rows


t_all = time.time()
for name in TARGETS:
    p = os.path.join(BASE, name + ".bmp")
    rows += _run_one(read_bmp(p), name, "task")

for name in ("00", "01", "02", "03", "04", "05"):
    p = os.path.join(BASE_IDEAL, name + ".bmp")
    rows += _run_one(read_bmp(p), name, "ideal")

keys = ["file", "tag", "method", "sigma_white", "b", "V", "sigma_flat", "enl_flat",
        "artifact_density", "std", "time_s"]
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "指标表.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print(f"wrote 结果/指标表.csv  rows={len(rows)}  total {time.time()-t_all:.0f}s", flush=True)
