# -*- coding: utf-8 -*-
"""Task 2 Step 5: 用真实图校验指标，打印与预分析 §3.1/§3.2 的对照。"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.io_preprocess import read_bmp, list_bmps
from common.metrics import nr_report

BASE = os.path.join(os.path.dirname(__file__), "..", "..",
                    "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")

print(f"{'file':10s} {'sigma_white':>12s} {'b':>8s} {'V':>8s} {'sigma_flat':>10s} {'enl_flat':>9s} {'art':>9s}")
for folder in ("待处理图像", "理想去噪效果"):
    print(f"--- {folder} ---")
    for f in list_bmps(os.path.join(BASE, folder)):
        r = nr_report(read_bmp(os.path.join(BASE, folder, f)))
        print(f"{f:10s} {r['sigma_white']:12.2f} {r['b']:8.2f} {r['V']:8.4f} "
              f"{r['sigma_flat']:10.2f} {r['enl_flat']:9.2f} {r['artifact_density']:9.5f}")
