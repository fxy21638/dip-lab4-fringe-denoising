# -*- coding: utf-8 -*-
"""实验（不属于已提交的 Task 流程）：在 WFF 前加一步"截断点修复"，看能带来多少提升。

逻辑：截断点 = 值为 0/255 且 5×5 邻域中值远离端点（说明局部本应是中等亮度）的点，
用 5×5 中值替换。这是**信号模型驱动的修复**（截断不可逆，只能猜局部值），
不涉及任何在真实图上调参。
"""
import os, sys, time
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.io_preprocess import read_bmp
from common.metrics import nr_report
from 传统方法.wff import wff_denoise

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
WFF_KW = dict(periods=(12, 18, 26, 36, 50, 70), n_orient=8, sigma_factor=6.0, power=8.0, thresh=0.0)


def repair_clipped(a):
    m5 = median_filter(a, size=5)
    mask = ((a <= 0) & (m5 > 30)) | ((a >= 255) & (m5 < 225))
    b = a.copy()
    b[mask] = m5[mask]
    return b, mask


for name in ("01", "5", "9"):
    raw = read_bmp(os.path.join(BASE, "待处理图像", name + ".bmp"))
    rep, mask = repair_clipped(raw)
    print(f"\ntask/{name}: 修复 {mask.mean()*100:.2f}% 像素")
    for title, img in (("无修复", raw), ("先修复", rep)):
        t0 = time.time()
        out = wff_denoise(img, bg_radius=61, **WFF_KW)
        dt = time.time() - t0
        r = nr_report(out)
        print(f"  {title:6s} σ白={r['sigma_white']:6.3f}  V={r['V']:.4f}  "
              f"art={r['artifact_density']:.5f}  σ_flat={r['sigma_flat']:6.2f}  {dt:5.1f}s")
