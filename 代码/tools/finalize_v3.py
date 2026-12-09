# -*- coding: utf-8 -*-
"""v3 收尾：相干性引导后处理 + USM，全量 17 张。

输出
  结果_v2/wff_post/{tag}_{name}_wff.bmp        后处理后主输出（零拉伸、指标口径）
  结果_v2/wff_post_usm/{tag}_{name}_wff.bmp    后处理 + USM(k=0.6,r=1.0) 展示用
  结果_v2/展示图/{tag}_{name}_display.png      各图按自身 p2-p98 映射
  结果_v2/指标表_v3.csv
"""
import csv
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
sys.path.insert(0, os.path.join(ROOT, "代码", "tools"))

from common.metrics import (noise_sigma_white, modulation_visibility,  # noqa: E402
                           artifact_density, bandpass_ncc)
from post_coherent import coherent_post  # noqa: E402

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
TASK_NAMES = ["01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12"]
IDEAL_NAMES = ["00", "01", "02", "03", "04", "05"]

SA, SI, CLO, CHI = 10.0, 8.0, 0.45, 0.85
USM_K, USM_R = 0.6, 1.0

for sub in ("wff_post", "wff_post_usm", "展示图"):
    os.makedirs(os.path.join(ROOT, "结果_v2", sub), exist_ok=True)


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def save_bmp(a, path):
    Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8), "L").save(path)


def save_disp(a, path):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    b = np.clip((a - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255)
    Image.fromarray(np.round(b).astype(np.uint8), "L").save(path)


def usm(img, k=USM_K, r=USM_R):
    return img + k * (img - gaussian_filter(img, r, mode="reflect"))


rows = []
for tag, names in (("task", TASK_NAMES), ("ideal", IDEAL_NAMES)):
    src_dir = "待处理图像" if tag == "task" else "理想去噪效果"
    for name in names:
        t0 = time.time()
        v2 = load(os.path.join(ROOT, "结果_v2", "wff", f"{tag}_{name}_wff.bmp"))
        raw = load(os.path.join(BASE, src_dir, f"{name}.bmp"))
        post, coh, th = coherent_post(v2, sigma_along=SA, sigma_iso=SI,
                                      coh_lo=CLO, coh_hi=CHI)
        us = usm(post)
        save_bmp(post, os.path.join(ROOT, "结果_v2", "wff_post", f"{tag}_{name}_wff.bmp"))
        save_bmp(us, os.path.join(ROOT, "结果_v2", "wff_post_usm", f"{tag}_{name}_wff.bmp"))
        save_disp(post, os.path.join(ROOT, "结果_v2", "展示图", f"{tag}_{name}_display.png"))
        dt = time.time() - t0
        rows.append(dict(
            file=name, tag=tag,
            sigma_white=noise_sigma_white(post),
            V=modulation_visibility(post)[1],
            artifact=artifact_density(post),
            sigma_white_usm=noise_sigma_white(us),
            V_usm=modulation_visibility(us)[1],
            artifact_usm=artifact_density(us),
            ncc_raw=bandpass_ncc(raw, post),
            time_s=round(dt, 1),
        ))
        print("%-6s %-4s σ白 %+.2f->%+.2f  V %.3f->%.3f  art %.5f->%.5f  ncc_raw %.3f  %.1fs"
              % (tag, name, noise_sigma_white(v2), rows[-1]["sigma_white"],
                 modulation_visibility(v2)[1], rows[-1]["V"],
                 artifact_density(v2), rows[-1]["artifact"], rows[-1]["ncc_raw"], dt))

p_csv = os.path.join(ROOT, "结果_v2", "指标表_v3.csv")
with open(p_csv, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", p_csv)
