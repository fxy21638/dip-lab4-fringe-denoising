# -*- coding: utf-8 -*-
"""补完 v2：缺的图补跑 → 统一加 USM(k=0.6,r=1.0) → 写 CSV。

USM 强度来自 代码/tools/calib_usm.py 的合成扫描（边缘比 0.74→0.8，PSNR −0.3 dB）。
主输出（未锐化）与增强版分开存放，避免指标口径混淆。
"""
import os, sys, csv, time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.io_preprocess import list_bmps, write_bmp
from common.metrics import nr_report
from 传统方法.wff import wff_filter, wff_denoise
from prefilter.auto_params import estimate_params, prefilter_for

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUTV2 = os.path.join(ROOT, "结果_v2")
PER = (12, 18, 26, 36, 50, 70)
K_USM, R_USM = 0.6, 1.0


def usm(img, k=K_USM, r=R_USM):
    return img + k * (img - gaussian_filter(img, r))


rows = []
for folder, tag in ((os.path.join(BASE, "待处理图像"), "task"),
                    (os.path.join(BASE, "理想去噪效果"), "ideal")):
    for fn in list_bmps(folder):
        p = os.path.join(folder, fn)
        name = os.path.splitext(os.path.basename(p))[0]
        if name.endswith("-1"):
            continue
        dst = os.path.join(OUTV2, "wff", f"{tag}_{name}_wff.bmp")
        os.makedirs(os.path.join(OUTV2, "wff_usm"), exist_ok=True)
        if os.path.exists(dst):
            out = np.asarray(Image.open(dst).convert("L"), np.float64)
            pr = None
            dt = 0.0
        else:
            a = np.asarray(Image.open(p).convert("L"), np.float64)
            t0 = time.time()
            pr = estimate_params(a, wff_filter, PER)
            out = wff_denoise(prefilter_for(pr["type"], a), bg_radius=61, periods=PER,
                              n_orient=8, sigma_factor=pr["sigma_factor"],
                              power=pr["power"], thresh=pr["thresh"])
            dt = time.time() - t0
            write_bmp(dst, out)
            print(f"  [补齐] {tag}/{name} {pr['type']} sf={pr['sigma_factor']:.0f} "
                  f"p={pr['power']:.0f} τ={pr['thresh']:.1f} {dt:.1f}s")
        sh = usm(out)
        write_bmp(os.path.join(OUTV2, "wff_usm", f"{tag}_{name}_wff.bmp"), sh)
        r0, r1 = nr_report(out), nr_report(sh)
        rows.append(dict(file=name, tag=tag,
                         sigma_white=round(r0["sigma_white"], 3),
                         V=round(r0["V"], 4),
                         artifact=round(r0["artifact_density"], 5),
                         sigma_white_usm=round(r1["sigma_white"], 3),
                         V_usm=round(r1["V"], 4),
                         artifact_usm=round(r1["artifact_density"], 5),
                         time_s=round(dt, 1)))

with open(os.path.join(OUTV2, "指标表_v2.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\n共 {len(rows)} 张，已写 结果_v2/指标表_v2.csv")
for r in rows:
    print(f"  {r['tag']}/{r['file']:4s} σ白 {r['sigma_white']:6.2f}→{r['sigma_white_usm']:6.2f}"
          f"  V {r['V']:.3f}→{r['V_usm']:.3f}  art {r['artifact']:.5f}→{r['artifact_usm']:.5f}")
