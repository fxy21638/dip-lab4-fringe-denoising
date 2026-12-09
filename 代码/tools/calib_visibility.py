# -*- coding: utf-8 -*-
"""Task 2 校准：在 6 张对照图上扫 modulation_visibility 的 sigma，找与预分析表最吻合的值。"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.io_preprocess import read_bmp
from common.metrics import modulation_visibility

BASE = os.path.join(os.path.dirname(__file__), "..", "..",
                    "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
REF = {("待处理图像", "01.bmp"): (73.0, 0.223), ("待处理图像", "3.bmp"): (79.2, 0.224),
       ("待处理图像", "5.bmp"): (79.6, 0.422), ("待处理图像", "9.bmp"): (23.1, 0.488),
       ("待处理图像", "01-1.bmp"): (5.3, 0.730), ("待处理图像", "3-1.bmp"): (7.3, 0.946)}

for sig in (2, 3, 4, 5, 6, 8):
    errs = []
    out = []
    for (folder, name), (_, v_ref) in REF.items():
        _, V = modulation_visibility(read_bmp(os.path.join(BASE, folder, name)), sigma=sig)
        out.append(f"{name}={V:.3f}(ref {v_ref:.3f})")
        errs.append(abs(V - v_ref) / v_ref)
    print(f"sigma={sig}: mean|err|={sum(errs)/len(errs)*100:5.1f}%  max={max(errs)*100:5.1f}%  " + "  ".join(out))
