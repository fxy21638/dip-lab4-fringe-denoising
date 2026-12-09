# -*- coding: utf-8 -*-
"""逐图噪声幅度/白度：分窗差分散差，取最平稳的 5% 窗（避开条纹梯度）。

对每个 32×32 窗算 D1=E[(Δx)²]/2、D2=E[(Δx at lag2)²]/2：
  σ_win = sqrt(D1)；比值 D2/D1 ≈1 说明窗内残差是白的，>1 说明有平滑成分。
取 D1 最小的 5% 窗的 D1 中位数 → 该图的白噪声 σ 估计。
"""
import os
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NAMES = [("待处理图像", n) for n in ("01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12")] + \
        [("理想去噪效果", n) for n in ("00", "01", "02", "03", "04", "05", "01-1", "3-1")]
WIN, STEP = 32, 16

print(f"{'img':8s}{'σ_win':>8}{'D2/D1':>7}{'被截断像素%':>12}{'窗数':>6}")
for folder, n in NAMES:
    a = np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)
    H, W = a.shape
    recs = []
    for y in range(0, H - WIN + 1, STEP):
        for x in range(0, W - WIN + 1, STEP):
            b = a[y:y + WIN, x:x + WIN]
            if (b <= 0).mean() > 0.01:
                continue
            d1 = float(((b[:, 1:] - b[:, :-1]) ** 2).mean() / 2)
            d2 = float(((b[:, 2:] - b[:, :-2]) ** 2).mean() / 2)
            recs.append((d1, d2))
    if not recs:
        print(f"{n:8s} 无有效窗")
        continue
    recs.sort(key=lambda t: t[0])
    k = max(1, int(round(len(recs) * 0.05)))
    d1 = np.median([r[0] for r in recs[:k]])
    d2 = np.median([r[1] for r in recs[:k]])
    f0 = float((a <= 0).mean()) * 100
    print(f"{n:8s}{np.sqrt(d1):8.2f}{d2/d1:7.2f}{f0:11.2f}%{len(recs):6d}")
