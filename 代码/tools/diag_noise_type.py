# -*- coding: utf-8 -*-
"""噪声类型诊断：到底是"加性高斯 + 0端截断"，还是真有椒盐（冲激）噪声。

判据：
1) 端点像素占比 —— 0 与 255 各占多少；
2) 端点像素的空间聚集性 —— 真截断=大片连通；冲激=孤立点（邻域中值远大于它）；
3) 残差峭度 —— 高斯≈3；冲激噪声会拉到 10 以上；
4) 与合成高斯+截断模型对照（同一 σ、同一截断比例）。
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)) + r"\代码")
from PIL import Image
from scipy.ndimage import median_filter, label, gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


def analyze(a, tag):
    n = a.size
    f0 = float((a == 0).mean())
    f255 = float((a == 255).mean())
    # 孤立端点：自身是端点，但 5×5 中值明显不是端点 → 冲激特征
    m5 = median_filter(a, size=5)
    iso0 = (a == 0) & (m5 > 40)
    iso255 = (a == 255) & (m5 < 215)
    # 端点连通块规模
    l0, n0 = label(a == 0)
    l255, n255 = label(a == 255)
    big0 = float(np.isnan(1) if n0 == 0 else (np.bincount(l0.ravel())[1:].max() / max((a == 0).sum(), 1)))
    # 带阻残差（去掉条纹与背景后的部分）的峭度
    r = a - gaussian_filter(a, 1.2)
    k = float(((r - r.mean()) ** 4).mean() / (r.std() ** 4 + 1e-12))
    print(f"{tag:12s} f0={f0*100:6.2f}%  f255={f255*100:6.2f}%  "
          f"iso0={iso0.mean()*100:6.2f}%  iso255={iso255.mean()*100:6.2f}%  "
          f"最大0块占0像素={big0*100:5.1f}%  kurt={k:5.2f}")
    return dict(f0=f0, f255=f255, iso0=float(iso0.mean()), iso255=float(iso255.mean()), kurt=k)


if __name__ == "__main__":
    for name in ("01", "2", "5", "9", "12"):
        analyze(load(os.path.join(BASE, "待处理图像", name + ".bmp")), "raw/" + name)
    for name in ("00", "01"):
        analyze(load(os.path.join(BASE, "理想去噪效果", name + ".bmp")), "rawideal/" + name)
        analyze(load(os.path.join(BASE, "理想去噪效果", name + "-1.bmp")), "ref/" + name)
    # 对照：合成高斯噪声 + 0 端截断（同 σ=73.6、截断比例 ~10%）
    rng = np.random.default_rng(3)
    H, W = 300, 300
    yy, xx = np.mgrid[0:H, 0:W]
    clean = 128 + 110 * np.cos(2 * np.pi * (np.hypot(yy - 150, xx - 150) / 40.0)) ** 2
    g = clean + rng.normal(0, 73.6, (H, W))
    analyze(np.clip(g, 0, 255), "synthetic-G")
