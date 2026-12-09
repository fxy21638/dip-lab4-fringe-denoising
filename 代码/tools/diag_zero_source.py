# -*- coding: utf-8 -*-
"""确定性检验：孤立黑点到底是"椒盐冲激"还是"强噪声把暗端压到 0 后截断"。

判别依据：
- 截断模型：某像素变 0 的概率 ≈ Φ(-μ_local/σ)，随局部亮度 μ 升高而单调下降，
  且亮度相同时的概率在空间上无差别。
- 冲激模型：跳变概率与局部亮度**无关**（每点固定概率被替换成 0）。

做法：按 5×5 局部中值把像素分桶，统计每桶里 ==0 的比例，看曲线形状。
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)) + r"\代码")
from PIL import Image
from scipy.ndimage import median_filter
from scipy.stats import norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
RES = os.path.join(ROOT, "结果")


def load(p):
    return np.asarray(Image.open(p).convert("L"), np.float64)


BINS = [(0, 10), (10, 30), (30, 60), (60, 90), (90, 120), (120, 150), (150, 190), (190, 256)]


def profile(a, title):
    m = median_filter(a, size=5)
    print(f"\n{title}   (f0={float((a==0).mean())*100:.2f}%  f255={float((a==255).mean())*100:.2f}%)")
    print("  局部中值桶    像素占比     ==0 占比   Φ(-μ/73.6) 期望")
    for lo, hi in BINS:
        sel = (m >= lo) & (m < hi)
        if sel.sum() < 2000:
            continue
        frac = float((a[sel] == 0).mean())
        exp = float(norm.cdf(-(m[sel].mean()) / 73.6)) if m[sel].mean() > 0 else 0.0
        print(f"  {lo:3d}-{hi:3d}      {sel.mean()*100:6.2f}%      {frac*100:6.2f}%      {exp*100:7.2f}%")


if __name__ == "__main__":
    for name in ("01", "5", "9"):
        profile(load(os.path.join(BASE, "待处理图像", name + ".bmp")), f"raw/{name}")
    for name in ("01", "5", "9"):
        p = os.path.join(RES, "wff", f"task_{name}_wff.bmp")
        if os.path.exists(p):
            profile(load(p), f"wff/{name}")
    for name in ("01", "5", "9"):
        p = os.path.join(RES, "median", f"task_{name}_median.bmp")
        if os.path.exists(p):
            profile(load(p), f"median/{name}")
