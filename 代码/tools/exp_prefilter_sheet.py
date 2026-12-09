# -*- coding: utf-8 -*-
"""预滤波可视化：真实图上把每种基础滤波都跑出来，拼成大图给人眼判断。

为什么必须看图：σ、PSNR 这类数字对"噪声去掉了没有"不敏感（模糊也能把 σ 压得很低），
对"条纹还在不在、有没有方向性涂抹/方块/相位偏移"更是完全看不出来。
"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, gaussian_filter, median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUT = os.path.join(ROOT, "结果", "对比图")


def load(n, folder="待处理图像"):
    return np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)


FILTERS = {
    "原始": lambda a: a,
    "均值3": lambda a: uniform_filter(a, 3),
    "均值5": lambda a: uniform_filter(a, 5),
    "高斯σ1": lambda a: gaussian_filter(a, 1.0),
    "高斯σ1.5": lambda a: gaussian_filter(a, 1.5),
    "高斯σ2": lambda a: gaussian_filter(a, 2.0),
    "中值3": lambda a: median_filter(a, 3),
    "中值5": lambda a: median_filter(a, 5),
    "中值3+高斯1": lambda a: gaussian_filter(median_filter(a, 3), 1.0),
    "沿行滑动均值5": lambda a: np.apply_along_axis(lambda r: uniform_filter(r, 5), 1, a),
    "均值5两次": lambda a: uniform_filter(uniform_filter(a, 5), 5),
    "中值5+高斯1.5": lambda a: gaussian_filter(median_filter(a, 5), 1.5),
}


def disp(a, lo, hi):
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255)


def sheet(name, folder, y0, x0, size, lo, hi):
    a = load(name, folder)[y0:y0 + size, x0:x0 + size]
    items = list(FILTERS.items())
    ncol, nrow = 4, 3
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.7 * nrow))
    for ax, (fn_name, fn) in zip(axs.ravel(), items):
        b = fn(a)
        ax.imshow(disp(b, lo, hi), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        sd = b.std()
        ax.set_title(f"{fn_name}\nstd={sd:.1f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name} 局部 {size}×{size}，统一窗宽 [{lo},{hi}] 显示（不做逐图拉伸）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(OUT, f"prefilter_{name}.png")
    fig.savefig(p, dpi=115)
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    # 01：白噪声类型；9：有色噪声类型。统一 lopass 显示范围，便于比较"谁被抹掉了"
    sheet("01", "待处理图像", 300, 700, 320, 10, 200)
    sheet("9", "待处理图像", 300, 700, 320, 10, 200)
