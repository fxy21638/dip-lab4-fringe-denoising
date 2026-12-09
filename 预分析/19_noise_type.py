# -*- coding: utf-8 -*-
"""Step 19: 到底是"满量程均匀白噪声"还是"椒盐/脉冲噪声"？

观感不可靠：U(0,255) 均匀噪声在中灰背景上会产生大量接近 0 和 255 的孤立点，
看起来就像椒盐。必须用判别性测试区分。

三个判别量（在无条纹的背景区计算）
------------------------------------
1. **脉冲像素占比**：|I − median3(I)| > 60 且 8 邻域极差 < 40。
   - 脉冲/椒盐：邻域一致、中心离群 → 比例高
   - 均匀白噪声：邻域本身就散开（极差 ~200）→ 比例极低
2. **噪声分布峰度**：均匀 1.8 / 高斯 3.0 / 双峰脉冲 >> 3
3. **近零偏离占比**：|n| < 20 的像素比例
   - 均匀(±127)：约 15.7%
   - 高斯(σ74)：约 21%
   - 20% 脉冲 + 平滑底：可达 70%+
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
NOISY = os.path.join(BASE, "待处理图像")
IDEAL = os.path.join(BASE, "理想去噪效果")

def load(p):
    return np.asarray(Image.open(p).convert("L")).astype(np.float64)

def neigh_range_excl_center(a):
    """3x3 邻域（不含中心）的极差。"""
    H, W = a.shape
    mx = np.full((H, W), -np.inf)
    mn = np.full((H, W), np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.full((H, W), np.nan)
            ys = slice(max(0, dy), H + min(0, dy))
            yd = slice(max(0, -dy), H + min(0, -dy))
            xs = slice(max(0, dx), W + min(0, dx))
            xd = slice(max(0, -dx), W + min(0, -dx))
            sh[yd, xd] = a[ys, xs]
            mx = np.fmax(mx, sh)
            mn = np.fmin(mn, sh)
    return mx - mn

def analyse(a, name, tag):
    med3 = median_filter(a, size=3)
    nr = neigh_range_excl_center(a)
    dev = np.abs(a - med3)
    imp = (dev > 60) & (nr < 40)
    bg = a[20:340, 20:340]
    n = bg - gaussian_filter(bg, 15.0)
    kurt = float(np.mean(((n - n.mean()) / (n.std() + 1e-12)) ** 4))
    near0 = float(np.mean(np.abs(n) < 20))
    print(f"{tag:6s}{name:10s} 脉冲占比={100 * imp.mean():6.2f}%   "
          f"峰度={kurt:5.2f}   近零偏离={100 * near0:5.1f}%   "
          f"邻域极差中位数={np.nanmedian(nr):6.1f}")
    return {"tag": tag, "name": name, "impulse_pct": round(100 * imp.mean(), 3),
            "kurt": round(kurt, 2), "near0_pct": round(100 * near0, 2)}

print("=" * 100)
print("噪声类型判别（判据见文件头；参考值：均匀 峰度1.8/近零15.7%；高斯 峰度3.0/近零21%）")
print("=" * 100)
rows = []
for f in ["01", "2", "3", "5", "6", "7", "8", "9", "10", "11", "12", "01-1", "3-1"]:
    rows.append(analyse(load(os.path.join(NOISY, f + ".bmp")), f + ".bmp", "noisy"))
print()
for f in ["00", "01", "03", "00-1", "03-1"]:
    rows.append(analyse(load(os.path.join(IDEAL, f + ".bmp")), f + ".bmp", "ideal"))

print()
print("=" * 100)
print("对照：合成的纯均匀白噪声 / 纯椒盐噪声 / 高斯噪声")
print("=" * 100)
rng = np.random.default_rng(0)
H, W = 1200, 1920
base = np.full((H, W), 128.0)
syn = {
    "U(0,255)": base + rng.uniform(0, 255, (H, W)) - 127.5,
    "gauss σ74": base + rng.normal(0, 74, (H, W)),
    "S&P 10%": base.copy(),
}
m = rng.random((H, W))
syn["S&P 10%"][m < 0.05] = 0
syn["S&P 10%"][(m >= 0.05) & (m < 0.10)] = 255
for k, v in syn.items():
    analyse(np.clip(v, 0, 255), k, "synth")

import json
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "noise_type.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
