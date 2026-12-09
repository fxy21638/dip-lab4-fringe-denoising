# -*- coding: utf-8 -*-
"""合成干涉条纹：已知真值，用于参数调优与客观 PSNR 评价。

相位模型取双涡旋（与真实数据同族），并复现实测噪声统计：
  - 加性均匀白噪声 U(0,255)（实测峰度 1.78 ≈ 均匀分布 1.8）
  - 8bit 截断（实测 5–21% 像素落在 0）
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter

PERIOD_SCALE = 2.6   # 由 check_period.py 标定（经验式子的实际周期/目标周期，两轮迭代收敛）


def vortex_phase(H: int, W: int, centers) -> np.ndarray:
    """双（多）涡旋相位：φ = Σ charge_i * atan2(y-y_i, x-x_i) + 二次项。

    二次项让条纹间距随半径变化（真实数据就是核心密、外围疏）。
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    phi = np.zeros((H, W), np.float64)
    for (cy, cx, charge) in centers:
        phi += charge * np.arctan2(yy - cy, xx - cx)
    # 径向二次项：控制周期
    cy0 = np.mean([c[0] for c in centers])
    cx0 = np.mean([c[1] for c in centers])
    r2 = (yy - cy0) ** 2 + (xx - cx0) ** 2
    phi += r2 / (2.0 * max(H, W) ** 2) * 8.0 * np.pi
    return phi


def make_pair(H: int = 512, W: int = 512, *, period_px: float = 30.0,
              noise: str = "uniform", amp_range=(60, 110),
              seed: int = 0, mode: str = "vortex", clip_frac: float = 0.08):
    rng = np.random.default_rng(seed)

    if mode == "vortex":
        cy, cx = H * 0.45, W * 0.50
        d = W * 0.09
        centers = [(cy, cx - d, 1), (cy, cx + d, -1)]
        phi = vortex_phase(H, W, centers)
    elif mode == "rings":                       # 单心环（对应 9.bmp）
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        r = np.hypot(yy - H * 0.5, xx - W * 0.5)
        phi = r ** 2 / (2.0 * (max(H, W) ** 2)) * 16.0 * np.pi
    else:
        raise ValueError(mode)

    # 让条纹周期落在目标值附近。
    # 计划里的经验式子（... / (period_px * 12.0)）实测偏粗 2.9 倍
    # （check_period.py：target 12/20/30/45 → 实测 32.0/57.2/90.5/128.0 px），
    # 故乘上标定系数 PERIOD_SCALE，使实测周期 ≈ period_px（见验收日志 Task 3 Step 6）。
    phi = phi * (2.0 * np.pi * (H / 2.0) / (period_px * 12.0) * PERIOD_SCALE)

    # 幅度调制（中心亮、边缘暗）与背景（带低频斑块）
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r = np.hypot(yy - H * 0.5, xx - W * 0.5) / (0.5 * np.hypot(H, W))
    a = amp_range[0] + (amp_range[1] - amp_range[0]) * np.clip(1 - r ** 2, 0, 1)
    a = gaussian_filter(a, H / 40.0)
    b = 120.0 + 0.0 * a
    b = b + 10.0 * gaussian_filter(rng.normal(0, 1, (H, W)), H / 20.0)   # 低频斑块
    b = gaussian_filter(b, 4.0)

    clean_f = b + a * np.cos(phi)
    clean = np.clip(np.rint(clean_f), 0, 255).astype(np.uint8)

    if noise == "uniform":
        # 实测 01.bmp 的 σ 已等于满量程均匀噪声 (255/√12=73.6)，
        # 说明噪声完全淹没信号。故取 U(0,255) 并做零均值化后叠加。
        n = rng.uniform(0, 255, (H, W)) - 127.5
    elif noise == "gauss":
        n = rng.normal(0, 74, (H, W))
    elif noise == "none":
        n = np.zeros((H, W))
    else:
        raise ValueError(noise)

    noisy = np.clip(np.rint(clean_f + n), 0, 255).astype(np.uint8)

    meta = {"phi": phi, "a": a, "b": b, "clean_f": clean_f, "period_px": period_px}
    return clean, noisy, meta


def make_dataset(n: int = 30, H: int = 512, W: int = 512, seed0: int = 0) -> list:
    """生成 n 对，周期 / 模式 / 噪声水平都随机，覆盖真实数据的多样性。"""
    rng = np.random.default_rng(seed0)
    out = []
    for i in range(n):
        period = float(rng.choice([12, 16, 22, 30, 40]))
        noise = str(rng.choice(["uniform", "gauss"]))
        mode = str(rng.choice(["vortex", "rings"]))
        out.append(make_pair(H, W, period_px=period, noise=noise,
                             seed=int(seed0 * 1000 + i), mode=mode))
    return out
