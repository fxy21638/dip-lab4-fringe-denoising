# -*- coding: utf-8 -*-
"""实验四：最小链路 ①②③，并预留可插拔的第 ④ 步。

链路
  ① masked_median 3×3        压掉满量程白噪声（σ 74 → 13.5），截断像素不参与中值
  ② 慢变背景 σ≥80 + 减背景    只取低频底座，回加重建时加回去
  ③ 方向各向异性平均          结构张量定方向，12 个零频高斯核加权（L=12, W=1）

设计约束（全部来自《重新开始-交接说明.md》，不要违反）
  * 背景 sigma 必须 ≥ 80 px。小于最大条纹周期会把条纹吸进背景（已验证失败）。
  * ③ 直接作用于残余 m，**不做** HST 归一化 cosφ=m/amp
    （已验证失败：无条纹区被放大成 ±1，方向滤波后成大理石漩涡）。
  * 中值、背景、方向滤波都只在 mask_median 之后的图上做。
  * 第 ④ 步（WFF 精修）的输入必须是 ③ 之后的图，且严格限制在高置信条纹区；
    背景区不做任何"编造"，直接回落到 ② 的 bg。

所有函数都接受 float 灰度图，返回 float；不做任何归一化/拉伸，
对比拉伸是显示层的事（老师结果里的强拉伸不在去噪评价之内）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, maximum_filter, minimum_filter
from scipy.signal import fftconvolve

from common.preprocess import clip_mask, masked_median
from common.metrics import noise_sigma_white, fringe_region_mask


# --------------------------------------------------------------------------
# 基础算子
# --------------------------------------------------------------------------
def oriented_avg(x: np.ndarray, theta: np.ndarray, n_ang: int = 12,
                 sig_long: float = 12.0, sig_short: float = 1.0,
                 power: float = 4.0) -> np.ndarray:
    """按方向场 theta 做各向异性高斯平均（零频，无调制 → 不会振荡出蠕虫）。

    theta : 局部条纹走向（弧度，mod π）
    """
    R = int(np.ceil(3 * sig_long))
    ax = np.arange(-R, R + 1, dtype=float)
    Y, X = np.meshgrid(ax, ax, indexing="ij")
    acc = np.zeros_like(x, dtype=float)
    wsum = np.zeros_like(x, dtype=float)
    for k in range(n_ang):
        th = np.pi * k / n_ang
        c, s = np.cos(th), np.sin(th)
        u = X * c + Y * s          # 沿条纹
        v = -X * s + Y * c         # 跨条纹
        ker = np.exp(-0.5 * (u ** 2 / sig_long ** 2 + v ** 2 / sig_short ** 2))
        ker /= ker.sum()
        resp = fftconvolve(x, ker, mode="same")
        w = (0.5 * (1.0 + np.cos(2.0 * (theta - th)))) ** power
        acc += w * resp
        wsum += w
    return acc / (wsum + 1e-12)


def structure_orientation(x: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """结构张量主方向。返回条纹走向 θ（mod π）。"""
    return structure_tensor_info(x, sigma)[0]


def structure_tensor_info(x: np.ndarray, sigma: float = 6.0):
    """结构张量：返回 (条纹走向 θ, 相干度 C)。

    C = sqrt((Jxx-Jyy)² + 4Jxy²)/(Jxx+Jyy) ∈ [0,1]
      C→1 方向性强的条纹；C→0 各向同性（纯噪声/无结构）。
    这比 amp 更可靠：amp 会被残余噪声整体抬高（见交接说明 三.5 的失败原因），
    相干度对噪声近似无偏（两个特征值被同样抬高，比值不掉）。
    """
    xs = gaussian_filter(x, sigma)
    gy, gx = np.gradient(xs)
    Jxx = gaussian_filter(gx * gx, sigma * 2)
    Jyy = gaussian_filter(gy * gy, sigma * 2)
    Jxy = gaussian_filter(gx * gy, sigma * 2)
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy ** 2) / (Jxx + Jyy + 1e-12)
    return theta, np.clip(coh, 0.0, 1.0)


def smoothstep(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - a) / max(b - a, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)



# --------------------------------------------------------------------------
# 链路
# --------------------------------------------------------------------------
@dataclass
class Params:
    med_k: int = 3
    bg_sigma: float = 80.0
    theta_sigma: float = 6.0
    n_ang: int = 12
    sig_long: float = 12.0
    sig_short: float = 1.0
    power: float = 4.0
    # 第 ④ 步留空：extras 里按组件名插函数 f(stage, params) -> stage
    extras: tuple = field(default_factory=tuple)


def stage1_median(img: np.ndarray, p: Params):
    """① 掩膜中值 3×3。返回 (valid, pf)。"""
    valid = clip_mask(img, 1, 254)
    if valid.all():
        pf = median_filter(img.astype(np.float64), size=p.med_k)
    else:
        pf = masked_median(img, valid, p.med_k)
    return valid, pf


def stage2_background(pf: np.ndarray, p: Params):
    """② 慢变背景 + 减背景。返回 (bg, m)。"""
    bg = gaussian_filter(pf, p.bg_sigma)
    return bg, pf - bg


def stage3_oriented(m: np.ndarray, p: Params):
    """③ 方向各向异性平均（直接作用于残余 m，不做 HST 归一化）。"""
    th = structure_orientation(m, p.theta_sigma)
    return oriented_avg(m, th, p.n_ang, p.sig_long, p.sig_short, p.power)


def run_chain(img: np.ndarray, p: Params | None = None) -> dict:
    """跑 ①②③，返回全部中间量，便于画分步图和做 A/B。"""
    p = p or Params()
    img = np.asarray(img, dtype=np.float64)
    valid, pf = stage1_median(img, p)                 # ①
    bg, m = stage2_background(pf, p)                  # ②
    f = stage3_oriented(m, p)                         # ③
    out = bg + f
    stages = {"input": img, "valid": valid, "pf": pf, "bg": bg,
              "m": m, "f": f, "out": out}
    for extra in p.extras:
        stages = extra(stages, p)
    return stages


# --------------------------------------------------------------------------
# 评价指标（辅助看图，不单独作为结论）
# --------------------------------------------------------------------------
def plateau_fraction(img: np.ndarray, win: int = 5, tol: float = 2.0) -> float:
    """条纹区内 5×5 邻域极差 ≤ tol 的像素占比。削成平台时升高。"""
    a = np.asarray(img, dtype=np.float64)
    r = maximum_filter(a, size=win) - minimum_filter(a, size=win)
    m = fringe_region_mask(a)
    n = int(m.sum())
    return float(((r <= tol) & m).sum() / n) if n else float("nan")


def fine_band_energy(img: np.ndarray, lo: float = 0.055, hi: float = 0.125) -> float:
    """条纹区内短周期（8–18 px）分量能量 → 核心细环是否被磨平。

    只作参考：它会随噪声一起升高，所以必须和 σ白 一起看。
    """
    from common.metrics import bandpass
    a = np.asarray(img, dtype=np.float64)
    b = bandpass(a, lo, hi)
    m = fringe_region_mask(a)
    return float(b[m].std()) if m.sum() > 100 else float("nan")


def stage_report(name: str, img: np.ndarray) -> dict:
    return {"stage": name,
            "sigma_white": round(noise_sigma_white(img), 2),
            "plateau": round(plateau_fraction(img), 4),
            "fine": round(fine_band_energy(img), 2)}
