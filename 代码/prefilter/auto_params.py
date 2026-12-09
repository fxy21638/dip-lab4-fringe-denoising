# -*- coding: utf-8 -*-
"""运行时的参数自动生成（只在合成数据上标定，真实图只读不调）。

规则来源：代码/tools/calib_thresh.py 的扫描（9 档 × 3 幅度 × 3 sf × 2 p × 6 τ）
  white  : τ*=0 恒定；sf 随 σ/b 增大从 6 降到 4/3；p=8
  colored: sf=3；p=8（σ/b≥3 时 4）；τ* ≈ 0.70·(σ/b) − 0.55

运行时只依赖两件可测的东西：
  σ_ref = 0.15–0.20 cyc/px 频环的噪声 σ（谱底噪法，已在 classify 里算出）
  b     = 条纹幅度，用一次 τ=0 的 WFF 在中心 512² 上估计（避免噪声把 b 抬高）
"""
import numpy as np

from .adaptive_prefilter import classify, impulse_guard, iso_lowpass


def _sf_power(type_, ratio):
    if type_ == "white":
        sf = 6.0 if ratio <= 1.4 else (4.0 if ratio <= 2.6 else 3.0)
        return sf, 8.0
    sf = 3.0
    p = 8.0 if ratio <= 3.0 else 4.0
    return sf, p


def _tau(type_, ratio):
    if type_ == "white":
        return 0.0
    return float(np.clip(round(0.70 * ratio - 0.55, 1), 0.0, 3.0))


def estimate_params(img, wff_filter, periods=(12, 18, 26, 36, 50, 70), n_orient=8, patch=512):
    """返回 dict(type, sigma_ref, b_est, ratio, sigma_factor, power, thresh)。"""
    info = classify(img)
    sigma_ref = float(info["sigma_bands"][0])          # 0.15–0.20 环
    H, W = img.shape
    s = min(patch, H, W)
    y0, x0 = (H - s) // 2, (W - s) // 2
    sub = img[y0:y0 + s, x0:x0 + s]
    sf0, p0 = _sf_power(info["type"], 1.0)
    fringe0 = wff_filter(sub, periods=periods, n_orient=n_orient,
                         sigma_factor=sf0, power=p0, thresh=0.0)
    b_est = float(np.sqrt((fringe0 ** 2).mean()))      # 已去过噪声的幅度估计
    ratio = sigma_ref / max(b_est, 1e-6)
    sf, p = _sf_power(info["type"], ratio)
    tau = _tau(info["type"], ratio)
    return {"type": info["type"], "flatness": info["flatness"], "sigma_ref": sigma_ref,
            "b_est": b_est, "ratio": ratio, "sigma_factor": sf, "power": p, "thresh": tau}


def prefilter_for(type_, img):
    """前置级：两类都先做端点截断点压制（3×3 中值）+ 轻高斯；有色噪声不再加空域低通以外的处理。"""
    return iso_lowpass(impulse_guard(img, 3), 1.0)
