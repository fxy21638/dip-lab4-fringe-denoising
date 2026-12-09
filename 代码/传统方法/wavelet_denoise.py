# -*- coding: utf-8 -*-
"""基线 1：平稳小波（SWT）+ BayesShrink 软阈值。

用 SWT 而非 DWT：DWT 有平移可变性，会在条纹上产生振铃/波纹伪影。
"""
from __future__ import annotations
import numpy as np
import pywt


def _mad_sigma(detail: np.ndarray) -> float:
    return float(np.median(np.abs(detail)) / 0.6745)


def _swt2_forward(ap: np.ndarray, wavelet: str, level: int):
    """兼容 pywt 新旧 API：返回 [cA, (cH,cV,cD), ...]（由粗到细）。"""
    try:
        return pywt.swt2(ap, wavelet, level=level, trim_approx=True, norm=True)
    except TypeError:
        # 旧版（无 trim_approx）：[(cA,(cH,cV,cD)), ...] 由细到粗
        coeffs = pywt.swt2(ap, wavelet, level=level, norm=True)
        coeffs = list(coeffs)[::-1]          # 改造成由粗到细
        out = [coeffs[0][0]]                 # cA
        out += [coeffs[0][1]] + [c[1] for c in coeffs[1:]]
        return out, "legacy"


def _swt2_inverse(coeffs, wavelet: str, style: str, level: int):
    if style == "trim":
        return pywt.iswt2(coeffs, wavelet, norm=True)
    # legacy：拼回 [(cA,(cH,cV,cD)), ...] 由细到粗
    detail = coeffs[1:]
    pairs = [(coeffs[0], detail[0])] + [(None, d) for d in detail[1:]]
    pairs = pairs[::-1]
    fixed = []
    for i, (ca, det) in enumerate(pairs):
        fixed.append((ca, det))
    return pywt.iswt2(fixed, wavelet, norm=True)


def swt_denoise(img: np.ndarray, wavelet: str = "sym4", level: int = 4,
                rule: str = "bayes", thr_scale: float = 1.0) -> np.ndarray:
    a = img.astype(np.float64)
    blk = 2 ** level                       # SWT 要求尺寸是 2^level 的倍数
    H, W = a.shape
    Hp, Wp = int(np.ceil(H / blk) * blk), int(np.ceil(W / blk) * blk)
    ap = np.pad(a, ((0, Hp - H), (0, Wp - W)), mode="reflect")

    try:
        coeffs = pywt.swt2(ap, wavelet, level=level, trim_approx=True, norm=True)
        style = "trim"
    except TypeError:
        raw = list(pywt.swt2(ap, wavelet, level=level, norm=True))[::-1]  # 粗→细
        coeffs = [raw[0][0]] + [raw[0][1]] + [r[1] for r in raw[1:]]
        style = "legacy"

    # ⚠️ 噪声 σ 必须**只估一次**（在最细的那一层），不能逐层用 MAD 估。
    # 逐层 MAD 会把"粗尺度的信号"当成噪声：实测 01 的 512² 角块，
    # c[1..4] 的 MAD-σ 依次是 4.8 / 9.4 / 18.9 / 38.4（正好每层翻倍，是 norm=True
    # 下系数随层数放大的结果），而逐层 mean-sq 是 23 / 90 / 347 / 1378，两者几乎相等
    # → ss2=sy2−σ² 全为 0 → 全部退化成通用阈值，把细节层全清零。
    # 正确做法：σ_j = σ_1·2^(j−1)，其中 σ_1 取最细一层（coeffs[1]）的 MAD 估计。
    sigma1 = _mad_sigma(coeffs[1][0]) if len(coeffs) > 1 else 0.0

    out_coeffs = [coeffs[0]]
    for lvl in range(1, len(coeffs)):
        cH, cV, cD = coeffs[lvl]
        sig = sigma1 * (2.0 ** (lvl - 1))
        new = []
        for c in (cH, cV, cD):
            if sig <= 0:
                new.append(c)
                continue
            sy2 = float(np.mean(c ** 2))
            ss2 = max(sy2 - sig ** 2, 0.0)
            if rule == "bayes" and ss2 > 0:
                thr = sig ** 2 / (np.sqrt(ss2) + 1e-12)
            else:
                thr = sig * np.sqrt(2 * np.log(c.size))
            thr *= thr_scale
            new.append(pywt.threshold(c, thr, mode="soft"))
        out_coeffs.append(tuple(new))

    if style == "trim":
        rec = pywt.iswt2(out_coeffs, wavelet, norm=True)
    else:
        # legacy 格式：[(cA,(cH,cV,cD)), ...]，由粗到细 → 反转成由细到粗
        pairs = [(out_coeffs[0], out_coeffs[1])] + [(None, d) for d in out_coeffs[2:]]
        rec = pywt.iswt2(pairs[::-1], wavelet, norm=True)
    return rec[:H, :W]
