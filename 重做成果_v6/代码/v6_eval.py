# -*- coding: utf-8 -*-
"""v6 量化评价：保真、结构、边缘强度三类指标；评价掩膜绝不参与推理。"""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def image_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    mse = float(np.mean((pred - target) ** 2))
    psnr = float("inf") if mse == 0 else float(peak_signal_noise_ratio(target, pred, data_range=255.0))
    ssim = float(structural_similarity(target, pred, data_range=255.0))
    # 共同轻度去噪后的梯度，避免把纯高频残噪当成“更清晰”
    gp = gaussian_filter(pred, 1.2)
    gt = gaussian_filter(target, 1.2)
    py, px = np.gradient(gp)
    ty, tx = np.gradient(gt)
    pn = np.sqrt(px * px + py * py)
    tn = np.sqrt(tx * tx + ty * ty)
    denom = float(np.sqrt(np.sum(pn * pn) * np.sum(tn * tn)))
    cosine = float(np.sum(px * tx + py * ty) / denom) if denom > 0 else 1.0
    ratio = float(pn.mean() / (tn.mean() + 1e-9))
    lap_var = float(np.var(gaussian_filter(pred, 0.8) - gaussian_filter(pred, 2.0)))
    return {
        "psnr": psnr,
        "ssim": ssim,
        "gradient_cosine": cosine,
        "gradient_ratio": ratio,
        "band_energy": lap_var,
    }
