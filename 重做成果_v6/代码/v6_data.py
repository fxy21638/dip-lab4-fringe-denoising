# -*- coding: utf-8 -*-
"""v6 数据契约：明确使用老师真实配对，并提供可复现的合成退化。"""
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "高噪声激光干涉条纹图像" / "高噪声激光干涉条纹图像"

# 仅这 8 对同时存在“含噪输入”和老师高质量“-1”目标。
# 待处理/01-1 与 理想/01-1 是两张不同的图，因此必须保留所属文件夹。
PAIRS: Dict[str, Tuple[str, str]] = {
    "01": ("待处理图像/01.bmp", "待处理图像/01-1.bmp"),
    "3": ("待处理图像/3.bmp", "待处理图像/3-1.bmp"),
    **{f"ideal{i:02d}": (f"理想去噪效果/{i:02d}.bmp", f"理想去噪效果/{i:02d}-1.bmp") for i in range(6)},
}

UNLABELED = ["2", "5", "6", "7", "8", "9", "10", "11", "12"]
ALL_INPUT_IDS = list(PAIRS) + UNLABELED


def read_gray(path) -> np.ndarray:
    """PIL 读调色板 BMP；返回 HxW uint8，不做任何显示拉伸。"""
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def load_pair(pid: str) -> Tuple[np.ndarray, np.ndarray]:
    rel_in, rel_tgt = PAIRS[pid]
    inp = read_gray(SRC / rel_in)
    tgt = read_gray(SRC / rel_tgt)
    if inp.shape != tgt.shape:
        raise ValueError(f"{pid}: 输入/目标尺寸不一致 {inp.shape} vs {tgt.shape}")
    return inp, tgt


def load_input(tag: str) -> np.ndarray:
    """tag ∈ PAIRS 或 UNLABELED；返回原始含噪图。"""
    if tag in PAIRS:
        return read_gray(SRC / PAIRS[tag][0])
    if tag in UNLABELED:
        return read_gray(SRC / "待处理图像" / f"{tag}.bmp")
    raise KeyError(tag)


def to_model_input(a) -> np.ndarray:
    """uint8 [0,255] -> float32 [-1,1]。"""
    return (np.asarray(a, dtype=np.float32) - 127.5) / 127.5


def from_model_output(x) -> np.ndarray:
    """float32 [-1,1] -> uint8 [0,255]，纯量化，无拉伸。"""
    x = np.asarray(x, dtype=np.float32)
    return np.clip(np.rint((x + 1.0) * 127.5), 0, 255).astype(np.uint8)


def matched_degrade(clean, rng, mode: str = "white") -> np.ndarray:
    """把老师目标当成干净基图，重加与实测接近的满量程均匀噪声。

    white: 独立 U(-A,A)，A=120±8；corr: 30% 白 + 70% 相关场（高斯copula 后转均匀），
    再用 0..255 截断。只供训练/合成检验，绝不用于覆盖真实配对验证目标。
    """
    clean = np.asarray(clean, dtype=np.float32)
    if clean.ndim != 2:
        raise ValueError("clean 必须为单通道 HxW")
    if mode not in ("white", "corr"):
        raise ValueError(mode)
    if mode == "white":
        amp = float(rng.uniform(112.0, 128.0))
        noise = rng.uniform(-amp, amp, size=clean.shape).astype(np.float32)
    else:
        amp = float(rng.uniform(120.0, 135.0))
        ss = float(rng.uniform(1.0, 1.3))
        g = gaussian_filter(rng.standard_normal(clean.shape).astype(np.float32), sigma=ss, mode="reflect")
        g /= g.std() + 1e-6
        mix = float(rng.uniform(0.64, 0.78))
        field = np.sqrt(mix) * g + np.sqrt(1.0 - mix) * rng.standard_normal(clean.shape).astype(np.float32)
        field /= field.std() + 1e-6
        u = 0.5 * (1.0 + erf(field / np.sqrt(2.0)))
        noise = ((2.0 * u - 1.0) * amp).astype(np.float32)
    return np.clip(clean + noise, 0.0, 255.0).astype(np.float32)
