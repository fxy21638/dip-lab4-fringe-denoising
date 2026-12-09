# -*- coding: utf-8 -*-
"""公共预处理：读图、背景分离、Hilbert 螺旋变换归一化。

设计依据（见 预分析/预分析报告.md）：
  - BMP 是 8bit 调色板格式，cv2.imread 会返回 None → 统一用 PIL
  - 噪声是加性白噪声 σ≈74，约 5–21% 像素在 0 端截断
  - 条纹是闭合弯曲条纹，周期 6–40 px，无全局载频
  - 因此必须先做背景/包络归一化，把乘性照度与低频斑块剥离，
    再进入 SCT（正余弦）域滤波
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, binary_closing, gaussian_filter
from scipy.ndimage import grey_opening, grey_closing

# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def read_bmp(path: str) -> np.ndarray:
    """读取 8bit 调色板 BMP，返回 float64 灰度数组。cv2 对这种 BMP 会失败。"""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float64)


def write_bmp(path: str, img: np.ndarray) -> None:
    """写回 8bit 灰度 BMP。输入按 [0,255] 截断取整。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    a = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(a, mode="L").save(path)


def list_bmps(folder: str) -> list[str]:
    return [f for f in sorted(os.listdir(folder)) if f.lower().endswith(".bmp")]


# --------------------------------------------------------------------------
# 背景与截断
# --------------------------------------------------------------------------

def estimate_background(img: np.ndarray, radius: int = 61) -> np.ndarray:
    """大尺度背景估计。

    用灰度形态学开运算（去亮细节）+ 闭运算（补暗细节）得到"信封"，
    再做高斯平滑，抑制噪声造成的块状起伏。
    开运算结构元要比最粗的条纹周期还大（这里 radius 应 >= 局部最大周期）。
    """
    size = int(radius) | 1          # 强制奇数
    op = grey_opening(img, size=(size, size))
    cl = grey_closing(img, size=(size, size))
    env = 0.5 * (op + cl)
    return gaussian_filter(env, sigma=max(3.0, radius / 6.0))


def clipping_mask(img: np.ndarray, low: int = 2, high: int = 253,
                  dilate: int = 2) -> np.ndarray:
    """0/255 端截断掩膜（True = 有效像素）。截断像素的信息不可恢复，需排除。"""
    bad = (img <= low) | (img >= high)
    if dilate > 0:
        st = np.ones((2 * dilate + 1, 2 * dilate + 1), bool)
        bad = binary_closing(bad, structure=st) | binary_opening(bad, structure=st)
    return ~bad


# --------------------------------------------------------------------------
# Hilbert 螺旋变换（HST）
# --------------------------------------------------------------------------

def _spiral_filter(shape: tuple[int, int]) -> np.ndarray:
    """螺旋相位核 exp(jθ)，θ 为频域极角。"""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    theta = np.arctan2(fy, fx)
    return np.exp(1j * theta)


def hilbert_spiral(img: np.ndarray, pad: int = 64) -> np.ndarray:
    """Hilbert 螺旋变换：把 cos φ 变成 exp(jφ) 的解析形式。

    对 f = a·cos φ，HST(f) ≈ (a/2)·exp(jφ)，于是
        a  = 2|HST(f)|
        φ  = arg(HST(f))
    边界用 reflect 填充以抑制环状伪影。
    """
    if pad > 0:
        p = np.pad(img, pad, mode="reflect")
    else:
        p = img
    F = np.fft.fft2(p)
    z = np.fft.ifft2(F * _spiral_filter(p.shape))
    if pad > 0:
        z = z[pad:-pad, pad:-pad]
    return z


def normalize(img: np.ndarray, radius: int = 61) -> dict:
    """把条纹图归一化成 SCT 域可用的形式。

    返回 dict:
        bg      : 背景 b(x,y)
        m       : I - bg
        amp     : 包络 a(x,y)（HST 幅度）
        cos_phi : m / a，截断到 [-1,1]
        z       : 复场 amp * exp(jφ)
        valid   : 有效像素掩膜
    """
    bg = estimate_background(img, radius)
    m = img - bg
    z = hilbert_spiral(m)
    amp = 2.0 * np.abs(z)
    # 包络本身要平滑，否则会把噪声重新引进来
    amp_s = gaussian_filter(amp, sigma=max(2.0, radius / 20.0))
    amp_s = np.maximum(amp_s, 1e-3)
    cos_phi = np.clip(m / amp_s, -1.0, 1.0)
    return {
        "bg": bg,
        "m": m,
        "amp": amp_s,
        "cos_phi": cos_phi,
        "z": z,
        "u": z / (np.abs(z) + 1e-9),      # 单位复相位场
        "valid": clipping_mask(img),
    }


def reconstruct(bg: np.ndarray, amp: np.ndarray, cos_phi: np.ndarray) -> np.ndarray:
    """由 b、a、cos φ 重建条纹强度。"""
    return bg + amp * cos_phi
