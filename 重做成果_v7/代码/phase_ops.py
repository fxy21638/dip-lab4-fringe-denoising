# -*- coding: utf-8 -*-
"""把灰度相位条纹映到单位圆：cos(2πφ), sin(2πφ)，跳变变成连续周期信号。"""
import numpy as np
import torch
import torch.nn.functional as F


def _as_float01(t):
    if isinstance(t, np.ndarray):
        if np.issubdtype(t.dtype, np.integer):
            return torch.from_numpy(t.astype(np.float32) / 255.0)
        return torch.from_numpy(t.astype(np.float32))
    if torch.is_tensor(t):
        return t.float() if float(t.detach().abs().max()) <= 1.01 else t.float() / 255.0
    return torch.as_tensor(np.asarray(t), dtype=torch.float32) / 255.0


def target_vec(t):
    """灰度相位 [0,1]（或uint8 [0,255]）→ [2,H,W] 单位向量 (cosθ, sinθ)。"""
    f = _as_float01(t)
    ang = (2.0 * np.pi) * f
    # HxW -> [2,H,W]；BxHxW -> [B,2,H,W]（与网络输出一致）
    return torch.stack([torch.cos(ang), torch.sin(ang)], dim=0 if f.ndim == 2 else 1).float()


def vec_to_u8(vec):
    """[2,H,W] 或 [B,2,H,W] 的 cos/sin → uint8 包裹相位图（atan2恢复0..2π）。"""
    v = torch.as_tensor(vec)
    if v.ndim == 3:
        c, s = v[0], v[1]; out_2d = True
    elif v.ndim == 4:
        c, s = v[:, 0], v[:, 1]; out_2d = False
    else:
        raise ValueError(v.shape)
    ang = torch.atan2(s, c)
    cycles = torch.remainder(ang / (2.0 * np.pi), 1.0)
    u = torch.clamp(torch.round(cycles * 255.0), 0, 255).to(torch.uint8)
    return u.numpy()


def circular_chord_loss(pred, target, eps=1e-6):
    """单位圆弦长平方损失 = 2(1−cosΔθ)，0最好，反相=4。"""
    p = F.normalize(pred, p=2, dim=1, eps=eps)
    t = F.normalize(target, p=2, dim=1, eps=eps)
    return ((p - t) ** 2).sum(dim=1).mean()


def wrapped_phase_error(pred, target):
    """预测/目标单位向量的包裹相位误差（弧度，RMS；不冒充真实物理相位）。"""
    p = F.normalize(pred, p=2, dim=1, eps=1e-6); t = F.normalize(target, p=2, dim=1, eps=1e-6)
    cross = p[:, 0] * t[:, 1] - p[:, 1] * t[:, 0]
    dot = (p * t).sum(dim=1)
    return torch.atan2(cross, dot)
