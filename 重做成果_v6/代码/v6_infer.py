# -*- coding: utf-8 -*-
"""v6 全图滑窗推理：reflect padding + Hann 融合 + 可选 D4 TTA。"""
import numpy as np
import torch

from v6_model import tta_predict


def _starts(length: int, tile: int, stride: int):
    if length <= tile:
        return [0]
    out = list(range(0, length - tile + 1, stride))
    if out[-1] != length - tile:
        out.append(length - tile)
    return out


def tile_infer(model, x: np.ndarray, tile: int = 256, overlap: int = 48,
               tta: bool = False, device: str = "cpu") -> np.ndarray:
    """x: HxW float32（模型输入域）。返回同尺寸模型输出 float32。"""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x 必须为 HxW 单通道")
    if tile <= 0 or overlap < 0 or overlap >= tile:
        raise ValueError("需满足 tile>0 且 0<=overlap<tile")
    h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        mode = "reflect" if h > 1 and w > 1 else "edge"
        xp = np.pad(x, ((0, ph), (0, pw)), mode=mode)
    else:
        xp = x
    ph, pw = xp.shape
    stride = tile - overlap
    win = np.outer(np.hanning(tile) + 1e-3, np.hanning(tile) + 1e-3).astype(np.float32)
    acc = np.zeros((ph, pw), dtype=np.float32)
    wsum = np.zeros((ph, pw), dtype=np.float32)
    model = model.to(device).eval()
    with torch.inference_mode():
        for y in _starts(ph, tile, stride):
            for xx in _starts(pw, tile, stride):
                patch = torch.from_numpy(xp[y:y + tile, xx:xx + tile])[None, None].to(device)
                pred = tta_predict(model, patch) if tta else model(patch)
                p = pred[0, 0].detach().cpu().numpy().astype(np.float32)
                acc[y:y + tile, xx:xx + tile] += p * win
                wsum[y:y + tile, xx:xx + tile] += win
    return (acc[:h, :w] / np.maximum(wsum[:h, :w], 1e-6)).astype(np.float32)


@torch.no_grad()
def tile_infer_batched(model, x: np.ndarray, tile: int = 128, overlap: int = 32,
                       tta: bool = False, device: str = "cpu", batch: int = 32,
                       transforms=None) -> np.ndarray:
    """批量版 tile_infer：数学定义与逐块版相同，减少小批次调用开销。"""
    if batch <= 0:
        raise ValueError("batch must be > 0")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x 必须为 HxW 单通道")
    if tile <= 0 or overlap < 0 or overlap >= tile:
        raise ValueError("需满足 tile>0 且 0<=overlap<tile")
    h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else x
    ph, pw = xp.shape
    stride = tile - overlap
    coords = [(y, xx) for y in _starts(ph, tile, stride) for xx in _starts(pw, tile, stride)]
    patches = np.stack([xp[y:y + tile, xx:xx + tile] for y, xx in coords]).astype(np.float32)
    patches = torch.from_numpy(patches)[:, None]
    win = np.outer(np.hanning(tile) + 1e-3, np.hanning(tile) + 1e-3).astype(np.float32)
    acc = np.zeros((ph, pw), dtype=np.float32)
    wsum = np.zeros((ph, pw), dtype=np.float32)
    model = model.to(device).eval()
    if transforms is None:
        transforms = [(k, flip) for k in range(4) for flip in (False, True)] if tta else [(0, False)]
    for k, flip in transforms:
        for s in range(0, len(coords), batch):
            q = patches[s:s + batch].to(device)
            if k:
                q = torch.rot90(q, k, dims=(-2, -1))
            if flip:
                q = torch.flip(q, dims=(-1,))
            y = model(q)
            if flip:
                y = torch.flip(y, dims=(-1,))
            if k:
                y = torch.rot90(y, -k, dims=(-2, -1))
            ys = y[:, 0].detach().cpu().numpy().astype(np.float32)
            for j, (yy, xx) in enumerate(coords[s:s + batch]):
                acc[yy:yy + tile, xx:xx + tile] += ys[j] * win
                wsum[yy:yy + tile, xx:xx + tile] += win
    return (acc[:h, :w] / np.maximum(wsum[:h, :w], 1e-6)).astype(np.float32)


def probability_to_u8(prob: np.ndarray) -> np.ndarray:
    """概率 [0,1] -> 8bit，无拉伸、无直方图操作。"""
    return np.clip(np.rint(np.asarray(prob, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
