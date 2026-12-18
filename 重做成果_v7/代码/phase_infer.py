# -*- coding: utf-8 -*-
"""相位域全图tile推理（Hann +1e-3，可作8路D4圆周向量等变平均）。"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "重做成果_v6" / "代码", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from v6_infer import _starts


@torch.no_grad()
def tile_predict_phase(model, x, tile=128, overlap=32, tta=True, batch=32, device="cpu"):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x HxW")
    h, w = x.shape; ph, pw = max(0, tile - h), max(0, tile - w)
    xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else x
    ph, pw = xp.shape; stride = tile - overlap
    coords = [(y, xx) for y in _starts(ph, tile, stride) for xx in _starts(pw, tile, stride)]
    patches = torch.from_numpy(np.stack([xp[y:y + tile, xx:xx + tile] for y, xx in coords]).astype(np.float32))[:, None]
    win = np.outer(np.hanning(tile) + 1e-3, np.hanning(tile) + 1e-3).astype(np.float32)
    acc = np.zeros((2, ph, pw), np.float32); wsum = np.zeros((ph, pw), np.float32)
    model = model.to(device).eval()
    transforms = [(k, flip) for k in range(4) for flip in (False, True)] if tta else [(0, False)]
    for k, flip in transforms:
        for s in range(0, len(coords), batch):
            q = patches[s:s + batch].to(device)
            if k: q = torch.rot90(q, k, dims=(-2, -1))
            if flip: q = torch.flip(q, dims=(-1,))
            z = model(q)
            if flip: z = torch.flip(z, dims=(-1,))
            if k: z = torch.rot90(z, -k, dims=(-2, -1))
            zs = z.detach().cpu().numpy().astype(np.float32)
            for j, (yy, xx) in enumerate(coords[s:s + batch]):
                acc[:, yy:yy + tile, xx:xx + tile] += zs[j] * win
                wsum[yy:yy + tile, xx:xx + tile] += win
    return (acc[:, :h, :w] / np.maximum(wsum[:h, :w], 1e-6)).astype(np.float32)
