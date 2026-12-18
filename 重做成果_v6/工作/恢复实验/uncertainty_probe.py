# -*- coding: utf-8 -*-
"""探索：逐tile完整D4各变换预测的分散度，作为局部噪声/不确定度代理。"""
import sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(r"D:\05-个人数据\知识库\100-课程\数字图像处理\实验四")
sys.path.insert(0, str(ROOT / "重做成果_v6" / "代码"))
from v6_data import load_input
from v6_dncnn import ResidualDnCNN
from v6_infer import _starts

OUT = ROOT / "重做成果_v6" / "工作" / "恢复实验" / "uncertainty"
OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def tta_stats(model, x, tile=128, overlap=32, batch=32):
    h, w = x.shape; ph, pw = max(0, tile - h), max(0, tile - w)
    xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else x
    ph, pw = xp.shape; stride = tile - overlap
    coords = [(y, xx) for y in _starts(ph, tile, stride) for xx in _starts(pw, tile, stride)]
    patches = torch.from_numpy(np.stack([xp[y:y + tile, xx:xx + tile] for y, xx in coords]).astype(np.float32))[:, None]
    win = np.outer(np.hanning(tile) + 1e-3, np.hanning(tile) + 1e-3).astype(np.float32)
    acc = np.zeros((ph, pw), np.float32); acc2 = np.zeros((ph, pw), np.float32); wsum = np.zeros((ph, pw), np.float32)
    for k in range(4):
        for flip in (False, True):
            for s in range(0, len(coords), batch):
                q = patches[s:s + batch]
                if k: q = torch.rot90(q, k, dims=(-2, -1))
                if flip: q = torch.flip(q, dims=(-1,))
                y = model(q)
                if flip: y = torch.flip(y, dims=(-1,))
                if k: y = torch.rot90(y, -k, dims=(-2, -1))
                ys = y[:, 0].numpy().astype(np.float32)
                for j, (yy, xx) in enumerate(coords[s:s + batch]):
                    acc[yy:yy + tile, xx:xx + tile] += ys[j] * win
                    acc2[yy:yy + tile, xx:xx + tile] += ys[j] * ys[j] * win
                    wsum[yy:yy + tile, xx:xx + tile] += win
    mean = (acc / wsum)[:h, :w]; second = (acc2 / wsum)[:h, :w]
    std = np.sqrt(np.maximum(second - mean * mean, 0)).astype(np.float32)
    return mean.astype(np.float32), std


def main():
    torch.set_num_threads(16)
    model = ResidualDnCNN(); model.load_state_dict(torch.load(ROOT / "重做成果_v6" / "模型" / "classmate_v7_init.pth", map_location="cpu", weights_only=True)); model.eval()
    tags = sys.argv[1:] or ["ideal04", "ideal05", "01", "3", "9", "12"]
    for tag in tags:
        t = time.time(); x = load_input(tag).astype(np.float32) / 255.0
        mean, std = tta_stats(model, x)
        np.save(OUT / f"{tag}_mean.npy", mean); np.save(OUT / f"{tag}_std.npy", std)
        print(tag, "sec", round(time.time() - t, 1), "std q", np.round(np.percentile(std, [50, 90, 95, 99, 99.9]), 5).tolist(), "mean std", round(float(std.mean()), 5), flush=True)


if __name__ == "__main__":
    main()
