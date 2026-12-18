# -*- coding: utf-8 -*-
"""参考同学 v7 的残差 DnCNN：输入 [0,1]，输出 x - residual。

来源说明：结构与权重键名对齐 D:\\02-资料\\作业4\\denoise_project\\model.py 的
DenoiseCNN（同学实验），便于复用其公开的 v7 权重作强初始/对照；不修改其目录。
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(x + y)


class ResidualDnCNN(nn.Module):
    def __init__(self, ch: int = 32, blocks: int = 5):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.tail = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, x):
        return x - self.tail(self.body(self.head(x)))


@torch.no_grad()
def tta_average(model, x: torch.Tensor) -> torch.Tensor:
    """完整 D4 八重对称等变平均，输入 x 为 [0,1] 残差 CNN 张量。"""
    acc = torch.zeros_like(x)
    for k in range(4):
        r = torch.rot90(x, k, dims=(-2, -1))
        for flip in (False, True):
            q = torch.flip(r, dims=(-1,)) if flip else r
            y = model(q)
            if flip:
                y = torch.flip(y, dims=(-1,))
            y = torch.rot90(y, -k, dims=(-2, -1))
            acc = acc + y
    return acc / 8.0
