# -*- coding: utf-8 -*-
"""v6 直接预测 U-Net 与损失：bilinear 解码避免棋盘格，输出 [0,1]。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, ci: int, co: int, dilation: int = 1):
        super().__init__()
        groups = 8 if co % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, co),
            nn.SiLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, co),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FringeUNet(nn.Module):
    """三尺度直接预测网络；输出概率图，再由调用方乘 255。"""

    def __init__(self, in_ch: int = 1, base: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.enc1 = ConvBlock(in_ch, c1)
        self.enc2 = ConvBlock(c2, c2)
        self.enc3 = ConvBlock(c3, c3)
        self.bnel = ConvBlock(c4, c4)
        self.bn = ConvBlock(c4, c4, dilation=2)
        self.dec3 = ConvBlock(c4 + c3, c3)
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)
        self.down1 = nn.Conv2d(c1, c2, 2, stride=2)
        self.down2 = nn.Conv2d(c2, c3, 2, stride=2)
        self.down3 = nn.Conv2d(c3, c4, 2, stride=2)
        self.head = nn.Conv2d(c1, 1, 1)

    @staticmethod
    def _up_to(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward_logits(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.down1(s1))
        s3 = self.enc3(self.down2(s2))
        b = self.bn(self.bnel(self.down3(s3)))
        d3 = self.dec3(torch.cat([self._up_to(b, s3), s3], dim=1))
        d2 = self.dec2(torch.cat([self._up_to(d3, s2), s2], dim=1))
        d1 = self.dec1(torch.cat([self._up_to(d2, s1), s1], dim=1))
        return self.head(d1)

    def forward(self, x):
        return torch.sigmoid(self.forward_logits(x))


def charbonnier_loss(pred, target, eps: float = 1e-6):
    return torch.sqrt((pred - target) ** 2 + eps).mean()


def ssim_loss(pred, target, win: int = 7):
    pad = win // 2
    mu_x = F.avg_pool2d(pred, win, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, win, stride=1, padding=pad)
    sx2 = F.avg_pool2d(pred * pred, win, stride=1, padding=pad) - mu_x * mu_x
    sy2 = F.avg_pool2d(target * target, win, stride=1, padding=pad) - mu_y * mu_y
    sxy = F.avg_pool2d(pred * target, win, stride=1, padding=pad) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx2 + sy2 + c2) + 1e-12)
    return 1.0 - s.mean()


def gradient_loss(pred, target):
    px = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    tx = target[:, :, :, 1:] - target[:, :, :, :-1]
    py = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    ty = target[:, :, 1:, :] - target[:, :, :-1, :]
    return (px - tx).abs().mean() + (py - ty).abs().mean()


def structure_loss(pred, target):
    """Loss for training: pixel accuracy, local structure and crisp gradient."""
    return 0.65 * charbonnier_loss(pred, target) + 0.55 * ssim_loss(pred, target) + 0.45 * gradient_loss(pred, target)


@torch.no_grad()
def tta_predict(model, x: torch.Tensor) -> torch.Tensor:
    """D4 八重对称等变平均；输入/输出均为概率图 [B,1,H,W]。"""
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
