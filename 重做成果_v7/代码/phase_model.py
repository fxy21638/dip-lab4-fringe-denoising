# -*- coding: utf-8 -*-
"""相位域残差 DnCNN：特征层沿用v7权重初始化，双通道头输出单位圆周向量。"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "重做成果_v6" / "代码", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v6_dncnn import ResBlock


class ResidualPhaseDnCNN(nn.Module):
    def __init__(self, ch=32, blocks=5):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.tail = nn.Conv2d(ch, 2, 3, padding=1)
        nn.init.normal_(self.tail.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        logits = self.tail(self.body(self.head(x)))
        return F.normalize(logits, p=2, dim=1, eps=1e-6)

    def load_backbone_from_v7(self, ckpt):
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        own = self.state_dict()
        matched = {k: v for k, v in st.items() if k in own and own[k].shape == v.shape and not k.startswith("tail.")}
        missing = self.load_state_dict(matched, strict=False)
        return [k for k in missing.missing_keys if not k.startswith("tail.")]
