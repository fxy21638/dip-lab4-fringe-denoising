# -*- coding: utf-8 -*-
"""v6 最终候选推理：同学 v7 残差 DnCNN + 真正的 D4 八重 TTA + 轻量 USM。"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from v6_data import ALL_INPUT_IDS, ROOT, load_input
from v6_infer import tile_infer_batched
from v6_dncnn import ResidualDnCNN

OUT = ROOT / "重做成果_v6"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(OUT / "模型" / "classmate_v7_init.pth"))
    ap.add_argument("--out", default=str(OUT / "结果" / "最终交付" / "数据版"))
    ap.add_argument("--tags", default="")
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--usm", type=float, default=0.4)
    ap.add_argument("--usm-sigma", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    model = ResidualDnCNN()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    tags = [t for t in args.tags.split(",") if t] or list(ALL_INPUT_IDS)
    logpath = OUT / "工作" / "训练日志" / "v6_res_infer.log"
    logpath.parent.mkdir(parents=True, exist_ok=True)
    lt = time.time()
    for tag in tags:
        t0 = time.time()
        inp = load_input(tag)
        p = tile_infer_batched(model, inp.astype(np.float32) / 255.0, tile=args.tile, overlap=args.overlap,
                               tta=not args.no_tta, batch=args.batch)
        p = np.clip(p, 0.0, 1.0)
        if args.usm > 0:
            p = np.clip(p + args.usm * (p - gaussian_filter(p, sigma=args.usm_sigma)), 0.0, 1.0)
        u = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u).save(outdir / f"{tag}.png")
        msg = f"{tag} shape={u.shape} sec={time.time()-t0:.1f} mean={u.mean():.1f} std={u.std():.1f} sha256={hashlib.sha256(u.tobytes()).hexdigest()[:12]}"
        print(msg, flush=True)
        with open(logpath, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    meta = dict(vars(args), checkpoint_sha256=sha256(args.checkpoint), elapsed_s=round(time.time() - lt, 1),
                n_tags=len(tags))
    (OUT / "工作" / "训练日志" / "v6_res_infer_arguments.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", round(time.time() - lt, 1), "sec", flush=True)


if __name__ == "__main__":
    main()
