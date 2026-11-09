#!/usr/bin/env python3
"""
Run a GLC checkpoint over the same Gazelle clips GazeFlow uses and turn its
per-frame heatmaps into gaze paths for the dynamics metrics.

Clips, frames and ids come from GazeFlow's gazeflow.gazelle (raw annotation JSONs
and frame tars only), not from GLC's Gazelle index. Preprocessing is GLC's own
val/test path: the same reduced JPEG decode, tensor_normalize, short side to
TEST_CROP_SIZE and a center crop. Windows of NUM_FRAMES x SAMPLING_RATE are tiled
so every frame of a clip is a sampled frame of some window; frames covered by
several windows average their heatmaps. Windows that run past a clip's ends repeat
its edge frames, and those positions are discarded.

GLC predicts each frame independently, so a path is a construction choice:
  OUT/com/     K=1: each frame's heatmap center of mass
  OUT/sample/  K=--num-samples: points drawn independently per frame from the
               heatmap (cell by probability, uniform within the cell)
Both are (K, T, 2) per clip in GazeFlow's reference pixels (frame diagonal 800),
saved in parts of 100 clips, so evaluate_dynamics.py reads them like GazeFlow's.

Usage:
  python tools/glc_gazelle_paths.py --cfg configs/Gazelle/MVIT_B_16x4_CONV.yaml \
      --ckpt CKPT --out OUT --split val_kid [--shard 0/2] [cfg overrides...]
"""

import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import slowfast.utils.checkpoint as cu
from slowfast.config.defaults import get_cfg
from slowfast.datasets import utils
from slowfast.models import build_model
from slowfast.utils.utils import frame_softmax

sys.path.insert(0, "/work2/11913/maxwh/stampede3/GazeFlow/src")
from gazeflow.gazelle import TarFrames, jpeg_size, load_split, ref_scale  # noqa: E402

PART_SIZE = 100


def crop_geometry(h, w, size):
    """Original-pixel crop seen by the model in val/test (see spatial_sampling)."""
    if w >= h:
        new_h, new_w = size, int(math.floor(w / h * size))
    else:
        new_h, new_w = int(math.floor(h / w * size)), size
    x_off, y_off = math.ceil((new_w - size) / 2), math.ceil((new_h - size) / 2)
    sx, sy = w / new_w, h / new_h  # original pixels per resized pixel
    return x_off * sx, y_off * sy, size * sx, size * sy


def window_starts(T, n, s):
    """Greedy window starts so every frame 0..T-1 is some window's sampled frame; starts may be < 0."""
    covered, starts = np.zeros(T, bool), []
    for t in range(T):
        if covered[t]:
            continue
        k = min(max(math.ceil((t + s * (n - 1) - (T - 1)) / s), 0), n - 1)  # shift back so the window ends in the clip
        st = t - s * k
        starts.append(st)
        pos = st + s * np.arange(n)
        covered[pos[(pos >= 0) & (pos < T)]] = True
    return starts


def imread_flag(h, w, min_side):
    """GLC's Gazelle loader decodes at 1/2, 1/4 or 1/8 size while the short side stays >= min_side."""
    flag = cv2.IMREAD_COLOR
    for factor, reduced in [(2, cv2.IMREAD_REDUCED_COLOR_2), (4, cv2.IMREAD_REDUCED_COLOR_4), (8, cv2.IMREAD_REDUCED_COLOR_8)]:
        if min(h, w) // factor >= min_side:
            flag = reduced
    return flag


def clip_frames(frames, paths):
    """Encoded JPEGs for every frame; skipped or missing frames reuse the previous one (the next at the start)."""
    data = [frames.read_bytes(p) if p is not None else None for p in paths]
    if all(b is None for b in data):
        return None
    last = next(b for b in data if b is not None)
    for t, b in enumerate(data):
        data[t] = last = b if b is not None else last
    return data


@torch.no_grad()
def predict_heatmaps(cfg, model, images, batch_size):
    """Per-frame GLC heatmaps (T, H, W), probabilities summing to 1 per frame."""
    T, n, s = len(images), cfg.DATA.NUM_FRAMES, cfg.DATA.SAMPLING_RATE
    size = cfg.DATA.TEST_CROP_SIZE
    starts = window_starts(T, n, s)
    acc, cnt = None, np.zeros(T)
    for b0 in range(0, len(starts), batch_size):
        clips = []
        for st in starts[b0:b0 + batch_size]:
            idx = np.clip(st + s * np.arange(n), 0, T - 1)
            x = utils.tensor_normalize(torch.as_tensor(np.stack([images[i] for i in idx])), cfg.DATA.MEAN, cfg.DATA.STD)
            x, _ = utils.spatial_sampling(
                x.permute(3, 0, 1, 2), gaze_loc=np.zeros((n, 3)), spatial_idx=1,
                min_scale=size, max_scale=size, crop_size=size,
                random_horizontal_flip=False, inverse_uniform_sampling=False,
            )
            clips.append(x)
        inputs = [p.cuda(non_blocking=True) for p in utils.pack_pathway_output(cfg, torch.stack(clips))]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.TRAIN.MIXED_PRECISION):
            preds = model(inputs)
        if cfg.FIX_HEAD.ENABLE:
            preds = preds[0]
        hm = frame_softmax(preds.float(), temperature=2)[:, 0].cpu().numpy()  # B,n,H,W
        if acc is None:
            acc = np.zeros((T,) + hm.shape[-2:])
        for b, st in enumerate(starts[b0:b0 + batch_size]):
            pos = st + s * np.arange(n)
            ok = (pos >= 0) & (pos < T)
            acc[pos[ok]] += hm[b][ok]
            cnt[pos[ok]] += 1
    return acc / cnt[:, None, None]


def heatmap_paths(hm, rng, num_samples):
    """Center of mass (1, T, 2) and independent per-frame draws (K, T, 2), in crop-normalized units."""
    T, H, W = hm.shape
    gy, gx = (np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W
    com = np.stack([(hm.sum(1) * gx).sum(-1), (hm.sum(2) * gy).sum(-1)], -1)[None]
    flat = hm.reshape(T, -1)
    cdf = np.cumsum(flat / flat.sum(-1, keepdims=True), -1)
    cell = np.minimum((cdf[:, None, :] < rng.random((T, num_samples, 1))).sum(-1), H * W - 1)  # T,K
    jitter = rng.random((T, num_samples, 2))
    draws = np.stack([(cell % W + jitter[..., 0]) / W, (cell // W + jitter[..., 1]) / H], -1)
    return com, draws.transpose(1, 0, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gazelle-root", default="/work2/11913/maxwh/stampede3/gazelle")
    p.add_argument("--split", default="val_kid")
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8, help="windows per forward pass")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--shard", default="0/1", help="i/n: this process handles every n-th subject tar")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    args = p.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.NUM_GPUS = 1
    shard, n_shards = (int(v) for v in args.shard.split("/"))
    rng = np.random.default_rng(args.seed + shard)
    out = {k: Path(args.out) / k for k in ("com", "sample")}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)

    clips = load_split(args.gazelle_root, args.split)
    tars = sorted({c["tar"] for c in clips})
    mine = set(tars[shard::n_shards])
    clips = [c for c in clips if c["tar"] in mine]
    if args.max_clips:
        clips = clips[:args.max_clips]
    tag = f"s{shard}of{n_shards}"
    done = set()
    for part in out["sample"].glob(f"part_{tag}_*.npz"):
        done.update(np.load(part).files)
    todo = [c for c in clips if c["id"] not in done]
    print(f"[load] {args.split} shard {shard}/{n_shards}: {len(clips)} clips, {len(done)} already done; "
          f"cfg {args.cfg} ({cfg.DATA.NUM_FRAMES}x{cfg.DATA.SAMPLING_RATE}); ckpt {args.ckpt}", flush=True)

    model = build_model(cfg)
    cu.load_checkpoint(args.ckpt, model, data_parallel=False)
    model.eval()
    min_side = max(cfg.DATA.TRAIN_JITTER_SCALES[1], cfg.DATA.TEST_CROP_SIZE)

    part_idx = len(list(out["sample"].glob(f"part_{tag}_*.npz")))
    gen = {"com": {}, "sample": {}}
    log, frames, open_tar = [], None, None

    def flush(i):
        nonlocal gen, log, part_idx
        if gen["sample"]:
            for k, d in out.items():
                np.savez_compressed(d / f"part_{tag}_{part_idx:04d}.npz", **gen[k])
            print(f"  [{i + 1}/{len(todo)}] saved part {part_idx} ({len(gen['sample'])} clips)", flush=True)
            part_idx += 1
        with open(Path(args.out) / f"log_{tag}.tsv", "a") as f:
            f.write("".join(line + "\n" for line in log))
        gen, log = {"com": {}, "sample": {}}, []

    i = -1
    for i, clip in enumerate(todo):
        if clip["tar"] != open_tar:
            if frames is not None:
                frames.close()
            tar_path = Path(args.gazelle_root) / clip["tar"]
            frames, open_tar = (TarFrames(tar_path) if tar_path.exists() else None), clip["tar"]
        data = clip_frames(frames, clip["frame_paths"]) if frames is not None else None
        if data is None:
            log.append(f"{clip['id']}\tskipped\tno images")
            continue
        w, h = jpeg_size(data[0])
        if any(jpeg_size(b) != (w, h) for b in data):
            raise SystemExit(f"{clip['id']}: frame size changes within the clip")
        flag = imread_flag(h, w, min_side)
        images = [cv2.imdecode(np.frombuffer(b, np.uint8), flag)[:, :, ::-1] for b in data]

        hm = predict_heatmaps(cfg, model, images, args.batch_size)
        x0, y0, cw, ch = crop_geometry(h, w, cfg.DATA.TEST_CROP_SIZE)
        scale = ref_scale(w, h)
        for k, path in zip(("com", "sample"), heatmap_paths(hm, rng, args.num_samples)):
            gen[k][clip["id"]] = (np.stack([x0 + path[..., 0] * cw, y0 + path[..., 1] * ch], -1) * scale).astype(np.float32)
        log.append(f"{clip['id']}\t{w}x{h}\tT={len(images)}")

        if len(gen["sample"]) == PART_SIZE:
            flush(i)
    flush(i)


if __name__ == "__main__":
    main()
