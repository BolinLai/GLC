#!/usr/bin/env python3
"""
Run a GLC checkpoint over the same Gazelle clips GazeFlow uses and turn its
per-frame heatmaps into gaze paths for the dynamics metrics.

Clips, frames and ids come from GazeFlow's gazeflow.gazelle (raw annotation JSONs
and frame tars only), not from GLC's Gazelle index. Preprocessing is GLC's own
val/test path: the same reduced JPEG decode, tensor_normalize, short side to
TEST_CROP_SIZE and a center crop.

Which frames get a prediction (--frames):
  sampled  (default) the model predicts only its own sampled frames: back-to-back windows of
           NUM_FRAMES x SAMPLING_RATE starting at 0, S*N, 2*S*N, ... (frames 0, 8, 16, ... for 8x8);
           the last window is shifted back by a multiple of S to end inside the clip, so every
           predicted frame is a multiple of S (2026-11-18; before, it ended exactly at the clip's last
           frame and its frames were off the 0, 8, 16, ... grid). Frames after the last multiple of S
           (< S of them) and between predictions are linearly interpolated / held constant.
  tiled    (the 2026-11-04 behavior) windows are tiled so every frame is a sampled frame of some
           window. For 8x8 models adjacent frames then come from different windows, which adds
           frame-to-frame jitter.
Frames covered by several windows average their heatmaps.
Parent speech (cfg SPEECH.ENABLE, GLC_vjepa21_speech code): each window gets the sentence embedding
of the 5 s speech clip holding its center frame (start + NUM_FRAMES*SAMPLING_RATE // 2, as in
training), zeros when there is none or it has no caption. Windows that run past a clip's ends
(clips shorter than one window) repeat its edge frames, and those positions are discarded.

GLC predicts each frame independently, so a path is a construction choice:
  OUT/com/     K=1: each frame's heatmap center of mass
  OUT/peak/    K=1: each frame's heatmap argmax (brightest cell's center)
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


def window_starts_sampled(T, n, s):
    """Back-to-back windows at 0, s*n, 2*s*n, ...; the last one shifted back to end in the clip (start >= 0)."""
    span = s * (n - 1) + 1
    starts = list(range(0, max(T - span, 0) + 1, s * n))
    if starts[-1] + span < T:  # frames past the last window's end: add one window ending in the clip,
        last = s * ((T - span) // s)  # its start a multiple of s so its sampled frames stay on the grid
        if last > starts[-1]:
            starts.append(last)
    return starts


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


class Speech:
    """Speech embedding per (subject tar, annotation frame_num), as rosetta_speech/speech_for_glc.py builds
    SPEECH.DIR/<split>_row.npy: the 5 s speech clip holding the frame; zeros if none (or no caption)."""

    def __init__(self, sdir, dim):
        import collections, csv, gzip
        self.emb = torch.from_numpy(np.load(os.path.join(sdir, "embeddings.npy")).astype(np.float32))
        assert self.emb.shape[1] == dim
        with gzip.open("/work2/11913/maxwh/stampede3/speech_clips/codes_dropped/clips.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(self.emb), "embeddings.npy does not match clips.csv.gz"
        by_tar = collections.defaultdict(list)
        for i, c in enumerate(rows):
            by_tar[f"experiment_{c['expt']}/{c['subject']}.tar"].append((int(c["frame_first"]), int(c["frame_last"]), i))
        self.by_tar = {k: np.array(sorted(v)) for k, v in by_tar.items()}
        self.dim = dim

    def __call__(self, tar, frame_num):
        """tar: GazeFlow's clip["tar"] ("frames/experiment_<e>/<subject>.tar") or the index's form without "frames/"."""
        iv = self.by_tar.get(tar[len("frames/"):] if tar.startswith("frames/") else tar)
        if iv is not None:
            j = np.searchsorted(iv[:, 0], frame_num, side="right") - 1
            if j >= 0 and frame_num <= iv[j, 1]:
                return self.emb[iv[j, 2]]
        return torch.zeros(self.dim)


@torch.no_grad()
def predict_heatmaps(cfg, model, images, batch_size, frames="sampled", speech=None):
    """speech: callable clip frame index -> (SPEECH.DIM,) embedding, for models with SPEECH.ENABLE."""
    """GLC heatmaps (T, H, W), probabilities summing to 1 per frame; NaN for frames no window predicted."""
    T, n, s = len(images), cfg.DATA.NUM_FRAMES, cfg.DATA.SAMPLING_RATE
    size = cfg.DATA.TEST_CROP_SIZE
    starts = window_starts_sampled(T, n, s) if frames == "sampled" else window_starts(T, n, s)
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
        if speech is not None:  # second input: the speech embedding at each window's center frame
            inputs.append(torch.stack([speech(min(st + n * s // 2, T - 1)) for st in starts[b0:b0 + batch_size]]).cuda())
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
            j = b0 + b
            if frames == "sampled" and j > 0:  # shifted last window: only frames after the previous window's end
                ok &= pos > starts[j - 1] + s * (n - 1)
            acc[pos[ok]] += hm[b][ok]
            cnt[pos[ok]] += 1
    with np.errstate(invalid="ignore"):
        return acc / cnt[:, None, None]


def interp_frames(path, have):
    """(K, T, 2) path known at frames `have` -> linearly interpolated at every frame (constant past the ends)."""
    t, idx = np.arange(path.shape[1]), np.flatnonzero(have)
    out = np.empty_like(path)
    for k in range(path.shape[0]):
        for d in range(2):
            out[k, :, d] = np.interp(t, idx, path[k, idx, d])
    return out


def heatmap_paths(hm, rng, num_samples):
    """Center of mass (1, T, 2), argmax (1, T, 2) and independent per-frame draws (K, T, 2), in
    crop-normalized units. Frames without a heatmap (NaN) are linearly interpolated."""
    have = np.isfinite(hm).all((1, 2))
    com, peak, draws = _heatmap_paths(hm[have], rng, num_samples)
    full = lambda x: interp_frames(_scatter(x, have), have)
    return full(com), full(peak), full(draws)


def _scatter(x, have):
    out = np.full((x.shape[0], len(have), 2), np.nan)
    out[:, have] = x
    return out


def _heatmap_paths(hm, rng, num_samples):
    T, H, W = hm.shape
    gy, gx = (np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W
    com = np.stack([(hm.sum(1) * gx).sum(-1), (hm.sum(2) * gy).sum(-1)], -1)[None]
    am = hm.reshape(T, -1).argmax(-1)
    peak = np.stack([gx[am % W], gy[am // W]], -1)[None]
    flat = hm.reshape(T, -1)
    cdf = np.cumsum(flat / flat.sum(-1, keepdims=True), -1)
    cell = np.minimum((cdf[:, None, :] < rng.random((T, num_samples, 1))).sum(-1), H * W - 1)  # T,K
    jitter = rng.random((T, num_samples, 2))
    draws = np.stack([(cell % W + jitter[..., 0]) / W, (cell // W + jitter[..., 1]) / H], -1)
    return com, peak, draws.transpose(1, 0, 2)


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
    p.add_argument("--frames", choices=["sampled", "tiled"], default="sampled",
                   help="predict only the model's sampled frames and interpolate (default), or tile windows over every frame")
    p.add_argument("--shard", default="0/1", help="i/n: this process handles every n-th subject tar")
    p.add_argument("--allow-mismatch", action="store_true", help="smoke tests only: allow checkpoint keys "
                   "that do not match the model (missing weights keep their initialization)")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    args = p.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.NUM_GPUS = 1
    shard, n_shards = (int(v) for v in args.shard.split("/"))
    rng = np.random.default_rng(args.seed + shard)
    out = {k: Path(args.out) / k for k in ("com", "peak", "sample")}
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
          f"cfg {args.cfg} ({cfg.DATA.NUM_FRAMES}x{cfg.DATA.SAMPLING_RATE}, frames={args.frames}); ckpt {args.ckpt}", flush=True)

    use_speech = "SPEECH" in cfg and cfg.SPEECH.ENABLE
    speech_lookup = Speech(cfg.SPEECH.DIR, cfg.SPEECH.DIM) if use_speech else None
    if use_speech:
        print(f"[speech] {cfg.SPEECH.DIR}: {len(speech_lookup.emb)} speech clips", flush=True)
    model = build_model(cfg)
    cu.load_checkpoint(args.ckpt, model, data_parallel=False)
    # load_checkpoint is non-strict: refuse a checkpoint that does not match the model key for key (e.g. a
    # speech checkpoint on code without SPEECH, which would silently drop speech_proj)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)["model_state"]
    ck = {k[7:] if k.startswith("module.") else k for k in ck}
    mk = set(model.state_dict())
    missing, unexpected = sorted(mk - ck), sorted(ck - mk)
    if missing or unexpected:
        msg = f"checkpoint/model mismatch: {len(missing)} missing {missing[:5]}, {len(unexpected)} unexpected {unexpected[:5]}"
        if not args.allow_mismatch:
            raise SystemExit(msg)
        print("[warn] " + msg, flush=True)
    model.eval()
    min_side = max(cfg.DATA.TRAIN_JITTER_SCALES[1], cfg.DATA.TEST_CROP_SIZE)

    part_idx = len(list(out["sample"].glob(f"part_{tag}_*.npz")))
    gen = {"com": {}, "peak": {}, "sample": {}}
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
        gen, log = {"com": {}, "peak": {}, "sample": {}}, []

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

        sp = None
        if speech_lookup is not None:
            sp = lambda t, c=clip: speech_lookup(c["tar"], c["frame_first"] + t)
        hm = predict_heatmaps(cfg, model, images, args.batch_size, args.frames, sp)
        x0, y0, cw, ch = crop_geometry(h, w, cfg.DATA.TEST_CROP_SIZE)
        scale = ref_scale(w, h)
        for k, path in zip(("com", "peak", "sample"), heatmap_paths(hm, rng, args.num_samples)):
            gen[k][clip["id"]] = (np.stack([x0 + path[..., 0] * cw, y0 + path[..., 1] * ch], -1) * scale).astype(np.float32)
        log.append(f"{clip['id']}\t{w}x{h}\tT={len(images)}\tpredicted={int(np.isfinite(hm).all((1, 2)).sum())}")

        if len(gen["sample"]) == PART_SIZE:
            flush(i)
    flush(i)


if __name__ == "__main__":
    main()
