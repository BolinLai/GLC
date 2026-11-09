#!/usr/bin/env python3
"""
Run a trained GLC checkpoint over Gazelle splits and cache every prediction.

Per split, writes to OUT/<split>/:
  heatmaps.npy   (only with --save-heatmaps)
                 float16 [clips, 64 frames, 64, 64]: the model's per-frame gaze
                 distribution (frame_softmax, temperature 2, as in training/eval)
                 over the 256x256 centre crop the model sees (short side resized
                 to 256, then centre-cropped). Row-major: [clip, t, y, x].
  frames.csv.gz  one row per clip frame:
                   clip, t, expt, kid, trial, tar, frame_num, label_type
                   (0 = fixation/labelled, -1 = bridged gap without gaze),
                   img_w, img_h (original frame size),
                   crop_x0, crop_y0, crop_w, crop_h (crop in original pixels),
                   gt_x, gt_y (ground-truth gaze, normalized to the full frame;
                   NaN for gap frames),
                   pred_x, pred_y (heatmap argmax), pred_com_x, pred_com_y
                   (heatmap centre of mass), all normalized to the full frame,
                   pred_peak (max heatmap probability)
                 with FIX_HEAD.ENABLE also pred_fix (the fixation head's probability)
                 and fix_label (1 fixation, 0 not, -1 unknown)
  metrics.json   F1/recall/precision/AUC as in training (GazeEvalMeter), for
                 the split and per experiment; with FIX_HEAD.ENABLE also the fixation
                 head's metrics (FixationMeter) under "fixation".

With --interp-span (for models that sample a strided subset of the clip, e.g. 8x8), frames.csv.gz
has a row for every frame of the clip span instead, with t the frame's offset in the span and
pred_*/pred_peak linearly interpolated in time between the sampled frames.

Usage:
  python tools/gazelle_predict.py --cfg configs/Gazelle/MVIT_B_16x4_CONV.yaml \
      --ckpt CKPT --out OUT --splits val_chunk val_kid val_exp [cfg overrides...]
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import torch

import slowfast.utils.checkpoint as cu
import slowfast.utils.logging as logging
from slowfast.config.defaults import get_cfg
from slowfast.datasets.gazelle import Gazelle
from slowfast.models import build_model
from slowfast.utils.meters import FixationMeter, GazeEvalMeter
from slowfast.utils.utils import frame_softmax

logger = logging.get_logger(__name__)


def crop_geometry(h, w, size):
    """Original-pixel crop seen by the model in val/test (see spatial_sampling)."""
    if w >= h:
        new_h, new_w = size, int(math.floor(w / h * size))
    else:
        new_h, new_w = int(math.floor(h / w * size)), size
    x_off, y_off = math.ceil((new_w - size) / 2), math.ceil((new_h - size) / 2)
    sx, sy = w / new_w, h / new_h  # original pixels per resized pixel
    return x_off * sx, y_off * sy, size * sx, size * sy


def predict_split(cfg, model, split, out_dir, num_workers, save_heatmaps=False, interp_span=False):
    ds = Gazelle(cfg, "test", split_name=split)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.TEST.BATCH_SIZE, shuffle=False,
                                         num_workers=num_workers, pin_memory=True)
    os.makedirs(out_dir, exist_ok=True)
    n, T = len(ds), cfg.DATA.NUM_FRAMES
    hs = cfg.DATA.TEST_CROP_SIZE // 4
    heatmaps = np.lib.format.open_memmap(os.path.join(out_dir, "heatmaps.npy"), mode="w+",
                                         dtype=np.float16, shape=(n, T, hs, hs)) if save_heatmaps else None
    index_npz = np.load(os.path.join(cfg.GAZELLE.INDEX_DIR, f"{split}.npz"))
    seg_expt, seg_kid, seg_trial, tar_hw = (index_npz[k] for k in ("seg_expt", "seg_kid", "seg_trial", "tar_hw"))

    meters = {"all": GazeEvalMeter(len(loader), cfg, split)}
    fix_meter = FixationMeter(split, "val") if cfg.FIX_HEAD.ENABLE else None
    rows = []
    grid = (np.arange(hs) + 0.5) / hs  # heatmap cell centres in crop-normalized units
    with torch.no_grad():
        for it, (inputs, labels, labels_hm, index, meta) in enumerate(loader):
            inputs = [x.cuda(non_blocking=True) for x in inputs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.TRAIN.MIXED_PRECISION):
                preds = model(inputs)
            fix_prob = None
            if cfg.FIX_HEAD.ENABLE:
                preds, fix_logits = preds
                fix_meter.update(fix_logits.float().cpu(), labels[:, :, 3])
                fix_prob = torch.sigmoid(fix_logits.float()).cpu().numpy()  # B,T
            preds = frame_softmax(preds.float(), temperature=2)  # B,1,T,H,W

            # Metrics exactly as in eval_epoch (min-max rescaled heatmaps).
            pr = preds.view(preds.size()[:-2] + (-1,))
            pr = (pr - pr.min(-1, keepdim=True)[0]) / (pr.max(-1, keepdim=True)[0] - pr.min(-1, keepdim=True)[0] + 1e-6)
            pr = pr.view(preds.size()).cpu()
            labels_c, labels_hm_c = labels.float(), labels_hm
            expts = seg_expt[ds._clip_seg[index.numpy()]]
            meters["all"].update_stats(pr, labels_hm_c, labels_c, dataset="gazelle")
            for e in np.unique(expts):
                m = torch.as_tensor(expts == e)
                meters.setdefault(f"expt_{e}", GazeEvalMeter(0, cfg, f"{split}/expt_{e}")).update_stats(
                    pr[m], labels_hm_c[m], labels_c[m], dataset="gazelle")

            hm = preds[:, 0].cpu().numpy()  # B,T,H,W probabilities
            idx = index.numpy()
            if heatmaps is not None:
                heatmaps[idx] = hm.astype(np.float16)
            flat = hm.reshape(hm.shape[0], T, -1)
            am = flat.argmax(-1)
            ay, ax = grid[am // hs], grid[am % hs]
            cy = (hm.sum(-1) * grid).sum(-1)  # centre of mass (probabilities sum to 1)
            cx = (hm.sum(-2) * grid).sum(-1)
            for b, ci in enumerate(idx):
                seg = ds._clip_seg[ci]
                h, w = tar_hw[ds._seg_tar[seg]]
                x0, y0, cw, ch = crop_geometry(h, w, cfg.DATA.TEST_CROP_SIZE)
                fidx = ds._clip_start[ci] + ds._sample_offsets
                gt = ds._gaze[fidx]
                lab = ds._labelled[fidx]
                to_x = lambda u: (x0 + u * cw) / w
                to_y = lambda v: (y0 + v * ch) / h
                p = np.stack([ax[b], ay[b], cx[b], cy[b], flat[b].max(-1)], 1)  # T,5 at the sampled frames
                if fix_prob is not None:
                    p = np.concatenate([p, fix_prob[b][:, None]], 1)
                if interp_span:  # every frame of the span, predictions interpolated between sampled frames
                    ts = np.arange(ds._clip_span)
                    p = np.stack([np.interp(ts, ds._sample_offsets, p[:, k]) for k in range(p.shape[1])], 1)
                    fidx = ds._clip_start[ci] + ts
                    gt, lab = ds._gaze[fidx], ds._labelled[fidx]
                else:
                    ts = range(T)
                for t in ts:
                    rows.append((ci, t, seg_expt[seg], seg_kid[seg], seg_trial[seg], meta["path"][b].split("frames/")[-1],
                                 int(ds._frame_num[fidx[t]]), 0 if lab[t] else -1, w, h, x0, y0, cw, ch,
                                 gt[t, 0] if lab[t] else np.nan, gt[t, 1] if lab[t] else np.nan,
                                 to_x(p[t, 0]), to_y(p[t, 1]), to_x(p[t, 2]), to_y(p[t, 3]), p[t, 4])
                                + ((p[t, 5], int(ds._fix[fidx[t]])) if fix_prob is not None else ()))
            if (it + 1) % 50 == 0:
                logger.info(f"{split}: {it + 1}/{len(loader)} batches")
    if heatmaps is not None:
        heatmaps.flush()

    cols = ["clip", "t", "expt", "kid", "trial", "tar", "frame_num", "label_type", "img_w", "img_h",
            "crop_x0", "crop_y0", "crop_w", "crop_h", "gt_x", "gt_y", "pred_x", "pred_y",
            "pred_com_x", "pred_com_y", "pred_peak"] + (["pred_fix", "fix_label"] if fix_meter is not None else [])
    df = pd.DataFrame(rows, columns=cols).sort_values(["clip", "t"])
    df.to_csv(os.path.join(out_dir, "frames.csv.gz"), index=False, float_format="%.5g")
    metrics = {k: m.get_epoch_stats() for k, m in meters.items()}
    if fix_meter is not None:
        metrics["fixation"] = fix_meter.stats()
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    logger.info(f"{split}: {json.dumps(metrics['all'], default=float)}")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["val_chunk", "val_kid", "val_exp"])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--save-heatmaps", action="store_true", help="also write the full per-frame heatmaps (~0.5 MB/clip)")
    p.add_argument("--interp-span", action="store_true",
                   help="write every frame of each clip span, predictions interpolated between sampled frames")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    args = p.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.NUM_GPUS = 1
    os.makedirs(args.out, exist_ok=True)
    logging.setup_logging(args.out)
    logger.info(f"checkpoint {args.ckpt}; index {cfg.GAZELLE.INDEX_DIR}")

    model = build_model(cfg)
    cu.load_checkpoint(args.ckpt, model, data_parallel=False)
    model.eval()
    for split in args.splits:
        predict_split(cfg, model, split, os.path.join(args.out, split), args.workers, args.save_heatmaps, args.interp_span)


if __name__ == "__main__":
    main()
