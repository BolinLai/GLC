#!/usr/bin/env python3
"""
Hand boxes for every Gazelle frame that has an ROI box (child_roi_bbox or
parent_roi_bbox_child_view non-empty), all splits, using MediaPipe's HandLandmarker
(weights/mediapipe/hand_landmarker.task, up to 4 hands, detection confidence >= 0.3).

Frames are read straight from the tars and downscaled to at most 800 px on the long side.
A hand's box is the min/max of its 21 landmarks, normalized to the frame (x right, y down),
clipped to [0, 1].

Outputs (in --out):
  hands.csv.gz   one row per detected hand: expt, subject, frame_num, hand, x1, y1, x2, y2,
                 score (handedness confidence), handedness (Left/Right as MediaPipe labels it)
  frames.csv.gz  every processed frame with its number of hands (frames with 0 hands included)
"""

import argparse
import collections
import os
import time
from multiprocessing import Pool

import cv2
import ijson
import numpy as np
import pandas as pd

ROOT = "/work2/11913/maxwh/stampede3"
EXPTS = (12, 15, 91, 351)


def frames_with_roi(annotations, splits):
    todo = collections.defaultdict(set)
    for split in splits:
        with open(os.path.join(annotations, f"{split}.json"), "rb") as f:
            for c in ijson.items(f, "item", use_float=True):
                if c["expt_id"] not in EXPTS:
                    continue
                subj = c["subject_dir"].split("\\")[-1]
                for fr in c["frames"]:
                    for key in ("child_roi_bbox", "parent_roi_bbox_child_view"):
                        b = fr[key]
                        if b and any(v != 0 for v in b):
                            todo[(c["expt_id"], subj)].add(fr["frame_num"])
                            break
    return todo


def work(job):
    (expt, subj), frames, model, max_side = job
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.IMAGE,
        num_hands=4, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
    idx = np.load(os.path.join(ROOT, "gazelle/index/tars", str(expt), f"{subj}.npz"))
    fn, off, nb = idx["frame_num"], idx["offset"], idx["nbytes"]
    hands, done = [], []
    with open(os.path.join(ROOT, "gazelle/frames", f"experiment_{expt}", f"{subj}.tar"), "rb") as f:
        for frame in sorted(frames):
            i = int(np.searchsorted(fn, frame))
            if i >= len(fn) or fn[i] != frame:
                continue
            f.seek(off[i])
            img = cv2.imdecode(np.frombuffer(f.read(nb[i]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            s = max_side / max(h, w)
            if s < 1:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1])))
            for k, (lm, hd) in enumerate(zip(res.hand_landmarks, res.handedness)):
                xs, ys = [p.x for p in lm], [p.y for p in lm]
                hands.append((expt, subj, frame, k, *np.clip([min(xs), min(ys), max(xs), max(ys)], 0, 1).round(5).tolist(),
                              round(hd[0].score, 4), hd[0].category_name))
            done.append((expt, subj, frame, len(res.hand_landmarks)))
    det.close()
    return hands, done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", default=f"{ROOT}/gazelle/annotations")
    p.add_argument("--splits", nargs="+", default=["train", "val_chunk", "val_kid", "val_exp"])
    p.add_argument("--model", default=f"{ROOT}/weights/mediapipe/hand_landmarker.task")
    p.add_argument("--out", default=f"{ROOT}/gazelle/hands")
    p.add_argument("--workers", type=int, default=108)
    p.add_argument("--max-side", type=int, default=800)
    p.add_argument("--limit-sessions", type=int, default=0, help="for testing")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    todo = frames_with_roi(args.annotations, args.splits)
    jobs = sorted(todo.items(), key=lambda kv: -len(kv[1]))  # biggest sessions first
    if args.limit_sessions:
        jobs = jobs[-args.limit_sessions:]
    total = sum(len(v) for _, v in jobs)
    print(f"{total:,} frames with an ROI box in {len(jobs)} sessions ({time.time() - t0:.0f}s to list)", flush=True)
    hands, done = [], []
    with Pool(args.workers) as pool:
        for k, (h, d) in enumerate(pool.imap_unordered(work, [(key, fr, args.model, args.max_side) for key, fr in jobs], chunksize=1)):
            hands += h
            done += d
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(jobs)} sessions, {len(done):,} frames, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(hands, columns=["expt", "subject", "frame_num", "hand", "x1", "y1", "x2", "y2", "score", "handedness"]).to_csv(
        os.path.join(args.out, "hands.csv.gz"), index=False)
    d = pd.DataFrame(done, columns=["expt", "subject", "frame_num", "n_hands"])
    d.to_csv(os.path.join(args.out, "frames.csv.gz"), index=False)
    print(f"done: {len(d):,} frames, {len(hands):,} hands, frames with >=1 hand {(d.n_hands > 0).mean():.1%}, {time.time() - t0:.0f}s")
    print(d.groupby("expt").n_hands.agg(frames="size", with_hand=lambda s: (s > 0).mean(), mean_hands="mean").to_string())


if __name__ == "__main__":
    main()
