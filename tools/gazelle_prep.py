#!/usr/bin/env python3
"""
Build the Gazelle index consumed by slowfast/datasets/gazelle.py.

Step 1 indexes every per-subject frame tar (member byte offsets + image size),
cached by tar size/mtime so re-runs only scan new or changed tars. Tars without
a valid end-of-archive marker (e.g. still being copied) are skipped.

Step 2 turns each annotation split into segments of consecutive frames: within
a split, all chunks of the same subject and trial are merged. A frame is
labelled if its gaze is non-null and its image is in the tar. Consecutive
labelled frames stay in one segment across a gap of up to --max-gap frames
(null gaze or missing annotation) if every gap frame has an image; gap frames
are kept with NaN gaze, as model input whose loss is masked. Longer gaps, or
gaps with missing images, start a new segment.

Usage:
    python tools/gazelle_prep.py --annotations /path/gazelle/annotations \
        --frames /path/gazelle/frames --out /path/gazelle/index
"""

import argparse
import glob
import json
import os
import re
import tarfile
from collections import defaultdict
from multiprocessing import Pool

import cv2
import ijson
import numpy as np

IMG_RE = re.compile(r"img_(\d+)\.jpg$")
SPLITS = ["train", "val_chunk", "val_kid", "val_exp"]


def tar_key(expt_id, subject):
    return f"{expt_id}/{subject}"


def index_tar(args):
    """Return (key, record or None, message)."""
    path, cache_path = args
    st = os.stat(path)
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if int(cached["size"]) == st.st_size and int(cached["mtime"]) == int(st.st_mtime):
            return cache_path, "cached"

    # A complete tar ends with at least two zero blocks after the last member.
    with open(path, "rb") as f:
        f.seek(max(st.st_size - 1024, 0))
        if st.st_size < 1024 or f.read(1024) != b"\0" * 1024:
            return None, "incomplete (no end-of-archive marker)"

    frame_nums, offsets, sizes = [], [], []
    try:
        with tarfile.open(path, "r:") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                mt = IMG_RE.search(m.name)
                if mt:
                    frame_nums.append(int(mt.group(1)))
                    offsets.append(m.offset_data)
                    sizes.append(m.size)
    except (tarfile.TarError, OSError) as e:
        return None, f"unreadable ({e})"
    if not frame_nums:
        return None, "no img_*.jpg members"
    end = max(o + s for o, s in zip(offsets, sizes))
    if end > st.st_size:
        return None, "truncated"

    order = np.argsort(frame_nums)
    frame_nums = np.asarray(frame_nums, np.int64)[order]
    offsets = np.asarray(offsets, np.int64)[order]
    sizes = np.asarray(sizes, np.int64)[order]

    # Image size from the first and middle frame; they must agree.
    shapes = set()
    with open(path, "rb") as f:
        for i in {0, len(order) // 2}:
            f.seek(offsets[i])
            img = cv2.imdecode(np.frombuffer(f.read(sizes[i]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None, f"undecodable frame {frame_nums[i]}"
            shapes.add(img.shape[:2])
    if len(shapes) != 1:
        return None, f"inconsistent image sizes {shapes}"
    (height, width), = shapes

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, size=st.st_size, mtime=int(st.st_mtime), frame_num=frame_nums,
             offset=offsets, nbytes=sizes, height=height, width=width)
    os.replace(tmp, cache_path)
    return cache_path, "indexed"


def build_tar_index(frames_dir, out_dir, workers):
    jobs = []
    for path in sorted(glob.glob(os.path.join(frames_dir, "experiment_*", "*.tar"))):
        expt = os.path.basename(os.path.dirname(path)).split("_", 1)[1]
        subject = os.path.basename(path)[:-4]
        jobs.append((tar_key(expt, subject), path, os.path.join(out_dir, "tars", expt, subject + ".npz")))

    with Pool(workers) as pool:
        results = pool.map(index_tar, [(p, c) for _, p, c in jobs], chunksize=1)

    tars, status = {}, defaultdict(int)
    for (key, path, _), (cache_path, msg) in zip(jobs, results):
        status[msg.split(" ")[0]] += 1
        if cache_path is None:
            print(f"  skip {path}: {msg}")
            continue
        d = np.load(cache_path)
        tars[key] = dict(
            rel_path=os.path.relpath(path, frames_dir),
            frame_num=d["frame_num"], offset=d["offset"], nbytes=d["nbytes"],
            height=int(d["height"]), width=int(d["width"]),
        )
    print(f"tars: {len(jobs)} found, {dict(status)}")
    return tars


def build_split(split, annotations_dir, tars, max_gap, gaze_frames):
    # Merge all chunks of one subject trial within this split. Streamed, since
    # train.json is ~1 GB; only compact per-chunk arrays are kept.
    groups = defaultdict(list)
    with open(os.path.join(annotations_dir, f"{split}.json"), "rb") as f:
        for c in ijson.items(f, "item", use_float=True):
            subject = c["subject_dir"].replace("\\", "/").rstrip("/").split("/")[-1]
            frames = c["frames"]
            groups[(c["expt_id"], subject, c["trial_id"])].append((
                c["kid_id"],
                np.array([fr["frame_num"] for fr in frames], np.int64),
                np.array([np.nan if fr["gaze_x"] is None else fr["gaze_x"] for fr in frames], np.float64),
                np.array([np.nan if fr["gaze_y"] is None else fr["gaze_y"] for fr in frames], np.float64),
            ))

    tar_names = sorted({tar_key(e, s) for e, s, _ in groups if tar_key(e, s) in tars})
    tar_id = {k: i for i, k in enumerate(tar_names)}

    st = defaultdict(int)
    seg_tar, seg_start, seg_len, seg_expt, seg_kid, seg_trial = [], [], [], [], [], []
    out_fn, out_off, out_nb, out_gaze = [], [], [], []
    n_out = 0
    for (expt, subject, trial), cs in sorted(groups.items()):
        fn, gx, gy = (np.concatenate([c[i] for c in cs]) for i in (1, 2, 3))
        st["frames"] += len(fn)
        key = tar_key(expt, subject)
        if key not in tars:
            st["dropped_no_tar"] += len(fn)
            continue
        t = tars[key]

        order = np.argsort(fn, kind="stable")
        fn, gx, gy = fn[order], gx[order], gy[order]
        dup = np.r_[False, fn[1:] == fn[:-1]]
        st["dropped_duplicate"] += int(dup.sum())
        fn, gx, gy = fn[~dup], gx[~dup], gy[~dup]

        null = ~(np.isfinite(gx) & np.isfinite(gy))
        in_tar = np.isin(fn, t["frame_num"])
        st["null_gaze"] += int(null.sum())
        st["labelled_missing_image"] += int((~null & ~in_tar).sum())
        labelled = fn[~null & in_tar]
        if len(labelled) == 0:
            continue
        # Gaze pixels are normally in the image's own frame; --gaze-frame overrides
        # that per image size (e.g. 720p frames whose gaze was exported in 640x480).
        gh, gw = gaze_frames.get((t["height"], t["width"]), (t["height"], t["width"]))
        gaze = dict(zip(fn[~null].tolist(), zip(gx[~null] / gw, gy[~null] / gh)))

        # Join labelled frames across short gaps whose images all exist.
        gap = np.diff(labelled) - 1
        bridge = gap <= max_gap
        for i in np.flatnonzero(bridge & (gap > 0)):
            missing = np.arange(labelled[i] + 1, labelled[i + 1])
            bridge[i] = np.isin(missing, t["frame_num"]).all()
        breaks = np.flatnonzero(~bridge) + 1
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(labelled)]):
            seg_fn = np.arange(labelled[a], labelled[b - 1] + 1)
            pos = np.searchsorted(t["frame_num"], seg_fn)
            seg_gaze = np.full((len(seg_fn), 2), np.nan)
            lab = np.isin(seg_fn, labelled)
            seg_gaze[lab] = [gaze[f] for f in seg_fn[lab].tolist()]
            st["gap_frames"] += int((~lab).sum())
            seg_tar.append(tar_id[key]); seg_start.append(n_out); seg_len.append(len(seg_fn))
            seg_expt.append(expt); seg_kid.append(cs[0][0]); seg_trial.append(trial)
            n_out += len(seg_fn)
            out_fn.append(seg_fn)
            out_off.append(t["offset"][pos])
            out_nb.append(t["nbytes"][pos])
            out_gaze.append(seg_gaze)

    cat = lambda xs, dt, shape=(0,): np.concatenate(xs).astype(dt) if xs else np.zeros(shape, dt)
    index = dict(
        tar_path=np.array([tars[k]["rel_path"] for k in tar_names]),
        tar_hw=np.array([[tars[k]["height"], tars[k]["width"]] for k in tar_names], np.int32).reshape(-1, 2),
        seg_tar=np.array(seg_tar, np.int32), seg_start=np.array(seg_start, np.int64),
        seg_len=np.array(seg_len, np.int64), seg_expt=np.array(seg_expt, np.int32),
        seg_kid=np.array(seg_kid, np.int64), seg_trial=np.array(seg_trial, np.int32),
        frame_num=cat(out_fn, np.int32), offset=cat(out_off, np.int64),
        nbytes=cat(out_nb, np.int32), gaze=cat(out_gaze, np.float32, (0, 2)),
    )
    st["segment_frames"] = int(n_out)
    st["segments"] = len(seg_len)
    return index, dict(st)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=SPLITS)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-gap", type=int, default=3,
                   help="longest run of unlabelled frames bridged inside a segment")
    p.add_argument("--gaze-frame", action="append", default=[], metavar="HxW=HxW",
                   help="gaze of images sized HxW is in the second HxW frame, e.g. 720x1280=640x480 "
                        "(height x width); repeatable")
    p.add_argument("--clip-frames", type=int, default=64,
                   help="only used for the report: NUM_FRAMES * SAMPLING_RATE")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tars = build_tar_index(args.frames, args.out, args.workers)

    gaze_frames = {}
    for spec in args.gaze_frame:
        img, frame = (tuple(int(v) for v in side.split("x")) for side in spec.split("="))
        gaze_frames[img] = frame
    report = {"frames_dir": os.path.abspath(args.frames), "max_gap": args.max_gap,
              "gaze_frame": args.gaze_frame, "splits": {}}
    for split in args.splits:
        index, st = build_split(split, args.annotations, tars, args.max_gap, gaze_frames)
        lens = index["seg_len"]
        st["clips_upper_bound"] = int((lens // args.clip_frames).sum())
        st["frames_in_clip_segments"] = int(lens[lens >= args.clip_frames].sum())
        np.savez(os.path.join(args.out, f"{split}.npz"), **index)
        report["splits"][split] = st
        print(f"{split}: " + ", ".join(f"{k}={v}" for k, v in st.items()))

    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
