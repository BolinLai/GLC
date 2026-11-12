#!/usr/bin/env python3
"""
Gazelle child egocentric gaze dataset.

Reads the index built by tools/gazelle_prep.py: segments of consecutive
frames, with every frame's byte range inside its subject tar. JPEGs are read
straight from the tars, so nothing has to be extracted.

Each segment contributes len // (NUM_FRAMES * SAMPLING_RATE) clips. Val/test
use those non-overlapping windows, centred in the segment; training draws each
clip's start uniformly within its segment.

Label column 2 is the frame type: 0 is a fixation (every labelled frame until
real fixation labels exist), -1 a frame without gaze (a short gap bridged by
gazelle_prep.py). Metrics and, with GAZELLE.MASK_LOSS, the loss only use type-0
frames. Gaze of type -1 frames is linearly interpolated, only so the
gaze-aware random crop has a position to work with.

With FIX_HEAD.ENABLE, label column 3 is the frame's fixation label from
GAZELLE.FIX_LABELS_DIR/<split>.npy (1 fixation, 0 not, -1 unknown), for the
fixation/saccade head. With FIX_HEAD.CLIP_LEVEL every frame of the clip carries the clip's label instead
(0 if any frame of the clip is not a fixation, else 1; -1 if none is labelled).
"""

import os
import time

import cv2
import numpy as np
import torch
import torch.utils.data

import slowfast.utils.logging as logging

from . import utils as utils
from .build import DATASET_REGISTRY
from .ego4d_gaze import Ego4dgaze

logger = logging.get_logger(__name__)


@DATASET_REGISTRY.register()
class Gazelle(torch.utils.data.Dataset):
    def __init__(self, cfg, mode, split_name=None):
        assert mode in ["train", "val", "test"], f"Split '{mode}' not supported for Gazelle"
        assert not cfg.AUG.ENABLE, "RandAug is not supported for Gazelle"
        assert cfg.TEST.NUM_ENSEMBLE_VIEWS == 1 and cfg.TEST.NUM_SPATIAL_CROPS == 1
        self.cfg = cfg
        self.mode = mode
        if split_name is None:
            split_name = {
                "train": cfg.GAZELLE.TRAIN_SPLIT,
                "val": cfg.GAZELLE.VAL_SPLITS[0],
                "test": cfg.GAZELLE.TEST_SPLIT,
            }[mode]
        self.split_name = split_name
        self._num_frames = cfg.DATA.NUM_FRAMES
        self._clip_span = cfg.DATA.NUM_FRAMES * cfg.DATA.SAMPLING_RATE
        self._files = {}
        self._num_retries = 10
        self._construct_loader()

    def _construct_loader(self):
        index_dir = self.cfg.GAZELLE.INDEX_DIR
        path = os.path.join(index_dir, f"{self.split_name}.npz")
        assert os.path.exists(path), f"{path} not found; run tools/gazelle_prep.py"
        d = np.load(path)
        self._seg_tar = d["seg_tar"]
        self._seg_start = d["seg_start"]
        self._seg_len = d["seg_len"]
        self._frame_num = d["frame_num"]
        self._offset = d["offset"]
        self._nbytes = d["nbytes"]
        self._gaze = d["gaze"]
        # Gaps never touch a segment boundary, so interpolating over the flat
        # frame array only ever uses neighbours from the same segment.
        self._labelled = np.isfinite(self._gaze[:, 0])
        self._fix = None
        if self.cfg.FIX_HEAD.ENABLE:
            fix_path = os.path.join(self.cfg.GAZELLE.FIX_LABELS_DIR, f"{self.split_name}.npy")
            assert os.path.exists(fix_path), f"{fix_path} not found; run fixation/scripts/gazelle_fixation_labels.py"
            self._fix = np.load(fix_path)
            assert len(self._fix) == len(self._frame_num), f"{fix_path} does not match the index ({len(self._fix)} vs {len(self._frame_num)} frames)"
        if len(self._gaze) and not self._labelled.all():
            pos = np.flatnonzero(self._labelled)
            gap = np.flatnonzero(~self._labelled)
            self._gaze = self._gaze.copy()
            for c in range(2):
                self._gaze[gap, c] = np.interp(gap, pos, self._gaze[pos, c])

        frames_dir = self.cfg.GAZELLE.FRAMES_DIR
        if not frames_dir:
            import json
            with open(os.path.join(index_dir, "index.json")) as f:
                frames_dir = json.load(f)["frames_dir"]
        self._tar_paths = [os.path.join(frames_dir, p) for p in d["tar_path"]]

        # Decode JPEGs at 1/2, 1/4 or 1/8 size when the short side stays at
        # least as large as any scale the spatial sampling will resize to.
        min_side = max(self.cfg.DATA.TRAIN_JITTER_SCALES[1], self.cfg.DATA.TEST_CROP_SIZE)
        self._tar_imread_flag = []
        for h, w in d["tar_hw"]:
            flag = cv2.IMREAD_COLOR
            for factor, reduced in [(2, cv2.IMREAD_REDUCED_COLOR_2), (4, cv2.IMREAD_REDUCED_COLOR_4), (8, cv2.IMREAD_REDUCED_COLOR_8)]:
                if min(h, w) // factor >= min_side:
                    flag = reduced
            self._tar_imread_flag.append(flag)

        self._speech = None
        if self.cfg.SPEECH.ENABLE:
            sdir = self.cfg.SPEECH.DIR
            self._speech = torch.from_numpy(np.load(os.path.join(sdir, "embeddings.npy")).astype(np.float32))
            self._speech_row = np.load(os.path.join(sdir, f"{self.split_name}_row.npy"))
            assert len(self._speech_row) == len(self._frame_num), f"{sdir}/{self.split_name}_row.npy does not match the index"
            assert self._speech.shape[1] == self.cfg.SPEECH.DIM

        self._construct_clips()
        logger.info(
            f"Gazelle {self.mode}/{self.split_name}: {len(self._clip_seg)} clips of {self._clip_span} frames from "
            f"{len(np.unique(self._clip_seg))}/{len(self._seg_len)} segments, {len(self._tar_paths)} tars"
        )

    def _construct_clips(self):
        # Sampled-frame offsets within a clip, as in decoder.decode.
        self._sample_offsets = torch.linspace(0, self._clip_span - 1, self._num_frames).long().numpy()
        n_clips = self._seg_len // self._clip_span
        self._clip_seg = np.repeat(np.arange(len(n_clips)), n_clips)
        slot = np.arange(len(self._clip_seg)) - np.repeat(np.cumsum(n_clips) - n_clips, n_clips)
        pad = (self._seg_len % self._clip_span) // 2
        self._clip_start = self._seg_start[self._clip_seg] + pad[self._clip_seg] + slot * self._clip_span

    def _read_frame(self, tar, i, flag, retries=6):
        # /work (Lustre) intermittently drops server connections on some nodes;
        # retry with backoff and a fresh file handle rather than kill the run.
        for attempt in range(retries):
            try:
                f = self._files.get(tar)
                if f is None:
                    f = self._files[tar] = open(tar, "rb")
                f.seek(self._offset[i])
                buf = f.read(self._nbytes[i])
                if len(buf) != self._nbytes[i]:
                    raise IOError(f"short read of frame {self._frame_num[i]} in {tar}")
                break
            except OSError as e:
                f = self._files.pop(tar, None)
                if f is not None:
                    f.close()
                if attempt == retries - 1:
                    raise
                logger.warning(f"read failed ({e}); retry {attempt + 1}/{retries - 1}")
                time.sleep(2 ** attempt)
        img = cv2.imdecode(np.frombuffer(buf, np.uint8), flag)
        if img is None:
            raise IOError(f"failed to decode frame {self._frame_num[i]} in {tar}")
        return img[:, :, ::-1]

    def __getitem__(self, index):
        if isinstance(index, tuple):  # short cycle index; not supported
            index, _ = index
        if self.mode != "train":
            return self._get_clip(index)
        # In training, one unreadable/odd clip must not kill a long run: log it
        # and substitute a random other clip, as the original GLC loaders do.
        for attempt in range(self._num_retries):
            try:
                return self._get_clip(index)
            except Exception as e:
                logger.warning(f"Gazelle {self.split_name}: clip {index} failed ({type(e).__name__}: {e}); "
                               f"retry {attempt + 1}/{self._num_retries} with another clip")
                index = np.random.randint(len(self))
        raise RuntimeError(f"Gazelle {self.split_name}: {self._num_retries} clips in a row failed")

    def _get_clip(self, index):
        seg = self._clip_seg[index]
        if self.mode == "train":
            start = self._seg_start[seg] + np.random.randint(self._seg_len[seg] - self._clip_span + 1)
            spatial_idx, min_scale, max_scale = -1, *self.cfg.DATA.TRAIN_JITTER_SCALES
            crop_size = self.cfg.DATA.TRAIN_CROP_SIZE
        else:
            start = self._clip_start[index]
            spatial_idx = 1
            min_scale = max_scale = crop_size = self.cfg.DATA.TEST_CROP_SIZE

        idx = start + self._sample_offsets
        tar_id = self._seg_tar[seg]
        tar, flag = self._tar_paths[tar_id], self._tar_imread_flag[tar_id]
        frames = torch.as_tensor(np.stack([self._read_frame(tar, i, flag) for i in idx]))

        # x, y, type (0 = fixation, -1 = no gaze)[, fixation label (1 fixation, 0 not, -1 unknown)]
        label = np.zeros((self._num_frames, 3 if self._fix is None else 4), np.float64)
        label[:, :2] = self._gaze[idx]
        label[~self._labelled[idx], 2] = -1
        if self._fix is not None:
            label[:, 3] = self._fix[idx]
            if self.cfg.FIX_HEAD.CLIP_LEVEL:  # saccade if any looked-at frame is not a fixation
                w = self._fix[start:start + self._clip_span] if self.cfg.FIX_HEAD.CLIP_LABEL == "span" else self._fix[idx]
                label[:, 3] = 0 if (w == 0).any() else (1 if (w == 1).any() else -1)

        frames = utils.tensor_normalize(frames, self.cfg.DATA.MEAN, self.cfg.DATA.STD)
        frames = frames.permute(3, 0, 1, 2)  # T H W C -> C T H W
        frames, label = utils.spatial_sampling(
            frames,
            gaze_loc=label,
            spatial_idx=spatial_idx,
            min_scale=min_scale,
            max_scale=max_scale,
            crop_size=crop_size,
            random_horizontal_flip=self.cfg.DATA.RANDOM_FLIP,
            inverse_uniform_sampling=self.cfg.DATA.INV_UNIFORM_SAMPLE,
        )
        frames = utils.pack_pathway_output(self.cfg, frames)
        if self._speech is not None:  # second input: the speech embedding of the clip's center frame
            row = self._speech_row[start + self._clip_span // 2]
            frames = list(frames) + [self._speech[row] if row >= 0 else torch.zeros(self.cfg.SPEECH.DIM)]

        hm = self.cfg.DATA.HEATMAP_SIZE  # crop / 4 for the MViT model at 256
        label_hm = np.zeros((frames[0].size(1), hm, hm))
        for i in range(label_hm.shape[0]):
            Ego4dgaze._get_gaussian_map(
                label_hm[i], center=(label[i, 0] * label_hm.shape[2], label[i, 1] * label_hm.shape[1]),
                kernel_size=self.cfg.DATA.GAUSSIAN_KERNEL, sigma=-1,
            )
            d_sum = label_hm[i].sum()
            if d_sum == 0:  # gaze may be outside the image
                label_hm[i] += 1 / (label_hm.shape[1] * label_hm.shape[2])
            elif d_sum != 1:  # gaze may be right at the edge of image
                label_hm[i] /= d_sum
        label_hm = torch.as_tensor(label_hm).float()

        meta = {"path": tar, "index": self._frame_num[idx].astype(np.int64)}
        return frames, label, label_hm, index, meta

    def __len__(self):
        return self.num_videos

    @property
    def num_videos(self):
        return len(self._clip_seg)
