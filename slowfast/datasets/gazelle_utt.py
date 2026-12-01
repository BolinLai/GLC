#!/usr/bin/env python3
"""
Gazelle dataset_v2: one variable-length window per object-referring utterance (GAZELLE.UTTERANCES).

Reads the index built by dataset_v2/build_glc_index.py: each window is the clip's every-8th
source-video frame, rounded up to an even count (any even length >= 2; V-JEPA's tubelet is 2).
Frames with use=0 (gaps, no gaze, and in validation the round-up frame) get type -1, so the masked KL
loss and the metrics skip them. Training uses the round-up frame when it has gaze (user, 2026-11-30).

Batches come from UtteranceBatchSampler: all clips of one batch, on every GPU, have the same
length, so the model, the DDP gathers and the meters see equal shapes. A batch holds
max(1, GAZELLE.FRAMES_PER_GPU // length) clips per GPU. The last batch of a length is filled with
pad entries (index >= len(dataset)): a real window with every frame masked.

With SPEECH.ENABLE (GLC_vjepa21_speech), the second input is the window's own utterance embedding:
SPEECH.DIR/embeddings.npy row of the clip in SPEECH.DIR/clip_ids.npy (rosetta_speech/speech_for_glc_v2.py).
"""

import math
import os

import numpy as np
import torch
import torch.utils.data

import slowfast.utils.logging as logging

from .gazelle import Gazelle

logger = logging.get_logger(__name__)


class GazelleUtt(Gazelle):
    def __init__(self, cfg, mode, split_name=None):
        super().__init__(cfg, mode, split_name)

    def _construct_loader(self):
        path = os.path.join(self.cfg.GAZELLE.INDEX_DIR, f"{self.split_name}.npz")
        assert os.path.exists(path), f"{path} not found; run dataset_v2/build_glc_index.py"
        d = dict(np.load(path))
        assert not self.cfg.GAZELLE.KL_FIX_LABELS_DIR, "KL_FIX_LABELS_DIR is not supported with UTTERANCES"
        self._win_tar, self._win_start, self._win_len = d["win_tar"], d["win_start"], d["win_len"]
        self._win_clip = d["win_clip"]
        self._frame_num, self._offset, self._nbytes = d["frame_num"], d["offset"], d["nbytes"]
        # Frames in the loss/metrics: utterance frames with gaze (use); in training also the round-up frame
        # when it has gaze (user, 2026-11-30). Validation scores utterance frames only.
        self._use = d["use"].astype(bool)
        extra = d["extra"].astype(bool)
        if self.mode == "train":
            self._use = self._use | (extra & np.isfinite(d["gaze"][:, 0]))
        # Windows without one usable frame (all null gaze) add nothing to loss or metrics; dropping them
        # also guarantees every batch has a scored frame.
        has_use = np.add.reduceat(self._use.astype(np.int64), self._win_start) > 0
        self._n_dropped = int((~has_use).sum())
        self._win_tar, self._win_start = self._win_tar[has_use], self._win_start[has_use]
        self._win_len, self._win_clip = self._win_len[has_use], self._win_clip[has_use]
        self._fix = d["fix"].astype(np.float64) if self.cfg.FIX_HEAD.ENABLE else None
        if self._fix is not None and self.mode != "train":
            self._fix[extra] = -1
        assert not self.cfg.FIX_HEAD.CLIP_LEVEL, "FIX_HEAD.CLIP_LEVEL is not supported with UTTERANCES"
        # Gaze of masked frames: the window's nearest used frame, else the image center, only so the
        # gaze-aware random crop has a position.
        gaze = d["gaze"].astype(np.float64)
        for w in range(len(self._win_len)):
            a, n = self._win_start[w], self._win_len[w]
            g, u = gaze[a:a + n], self._use[a:a + n] & np.isfinite(gaze[a:a + n, 0])
            if u.all():
                continue
            if u.any():
                pos, gap = np.flatnonzero(u), np.flatnonzero(~u)
                for c in range(2):
                    g[gap, c] = np.interp(gap, pos, g[pos, c])
            else:
                g[:] = 0.5
        self._gaze = gaze
        self._labelled = self._use
        self._speech = None
        if self.cfg.SPEECH.ENABLE:
            sdir = self.cfg.SPEECH.DIR
            emb = torch.from_numpy(np.load(os.path.join(sdir, "embeddings.npy")).astype(np.float32))
            assert emb.shape[1] == self.cfg.SPEECH.DIM
            row = {c: i for i, c in enumerate(np.load(os.path.join(sdir, "clip_ids.npy")))}
            missing = [c for c in self._win_clip if c not in row]
            assert not missing, f"{len(missing)} windows have no speech embedding in {sdir}, e.g. {missing[:3]}"
            self._speech = emb[np.array([row[c] for c in self._win_clip])]

        frames_dir = self.cfg.GAZELLE.FRAMES_DIR
        if not frames_dir:
            import json
            with open(os.path.join(self.cfg.GAZELLE.INDEX_DIR, "index.json")) as f:
                frames_dir = json.load(f)["frames_dir"]
        self._tar_paths = [os.path.join(frames_dir, p) for p in d["tar_path"]]
        import cv2
        min_side = max(self.cfg.DATA.TRAIN_JITTER_SCALES[1], self.cfg.DATA.TEST_CROP_SIZE)
        self._tar_imread_flag = []
        for h, w in d["tar_hw"]:
            flag = cv2.IMREAD_COLOR
            for factor, reduced in [(2, cv2.IMREAD_REDUCED_COLOR_2), (4, cv2.IMREAD_REDUCED_COLOR_4), (8, cv2.IMREAD_REDUCED_COLOR_8)]:
                if min(h, w) // factor >= min_side:
                    flag = reduced
            self._tar_imread_flag.append(flag)
        logger.info(
            f"Gazelle utterances {self.mode}/{self.split_name}: {len(self._win_len)} windows, "
            f"{int(self._win_len.sum())} frames, lengths {self._win_len.min()}-{self._win_len.max()}; "
            f"{self._n_dropped} windows without a usable frame dropped"
        )

    @property
    def num_videos(self):
        return len(self._win_len)

    @property
    def lengths(self):
        return self._win_len

    def __getitem__(self, index):
        n = len(self)
        if self.mode != "train":
            return self._get_window(index % n, pad=index >= n)
        for attempt in range(self._num_retries):
            try:
                return self._get_window(index % n, pad=index >= n)
            except Exception as e:
                same = np.flatnonzero(self._win_len == self._win_len[index % n])
                logger.warning(f"Gazelle utt {self.split_name}: window {index % n} failed ({type(e).__name__}: {e}); "
                               f"retry {attempt + 1}/{self._num_retries} with another of the same length")
                index = int(np.random.choice(same))
        raise RuntimeError(f"Gazelle utt {self.split_name}: {self._num_retries} windows in a row failed")

    def _get_window(self, index, pad=False):
        from .ego4d_gaze import Ego4dgaze
        from . import utils as utils

        a, T = self._win_start[index], self._win_len[index]
        idx = a + np.arange(T)
        if self.mode == "train":
            spatial_idx, min_scale, max_scale = -1, *self.cfg.DATA.TRAIN_JITTER_SCALES
            crop_size = self.cfg.DATA.TRAIN_CROP_SIZE
        else:
            spatial_idx = 1
            min_scale = max_scale = crop_size = self.cfg.DATA.TEST_CROP_SIZE
        tar_id = self._win_tar[index]
        tar, flag = self._tar_paths[tar_id], self._tar_imread_flag[tar_id]
        frames = torch.as_tensor(np.stack([self._read_frame(tar, i, flag) for i in idx]))

        label = np.zeros((T, 3 if self._fix is None else 4), np.float64)
        label[:, :2] = self._gaze[idx]
        label[~self._use[idx], 2] = -1
        if self._fix is not None:
            label[:, 3] = self._fix[idx]
        if pad:
            label[:, 2] = -1
            if self._fix is not None:
                label[:, 3] = -1

        frames = utils.tensor_normalize(frames, self.cfg.DATA.MEAN, self.cfg.DATA.STD)
        frames = frames.permute(3, 0, 1, 2)
        frames, label = utils.spatial_sampling(
            frames, gaze_loc=label, spatial_idx=spatial_idx, min_scale=min_scale, max_scale=max_scale,
            crop_size=crop_size, random_horizontal_flip=self.cfg.DATA.RANDOM_FLIP,
            inverse_uniform_sampling=self.cfg.DATA.INV_UNIFORM_SAMPLE,
        )
        frames = utils.pack_pathway_output(self.cfg, frames)
        if self._speech is not None:  # second input: the utterance's sentence embedding
            frames = list(frames) + [self._speech[index]]

        hm = self.cfg.DATA.HEATMAP_SIZE
        label_hm = np.zeros((frames[0].size(1), hm, hm))
        for i in range(label_hm.shape[0]):
            Ego4dgaze._get_gaussian_map(
                label_hm[i], center=(label[i, 0] * hm, label[i, 1] * hm),
                kernel_size=self.cfg.DATA.GAUSSIAN_KERNEL, sigma=-1,
            )
            d_sum = label_hm[i].sum()
            if d_sum == 0:
                label_hm[i] += 1 / (hm * hm)
            elif d_sum != 1:
                label_hm[i] /= d_sum
        label_hm = torch.as_tensor(label_hm).float()
        meta = {"path": tar, "index": self._frame_num[idx].astype(np.int64)}
        return frames, label, label_hm, index, meta


class UtteranceBatchSampler(torch.utils.data.Sampler):
    """Batches of equal-length windows; every rank gets the same length at the same step.

    Global batches (world * per-GPU size) are built per length and, in training, reshuffled every
    epoch with the same seed on all ranks; rank r takes slice r of each. Missing slots in a
    length's last batch are pad indices (len(dataset) + i), which the dataset returns fully masked.
    """

    def __init__(self, lengths, frames_per_gpu, world, rank, shuffle, seed=0):
        self.lengths = np.asarray(lengths)
        self.frames_per_gpu, self.world, self.rank = frames_per_gpu, world, rank
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        self.n = len(self.lengths)
        self._batches = self._build()

    def per_gpu(self, T):
        return max(1, self.frames_per_gpu // int(T))

    def _build(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        batches = []
        for T in np.unique(self.lengths):
            ids = np.flatnonzero(self.lengths == T)
            if self.shuffle:
                ids = rng.permutation(ids)
            b = self.per_gpu(T) * self.world
            nb = math.ceil(len(ids) / b)
            pad = nb * b - len(ids)
            ids = np.concatenate([ids, self.n + ids[np.arange(pad) % len(ids)]])
            batches += list(ids.reshape(nb, b))
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._batches = self._build()

    def __iter__(self):
        for b in self._batches:
            k = len(b) // self.world
            yield [int(i) for i in b[self.rank * k:(self.rank + 1) * k]]

    def __len__(self):
        return len(self._batches)
