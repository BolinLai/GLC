#!/usr/bin/env python3
"""
Speech-to-gaze-video alignment with CLIP text embeddings and GLC (Ego4D) visual embeddings.

Stages (run in order; each caches its output in --out):

  text     CLIP text embeddings (openai/clip-vit-large-patch14, projected 768-d, unnormalized)
           for every line of every speech_<id>.txt transcript (lines.parquet-like npz + csv),
           and for "windows": 2.5 s windows (75 frames at 30 fps) of the sessions that also have
           video in Gazelle, each holding all utterances that overlap it, merged in time order.
           Window k of a session covers system time [30 + 2.5k, 30 + 2.5(k+1)) s, the clock of
           *_system-time.txt and of the annotation timestamps (frame n is at (n - 1)/30 + 30 s).
           Windows need >= --min-frames of their 75 frames in the session tar.
  visual   GLC with the original Ego4D weights (configs/Ego4d, 8 frames), frozen. Each window
           gives 8 frames evenly spread over it (nearest frame present in the tar), preprocessed
           as GLC's val/test (short side 256, centre crop 256). Embeddings are the encoder's final
           normalized tokens (1536-d): the global token and the mean over the 4x8x8 patch tokens.
  project  A linear map (text 768 -> visual 1536, with bias) trained with CLIP's symmetric
           contrastive loss on cached pairs; visual embeddings are centred on the training mean
           and L2-normalized, text embeddings L2-normalized. Sessions (one child each) are split
           80/10/10 into train/val/test; early stopping on val loss; retrieval reported on test.
"""

import argparse
import glob
import json
import math
import os
import re
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

WINDOW_S, FPS, SYS_OFFSET = 2.5, 30, 30.0
CLIP_NAME = "openai/clip-vit-large-patch14"


# ---------------------------------------------------------------------------- text
def read_transcript(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        text = " ".join(p.strip() for p in parts[2:]).strip()
        if text:
            rows.append((a, b, text))
    return rows


@torch.no_grad()
def clip_embed(texts, batch=256):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
    model = CLIPTextModelWithProjection.from_pretrained(CLIP_NAME).eval()
    out, truncated = [], []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        full = tok(chunk, padding=False, truncation=False)["input_ids"]
        truncated += [len(ids) > tok.model_max_length for ids in full]
        enc = tok(chunk, padding=True, truncation=True, max_length=tok.model_max_length, return_tensors="pt")
        out.append(model(**enc).text_embeds.float().numpy())
    return np.concatenate(out), np.array(truncated)


def stage_text(args):
    # Every line of every human transcript (speech_<id>.txt), any experiment.
    lines = []
    for f in sorted(glob.glob(os.path.join(args.speech_root, "experiment_*", "__*", "speech_transcription_p", "speech_*.txt"))):
        m = re.fullmatch(r"speech_(\d+)\.txt", os.path.basename(f))
        if not m:
            continue
        sess_dir = f.split(os.sep)[-3]
        expt = f.split(os.sep)[-4].split("_", 1)[1]
        sys_f = f.replace(".txt", "_system-time.txt")
        raw, sys_rows = read_transcript(f), read_transcript(sys_f) if os.path.exists(sys_f) else None
        for i, (a, b, text) in enumerate(raw):
            sa, sb = (sys_rows[i][0], sys_rows[i][1]) if sys_rows and len(sys_rows) == len(raw) else (np.nan, np.nan)
            lines.append(dict(expt=expt, session=sess_dir, line=i, start=a, end=b, sys_start=sa, sys_end=sb, text=text))
    lines = pd.DataFrame(lines)
    emb, trunc = clip_embed(lines.text.tolist())
    lines["truncated"] = trunc
    lines.to_csv(os.path.join(args.out, "lines.csv.gz"), index=False)
    np.save(os.path.join(args.out, "lines_text_emb.npy"), emb.astype(np.float32))
    print(f"lines: {len(lines)} from {lines.session.nunique()} sessions in {lines.expt.nunique()} experiments")

    # 2.5 s windows with merged utterances, for sessions with video.
    have = {(d.split("_")[1], f[:-4]) for d in os.listdir(args.frames_dir) for f in os.listdir(os.path.join(args.frames_dir, d))
            if f.endswith(".tar")}
    wins = []
    for (expt, sess), g in lines.dropna(subset=["sys_start"]).groupby(["expt", "session"]):
        if (expt, sess) not in have:
            continue
        frame_nums = np.load(os.path.join(args.tar_index, expt, f"{sess}.npz"))["frame_num"]
        ftime = (frame_nums - 1) / FPS + SYS_OFFSET
        g = g.sort_values("sys_start")
        ks = set()
        for a, b in zip(g.sys_start, g.sys_end):
            ks.update(range(int((a - SYS_OFFSET) // WINDOW_S), int((max(b, a) - SYS_OFFSET) // WINDOW_S) + 1))
        for k in sorted(ks):
            lo, hi = SYS_OFFSET + WINDOW_S * k, SYS_OFFSET + WINDOW_S * (k + 1)
            n_frames = int(((ftime >= lo) & (ftime < hi)).sum())
            if n_frames < args.min_frames:
                continue
            u = g[(g.sys_start < hi) & (g.sys_end > lo)]
            if u.empty:
                continue
            wins.append(dict(expt=expt, session=sess, window=k, t_start=lo, t_end=hi,
                             frame_start=int(round((lo - SYS_OFFSET) * FPS)) + 1, n_frames_in_tar=n_frames,
                             n_utterances=len(u), line_ids=" ".join(map(str, u.line)), text=" ".join(u.text)))
    wins = pd.DataFrame(wins)
    emb, trunc = clip_embed(wins.text.tolist())
    wins["truncated"] = trunc
    wins.to_csv(os.path.join(args.out, "windows.csv.gz"), index=False)
    np.save(os.path.join(args.out, "windows_text_emb.npy"), emb.astype(np.float32))
    print(f"windows: {len(wins)} from {wins.session.nunique()} sessions; {wins.truncated.mean():.1%} truncated at 77 tokens; "
          f"utterances per window mean {wins.n_utterances.mean():.2f}")


# ---------------------------------------------------------------------------- visual
class WindowFrames(torch.utils.data.Dataset):
    def __init__(self, wins, frames_dir, tar_index, num_frames=8, crop=256):
        self.wins, self.frames_dir, self.tar_index, self.T, self.crop = wins.reset_index(drop=True), frames_dir, tar_index, num_frames, crop
        self.idx = {}

    def _tar(self, expt, sess):
        key = (expt, sess)
        if key not in self.idx:
            d = np.load(os.path.join(self.tar_index, str(expt), f"{sess}.npz"))
            self.idx[key] = (d["frame_num"], d["offset"], d["nbytes"], int(d["height"]), int(d["width"]))
        return self.idx[key]

    def __len__(self):
        return len(self.wins)

    def __getitem__(self, i):
        w = self.wins.iloc[i]
        fn, off, nb, h, wd = self._tar(w.expt, w.session)
        targets = w.frame_start + np.linspace(0, WINDOW_S * FPS - 1, self.T)
        lo, hi = w.frame_start, w.frame_start + int(WINDOW_S * FPS)
        avail = np.flatnonzero((fn >= lo) & (fn < hi))
        pick = avail[np.abs(fn[avail][None, :] - targets[:, None]).argmin(1)]
        flag = cv2.IMREAD_REDUCED_COLOR_4 if min(h, wd) // 4 >= self.crop else (
            cv2.IMREAD_REDUCED_COLOR_2 if min(h, wd) // 2 >= self.crop else cv2.IMREAD_COLOR)
        imgs = []
        with open(os.path.join(self.frames_dir, f"experiment_{w.expt}", f"{w.session}.tar"), "rb") as f:
            for j in pick:
                f.seek(off[j])
                imgs.append(cv2.imdecode(np.frombuffer(f.read(nb[j]), np.uint8), flag)[:, :, ::-1])
        x = torch.as_tensor(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0  # T,3,H,W
        H, W = x.shape[-2:]
        nh, nw = (self.crop, int(math.floor(W / H * self.crop))) if W >= H else (int(math.floor(H / W * self.crop)), self.crop)
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        y0, x0 = math.ceil((nh - self.crop) / 2), math.ceil((nw - self.crop) / 2)
        x = x[:, :, y0:y0 + self.crop, x0:x0 + self.crop]
        x = (x - 0.45) / 0.225
        return x.permute(1, 0, 2, 3).contiguous(), i  # 3,T,H,W


class _Stop(Exception):
    pass


@torch.no_grad()
def stage_visual(args):
    from slowfast.config.defaults import get_cfg
    from slowfast.models import build_model
    import slowfast.utils.checkpoint as cu
    torch.set_num_threads(args.threads)
    wins = pd.read_csv(os.path.join(args.out, "windows.csv.gz"))
    cfg = get_cfg()
    cfg.merge_from_file(args.ego4d_cfg)
    cfg.NUM_GPUS = 0
    model = build_model(cfg).eval()
    cu.load_checkpoint(args.ego4d_ckpt, model, data_parallel=False)
    captured = {}

    def hook(_, __, out):
        captured["x"] = out
        raise _Stop

    model.norm.register_forward_hook(hook)  # encoder output; the decoder is never run
    loader = torch.utils.data.DataLoader(WindowFrames(wins, args.frames_dir, args.tar_index, cfg.DATA.NUM_FRAMES,
                                                      cfg.DATA.TEST_CROP_SIZE),
                                         batch_size=args.batch, num_workers=args.workers)
    g_emb = np.zeros((len(wins), 1536), np.float32)
    p_emb = np.zeros((len(wins), 1536), np.float32)
    t0 = time.time()
    for it, (x, idx) in enumerate(loader):
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                model([x])
        except _Stop:
            pass
        tokens = captured["x"].float()  # B, 1 + T'*H'*W', 1536; token 0 is the global token
        g_emb[idx.numpy()] = tokens[:, 0].numpy()
        p_emb[idx.numpy()] = tokens[:, 1:].mean(1).numpy()
        if (it + 1) % 20 == 0:
            done = (it + 1) * args.batch
            print(f"visual: {done}/{len(wins)} windows, {done / (time.time() - t0):.1f} windows/s", flush=True)
    np.save(os.path.join(args.out, "windows_visual_global.npy"), g_emb)
    np.save(os.path.join(args.out, "windows_visual_patchmean.npy"), p_emb)
    print(f"visual: {len(wins)} windows in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------- projection
def retrieval(sim):
    """sim[i, j]: text i vs visual j; the true pair is the diagonal."""
    ranks = (sim > sim.diag()[:, None]).sum(1) + 1
    n = sim.shape[0]
    return {"n": n, "R@1": (ranks <= 1).float().mean().item(), "R@5": (ranks <= 5).float().mean().item(),
            "R@10": (ranks <= 10).float().mean().item(), "median_rank": ranks.float().median().item(),
            "chance_R@10": min(10 / n, 1.0), "chance_median_rank": (n + 1) / 2}


def stage_project(args):
    torch.manual_seed(0)
    wins = pd.read_csv(os.path.join(args.out, "windows.csv.gz"))
    X = torch.as_tensor(np.load(os.path.join(args.out, "windows_text_emb.npy")))
    sessions = np.array(sorted(wins.session.unique()))
    rng = np.random.RandomState(0)
    rng.shuffle(sessions)
    n = len(sessions)
    split_of = {s: ("train" if i < 0.8 * n else "val" if i < 0.9 * n else "test") for i, s in enumerate(sessions)}
    split = wins.session.map(split_of).to_numpy()
    results = {"split_sessions": {k: int((np.array(list(split_of.values())) == k).sum()) for k in ("train", "val", "test")},
               "split_windows": {k: int((split == k).sum()) for k in ("train", "val", "test")}}
    for target in ("patchmean", "global"):
        Y = torch.as_tensor(np.load(os.path.join(args.out, f"windows_visual_{target}.npy")))
        tr, va, te = (torch.as_tensor(split == k) for k in ("train", "val", "test"))
        mu = Y[tr].mean(0)
        Yn = F.normalize(Y - mu, dim=-1)
        Xn = F.normalize(X, dim=-1)
        proj = torch.nn.Linear(X.shape[1], Y.shape[1])
        logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        opt = torch.optim.AdamW(list(proj.parameters()) + [logit_scale], lr=args.lr, weight_decay=args.weight_decay)

        def loss_on(mask, train=False):
            xi, yi = Xn[mask], Yn[mask]
            perm = torch.randperm(len(xi)) if train else torch.arange(len(xi))
            total, count = 0.0, 0
            for b in range(0, len(xi), args.proj_batch):
                sel = perm[b:b + args.proj_batch]
                if len(sel) < 2:
                    continue
                z = F.normalize(proj(xi[sel]), dim=-1)
                logits = logit_scale.clamp(max=math.log(100)).exp() * z @ yi[sel].T
                lab = torch.arange(len(sel))
                loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                total += loss.item() * len(sel)
                count += len(sel)
            return total / max(count, 1)

        best, best_state, bad, history = float("inf"), None, 0, []
        for epoch in range(args.epochs):
            proj.train()
            tl = loss_on(tr, train=True)
            proj.eval()
            with torch.no_grad():
                vl = loss_on(va)
            history.append((epoch, tl, vl))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = ({k: v.clone() for k, v in proj.state_dict().items()}, logit_scale.detach().clone())
            else:
                bad += 1
                if bad >= args.patience:
                    break
        proj.load_state_dict(best_state[0])
        with torch.no_grad():
            Z = F.normalize(proj(Xn), dim=-1)
            res = {}
            for name, mask in (("val", va), ("test", te)):
                sim = Z[mask] @ Yn[mask].T
                r = retrieval(sim)
                r_v2t = retrieval(sim.T)
                res[name] = {"text_to_video": r, "video_to_text": {k: r_v2t[k] for k in ("R@1", "R@5", "R@10", "median_rank")}}
            # within-session retrieval on test: is the right window found among the same session's windows?
            within = []
            idx_te = np.flatnonzero(te.numpy())
            for s in np.unique(wins.session.to_numpy()[idx_te]):
                ii = idx_te[wins.session.to_numpy()[idx_te] == s]
                if len(ii) >= 10:
                    sim = Z[ii] @ Yn[ii].T
                    ranks = (sim > sim.diag()[:, None]).sum(1) + 1
                    within.append(((ranks - 1).float() / (len(ii) - 1)).mean().item())
            res["test_within_session_mean_normalized_rank"] = float(np.mean(within)) if within else None
        results[target] = {"epochs": len(history), "best_val_loss": best, "logit_scale": best_state[1].exp().item(), **res}
        torch.save({"weight": proj.weight.detach(), "bias": proj.bias.detach(), "visual_mean": mu, "logit_scale": best_state[1].exp(),
                    "text_model": CLIP_NAME, "visual": f"GLC Ego4D encoder, {target} token embedding (1536-d)",
                    "usage": "z = normalize(W @ normalize(clip_text_embeds) + b); compare with normalize(visual - visual_mean)"},
                   os.path.join(args.out, f"projection_{target}.pt"))
        pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"]).to_csv(os.path.join(args.out, f"projection_{target}_history.csv"), index=False)
    pd.DataFrame({"session": wins.session, "window": wins.window, "split": split}).to_csv(os.path.join(args.out, "projection_split.csv"), index=False)
    with open(os.path.join(args.out, "projection_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


def main():
    root = "/work2/11913/maxwh/stampede3"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=["text", "visual", "project"])
    p.add_argument("--out", default=f"{root}/runs/speech_clip")
    p.add_argument("--speech-root", default=f"{root}/device_fixations")
    p.add_argument("--frames-dir", default=f"{root}/gazelle/frames")
    p.add_argument("--tar-index", default=f"{root}/gazelle/index/tars")
    p.add_argument("--ego4d-cfg", default=f"{root}/GLC/configs/Ego4d/MVIT_B_16x4_CONV.yaml")
    p.add_argument("--ego4d-ckpt", default=f"{root}/weights/GLC_Ego4D.pyth")
    p.add_argument("--min-frames", type=int, default=60, help="of the 75 frames in a window, how many must be in the tar")
    p.add_argument("--threads", type=int, default=96)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--proj-batch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=20)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for s in args.stages:
        {"text": stage_text, "visual": stage_visual, "project": stage_project}[s](args)


if __name__ == "__main__":
    main()
