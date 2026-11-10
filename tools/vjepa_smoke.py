"""Build GLC_VJEPA on one GPU and time a training step on random clips.

    python tools/vjepa_smoke.py --cfg configs/Gazelle/VJEPA21_L_8x8_FIX.yaml [--batch 1 2 4] [cfg overrides]

Prints trainable/frozen parameter counts, output shapes, and per batch size the peak GPU memory and
seconds per forward+backward step (bf16 autocast, as in training).
"""
import argparse
import time

import torch

from slowfast.config.defaults import get_cfg
from slowfast.models.build import MODEL_REGISTRY
import slowfast.models  # noqa: registers the models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("opts", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cfg = get_cfg()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.NUM_GPUS = 1

    t0 = time.time()
    model = MODEL_REGISTRY.get(cfg.MODEL.MODEL_NAME)(cfg).cuda()
    print(f"built + loaded in {time.time() - t0:.0f}s")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"params: trainable {n_train / 1e6:.1f}M, frozen {n_frozen / 1e6:.1f}M")
    model.train()
    assert not model.encoder.training
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    T, S = cfg.DATA.NUM_FRAMES, cfg.DATA.TRAIN_CROP_SIZE
    for b in args.batch:
        torch.cuda.reset_peak_memory_stats()
        x = [torch.randn(b, 3, T, S, S, device="cuda")]
        try:
            times = []
            for step in range(3):
                torch.cuda.synchronize()
                t = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x)
                    hm = out[0] if isinstance(out, list) else out
                    loss = hm.float().logsumexp((-2, -1)).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.time() - t)
            enc_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
            print(f"batch {b}: out {tuple(hm.shape)}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
                  f"{min(times):.2f} s/step, encoder grads {len(enc_grads)}", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"batch {b}: out of memory", flush=True)
            break
        del x


if __name__ == "__main__":
    main()
