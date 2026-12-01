"""GLC gaze model with a frozen V-JEPA 2.1 encoder in place of MViT.

GLC (Lai et al.) runs a multi-scale MViT whose four stages (patch embedding at 1/4, then 1/4, 1/8,
1/16 and 1/32 of the input side) feed a transformer decoder through skip connections. V-JEPA 2.1 is
a plain ViT: every layer is a T/2 x H/16 x W/16 grid of 1024-d tokens. This model takes the normed
outputs of a shallow, two middle and a deep encoder layer (VJEPA.OUT_LAYERS) and resamples them into
GLC's stage shapes, the "simple feature pyramid" of ViTDet (Li et al. 2022):

    GLC slot (side, dim)        source
    bottleneck   (1/32, 768)    deepest layer, max-pooled x1/2, linear
    skip 3       (1/16, 768)    third layer, linear
    skip 2       (1/8,  384)    second layer, deconv x2
    skip 1       (1/4,  192)    first layer, deconv x4
    skip 0       (1/4,   96)    trainable patch embedding of the pixels, as in GLC

GLC's global token is made from its patch embedding and carried through the trainable MViT. V-JEPA
2.1 has no CLS or register token, and the encoder is frozen, so the token is made after it: Meta's
attentive pooler (the probe of their frozen-encoder evaluations: VJEPA.POOLER_DEPTH - 1 self-attention
blocks, then a learned query cross-attending to the tokens) over the deepest layer, through a linear
layer, prepended to the bottleneck (and, projected, to each skip, whose global slot GLC adds in the
decoder too). The global-local correlation block, decoder, classifier and fixation head are
GLC's, unchanged. The output heatmap is resized to DATA.HEATMAP_SIZE.

Initialization (VJEPA.GLC_INIT): every module with a counterpart of the same shape in GLC_Gaze (patch
embedding, global-local block, final norm, decoder blocks, classifier) starts from GLC's trained
weights. The added maps start as near-identities: the 1x1 convs and linears pass the channels through,
averaging groups of consecutive channels where the width shrinks (channel_average), and the deconvs
copy each token to the 2x2 or 4x4 block it upsamples to (nearest-neighbor upsampling). The attentive pooler keeps Meta's initialization and the
fixation head is random (GLC's released weights have no fixation head).
"""
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from slowfast.models.attention import MultiScaleDecoderBlock
from slowfast.models.global_attention import GlobalLocalBlock
from slowfast.models.vjepa2_1 import vision_transformer as vjepa_vit
from slowfast.models.vjepa2_1.attentive_pooler import AttentivePooler
from . import stem_helper
from .build import MODEL_REGISTRY


def load_vjepa_encoder(cfg):
    """V-JEPA 2.1 encoder built as Meta's torch.hub loader does (src/hub/backbones.py,
    _make_vjepa2_1_model), with weights from cfg.VJEPA.CHECKPOINT."""
    size = cfg.DATA.TRAIN_CROP_SIZE
    encoder = vjepa_vit.__dict__[cfg.VJEPA.ARCH](
        patch_size=16,
        img_size=(size, size),
        num_frames=64,  # sets the RoPE grid depth only; any even clip length runs
        tubelet_size=2,
        use_sdpa=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        out_layers=list(cfg.VJEPA.OUT_LAYERS),
    )
    state = torch.load(cfg.VJEPA.CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    if cfg.VJEPA.CHECKPOINT_KEY in state:
        state = state[cfg.VJEPA.CHECKPOINT_KEY]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    encoder.load_state_dict(state, strict=True)
    return encoder


class Pyramid(nn.Module):
    """One encoder layer (B, T*h*w, 1024) -> a GLC stage grid (B, T*H*W, dim)."""

    def __init__(self, dim_in, dim_out, scale):
        super().__init__()
        if scale == 0.5:
            self.op = nn.Sequential(nn.MaxPool3d((1, 2, 2), (1, 2, 2)), nn.Conv3d(dim_in, dim_out, 1))
        elif scale == 1:
            self.op = nn.Conv3d(dim_in, dim_out, 1)
        elif scale == 2:
            self.op = nn.ConvTranspose3d(dim_in, dim_out, (1, 2, 2), (1, 2, 2))
        elif scale == 4:
            self.op = nn.ConvTranspose3d(dim_in, dim_out, (1, 4, 4), (1, 4, 4))
        else:
            raise ValueError(scale)
        self.norm = nn.LayerNorm(dim_out, eps=1e-6)

    def forward(self, x, thw):
        B, _, C = x.shape
        x = self.op(x.transpose(1, 2).reshape(B, C, *thw))
        thw = list(x.shape[2:])
        return self.norm(x.flatten(2).transpose(1, 2)), thw


def channel_average(n_out, n_in):
    """(n_out, n_in) matrix whose row j averages input channels [floor(j*n_in/n_out),
    floor((j+1)*n_in/n_out)): the identity when n_out == n_in, otherwise disjoint groups of
    consecutive channels covering all of them (1024 -> 768: groups of 1 and 2 channels)."""
    edges = [j * n_in // n_out for j in range(n_out + 1)]
    A = torch.zeros(n_out, n_in)
    for j in range(n_out):
        A[j, edges[j]:edges[j + 1]] = 1.0 / (edges[j + 1] - edges[j])
    return A


@torch.no_grad()
def average_init(m):
    """Output channel j = average of its group of input channels (channel_average), bias 0. A
    ConvTranspose3d so initialized copies each averaged token to its whole output block
    (nearest-neighbor upsampling)."""
    w = m.weight
    if isinstance(m, nn.ConvTranspose3d):  # weight (in, out, kt, kh, kw)
        A = channel_average(w.shape[1], w.shape[0])
        w.copy_(A.t()[..., None, None, None].expand_as(w))
    else:  # Linear (out, in) or Conv3d (out, in, 1, 1, 1)
        A = channel_average(w.shape[0], w.shape[1])
        w.copy_(A.view(w.shape))
    if m.bias is not None:
        m.bias.zero_()


GLC_SHARED = ("patch_embed.", "global_fuse.", "norm.", "decode_block1.", "decode_block2.", "decode_block3.",
              "decode_block4.", "classifier.")


def load_glc_shared(model, path):
    """Copy GLC_Gaze's weights (a GLC checkpoint, e.g. GLC_Ego4D.pyth) into the modules of the same
    name; every such key must exist with the same shape."""
    # weights_only=False: GLC checkpoints store their CfgNode next to the weights.
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    own = model.state_dict()
    keys = [k for k in own if k.startswith(GLC_SHARED)]
    missing = [k for k in keys if k not in state or state[k].shape != own[k].shape]
    assert not missing, f"not in {path} with the same shape: {missing[:10]}"
    model.load_state_dict({k: state[k] for k in keys}, strict=False)
    return len(keys)


@MODEL_REGISTRY.register()
class GLC_VJEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.DATA.TRAIN_CROP_SIZE == cfg.DATA.TEST_CROP_SIZE
        assert cfg.DATA.TRAIN_CROP_SIZE % 32 == 0
        self.cfg = cfg
        self.global_embed_num = 1
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        mlp_ratio, qkv_bias, mode = 4.0, True, "conv"

        self.encoder = load_vjepa_encoder(cfg)
        self.freeze = cfg.VJEPA.FREEZE
        if self.freeze:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        d = self.encoder.embed_dim

        # Encoder layers -> GLC stage grids: [skip 1, skip 2, skip 3, bottleneck].
        dims = [192, 384, 768, 768]
        self.pyramid = nn.ModuleList([Pyramid(d, dims[0], 4), Pyramid(d, dims[1], 2),
                                      Pyramid(d, dims[2], 1), Pyramid(d, dims[3], 0.5)])
        self.pooler = AttentivePooler(num_queries=1, embed_dim=d, num_heads=cfg.VJEPA.POOLER_HEADS,
                                      depth=cfg.VJEPA.POOLER_DEPTH, complete_block=True)
        self.global_embed = nn.Linear(d, dims[3])
        self.global_proj = nn.ModuleList([nn.Linear(dims[3], c) for c in dims[:3]])
        # Skip 0: GLC's patch embedding of the pixels, (B, T/2*H/4*W/4, 96).
        self.patch_embed = stem_helper.PatchEmbed(dim_in=cfg.DATA.INPUT_CHANNEL_NUM[0], dim_out=96,
                                                  kernel=(3, 7, 7), stride=(2, 4, 4), padding=(1, 3, 3))

        # From here on, GLC_Gaze's modules with its settings.
        self.global_fuse = GlobalLocalBlock(
            dim=768, dim_out=768, num_heads=8, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop_rate=0.0,
            drop_path=0.4, norm_layer=norm_layer, kernel_q=[3, 3, 3], kernel_kv=[3, 3, 3],
            stride_q=[1, 1, 1], stride_kv=[1, 1, 1], mode=mode, has_cls_embed=False,
            has_global_embed=True, global_embed_num=self.global_embed_num, pool_first=False)
        self.norm = norm_layer(768 * 2)

        decode_dim_in = [768 * 2, 768, 384, 192]
        decode_dim_out = [768, 384, 192, 96]
        decode_num_heads = [8, 4, 4, 2]
        decode_stride_q = [[1, 2, 2], [1, 2, 2], [1, 2, 2], [2, 1, 1]]  # upsample stride
        decode_stride_kv = [[1, 2, 2], [1, 4, 4], [1, 8, 8], [1, 16, 16]]
        for i in range(4):
            setattr(self, f"decode_block{i + 1}", MultiScaleDecoderBlock(
                dim=decode_dim_in[i], dim_out=decode_dim_out[i], num_heads=decode_num_heads[i],
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop_rate=0.0, drop_path=0, norm_layer=norm_layer,
                kernel_q=[3, 3, 3], kernel_kv=[3, 3, 3], stride_q=decode_stride_q[i],
                stride_kv=decode_stride_kv[i], mode=mode, has_cls_embed=False, has_global_embed=True,
                global_embed_num=self.global_embed_num, pool_first=False))
        self.classifier = nn.Conv3d(96, 1, kernel_size=1)
        self.fix_head = nn.Linear(768 * 2, 1) if cfg.FIX_HEAD.ENABLE else None
        # Parent speech (SPEECH.ENABLE): sentence embedding -> added to the global token. Zero-initialized
        # (below), so training starts exactly as the model without speech.
        self.speech_proj = nn.Linear(cfg.SPEECH.DIM, dims[3]) if cfg.SPEECH.ENABLE else None

        for name, m in self.named_modules():  # the pooler initializes itself, as in Meta's code
            if not name.startswith(("encoder", "pooler")):
                self._init_weights(m)
        for m in [*self.pyramid.modules(), self.global_embed, *self.global_proj]:
            if isinstance(m, (nn.Linear, nn.Conv3d, nn.ConvTranspose3d)):
                average_init(m)
        if cfg.VJEPA.GLC_INIT:
            n = load_glc_shared(self, cfg.VJEPA.GLC_INIT)
            print(f"GLC_VJEPA: {n} tensors from {cfg.VJEPA.GLC_INIT}")
        if self.speech_proj is not None:
            nn.init.zeros_(self.speech_proj.weight)
            nn.init.zeros_(self.speech_proj.bias)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def fixation_logits(self, x, thw, num_frames):
        """Per-frame fixation logits (B, NUM_FRAMES) from the normed bottleneck x (B, 1 + T*H*W, C);
        as GLC_Gaze.fixation_logits."""
        tokens = x[:, self.global_embed_num:, :]
        if self.cfg.FIX_HEAD.CLIP_LEVEL:
            return self.fix_head(tokens.mean(1)).expand(-1, num_frames)
        t = thw[0]
        logits = self.fix_head(tokens.reshape(tokens.size(0), t, -1, tokens.size(-1)).mean(2)).squeeze(-1)
        r = num_frames // t  # the input's frame count (variable with GAZELLE.UTTERANCES)
        return logits.unsqueeze(-1).expand(-1, -1, r).reshape(logits.size(0), t * r)

    def forward(self, x, return_glc=False):
        """Gaze heatmap logits (B, 1, T, S, S), S = DATA.HEATMAP_SIZE; with FIX_HEAD.ENABLE,
        [heatmap, fixation logits (B, T)] (and glc last when return_glc)."""
        inpt = x[0]  # (B, 3, T, H, W)
        B, _, T, H, W = inpt.shape
        grid = [T // 2, H // 16, W // 16]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            layers = self.encoder(inpt)  # 4 x (B, T/2*H/16*W/16, 1024)

        g = self.global_embed(self.pooler(layers[-1]))  # (B, 1, 768)
        if self.speech_proj is not None:  # x[1]: (B, SPEECH.DIM) sentence embedding, zeros without speech
            g = g + self.speech_proj(x[1].to(g.dtype)).unsqueeze(1)
        stages = []
        for i, (pyr, feat) in enumerate(zip(self.pyramid, layers)):
            f, thw = pyr(feat, grid)
            tok = g if i == 3 else self.global_proj[i](g)
            stages.append([torch.cat([tok, f], 1), thw])
        x, thw = stages[3]  # bottleneck (B, 1 + T/2*H/32*W/32, 768)

        if not return_glc:
            x_fuse, thw = self.global_fuse(x, thw)
        else:
            x_fuse, thw, glc = self.global_fuse(x, thw, return_glc=True)
        x = self.norm(torch.cat([x, x_fuse], dim=2))
        fix = self.fixation_logits(x, thw, T) if self.fix_head is not None else None

        feat, thw = self.decode_block1(x, thw)  # 1/16
        feat = feat + stages[2][0]
        feat, thw = self.decode_block2(feat, thw)  # 1/8
        feat = feat + stages[1][0]
        feat, thw = self.decode_block3(feat, thw)  # 1/4
        feat = feat + stages[0][0]
        feat, thw = self.decode_block4(feat, thw)  # 1/4, T frames
        feat = feat[:, self.global_embed_num:, :]
        feat = feat.reshape(B, *thw, feat.size(2)).permute(0, 4, 1, 2, 3)
        en_feat = self.patch_embed(inpt)  # (B, T/2*H/4*W/4, 96)
        en_feat = en_feat.transpose(1, 2).reshape(B, 96, T // 2, H // 4, W // 4)
        feat = feat + F.interpolate(en_feat, size=thw, mode="trilinear")
        feat = self.classifier(feat)  # (B, 1, T, H/4, W/4)

        s = self.cfg.DATA.HEATMAP_SIZE
        if feat.shape[-2:] != (s, s):
            feat = F.interpolate(feat, size=(feat.shape[2], s, s), mode="trilinear")

        out = [feat] if fix is None else [feat, fix]
        if return_glc:
            out.append(glc)
        return out[0] if len(out) == 1 else out
