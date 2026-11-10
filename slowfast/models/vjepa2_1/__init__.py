# V-JEPA 2.1 encoder, vendored from facebookresearch/vjepa2 (commit 204698b), app/vjepa_2_1/models.
# Changes: imports only (timm drop_path -> slowfast.models.common.drop_path, einops rearrange ->
# permute, src.* helpers inlined or replaced with torch equivalents). License: see LICENSE.
# attentive_pooler.py and probe_modules.py: src/models/attentive_pooler.py and src/models/utils/modules.py
# (the pooler used by Meta's frozen-encoder evaluation probes), same import-only changes.
