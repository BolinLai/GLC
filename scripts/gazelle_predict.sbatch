#!/bin/bash
# Cache predictions of a trained checkpoint on the Gazelle val splits (tools/gazelle_predict.py).
#   [CFG=...] [PRED_ARGS=--interp-span] CKPT=... INDEX_DIR=... OUT=... sbatch -p rtx-small scripts/gazelle_predict.sbatch
# Runs val_kid+val_exp on GPU 0 and val_chunk on GPU 1 in parallel.
#SBATCH -J glc-predict
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A CDA26011
#SBATCH -o %x-%j.out

set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
source $ROOT/envs/glc/bin/activate
cd $ROOT/GLC_vjepa21
export PYTHONPATH=$ROOT/GLC_vjepa21  # the glc env has GLC/ installed in develop mode; use this clone
CFG=${CFG:-configs/Gazelle/MVIT_B_16x4_CONV.yaml}
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
W=$(( CPUS / 2 - 1 ))

if [[ -n "${SMOKE_INDEX:-}" ]]; then  # quick end-to-end check on a tiny index first
    CUDA_VISIBLE_DEVICES=0 python tools/gazelle_predict.py --cfg $CFG --ckpt "$CKPT" --out "$OUT/_smoke" \
        --splits val_chunk --workers $W GAZELLE.INDEX_DIR "$SMOKE_INDEX" TEST.BATCH_SIZE 2
fi
CUDA_VISIBLE_DEVICES=0 python tools/gazelle_predict.py --cfg $CFG --ckpt "$CKPT" --out "$OUT" ${PRED_ARGS:-} \
    --splits val_kid val_exp --workers $W GAZELLE.INDEX_DIR "$INDEX_DIR" TEST.BATCH_SIZE 8 &
CUDA_VISIBLE_DEVICES=1 python tools/gazelle_predict.py --cfg $CFG --ckpt "$CKPT" --out "$OUT" ${PRED_ARGS:-} \
    --splits val_chunk --workers $W GAZELLE.INDEX_DIR "$INDEX_DIR" TEST.BATCH_SIZE 8 &
wait -n && wait -n
