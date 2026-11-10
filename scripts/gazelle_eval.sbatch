#!/bin/bash
# Evaluate a trained GLC checkpoint on Gazelle splits (test pass, one split at a time).
#   CKPT=/path/checkpoint.pyth INDEX_DIR=/path/index OUT=/path/out \
#       sbatch -p rtx-small scripts/gazelle_eval.sbatch [split ...]   (default: all three val splits)
#SBATCH -J glc-eval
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

NUM_GPUS=$(nvidia-smi -L | wc -l)
if [[ $(hostname) == v572-* ]]; then
    export NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1
fi
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
WORKERS=$(( CPUS / NUM_GPUS - 1 > 1 ? CPUS / NUM_GPUS - 1 : 1 ))
SPLITS=("$@")
[[ ${#SPLITS[@]} -eq 0 ]] && SPLITS=(val_chunk val_kid val_exp)

for split in "${SPLITS[@]}"; do
    echo "== $split"
    mkdir -p "$OUT/$split"
    python tools/run_net.py \
        --init_method tcp://localhost:$((10000 + (SLURM_JOB_ID + RANDOM) % 50000)) \
        --cfg configs/Gazelle/MVIT_B_16x4_CONV.yaml \
        NUM_GPUS $NUM_GPUS \
        TRAIN.ENABLE False \
        TEST.ENABLE True \
        TEST.BATCH_SIZE $(( 4 * NUM_GPUS )) \
        TEST.CHECKPOINT_FILE_PATH "$CKPT" \
        GAZELLE.INDEX_DIR "$INDEX_DIR" \
        GAZELLE.TEST_SPLIT "$split" \
        DATA_LOADER.NUM_WORKERS $WORKERS \
        OUTPUT_DIR "$OUT/$split"
    grep '"split": "test_final"' "$OUT/$split/stdout.log" | tail -1
done
