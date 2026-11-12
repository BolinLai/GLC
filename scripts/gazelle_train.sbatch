#!/bin/bash
# Train GLC on Gazelle on one Stampede3 GPU node (h100: 4x H100; rtx-small: 2x RTX PRO 6000).
#   sbatch [-p rtx-small] scripts/gazelle_train.sbatch [extra cfg overrides, e.g. SOLVER.MAX_EPOCH 2]
# Smoke test (tiny index, 1 epoch, ~minutes):
#   sbatch -p rtx-small -t 00:30:00 scripts/gazelle_train.sbatch GAZELLE.INDEX_DIR $SCRATCH/gazelle_smoke/tiny_index \
#       SOLVER.MAX_EPOCH 1 OUTPUT_DIR $SCRATCH/gazelle_smoke/out
# CLIPS_PER_GPU (default: from GPU memory) sets TRAIN.BATCH_SIZE = CLIPS_PER_GPU * #GPUs.
# TEST.BATCH_SIZE is 6 per GPU (must divide by #GPUs; amd-rtx nodes have 8).
#SBATCH -J glc-gazelle
#SBATCH -p h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -A CDA26011
#SBATCH -o %x-%j.out

set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
source $ROOT/envs/glc/bin/activate
CODE=${CODE:-$ROOT/GLC_vjepa21_speech}  # this worktree (branch speech)
cd $CODE
export PYTHONPATH=$CODE  # the glc env has GLC/ installed in develop mode; use this clone

NUM_GPUS=$(nvidia-smi -L | wc -l)
nvidia-smi -L
# 64-frame clips need ~8.5 GB/clip with AMP: 8 clips fit 80-96 GB GPUs.
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
DEFAULT_CLIPS=$(( GPU_MB >= 75000 ? 8 : GPU_MB >= 40000 ? 4 : 2 ))
CLIPS_PER_GPU=${CLIPS_PER_GPU:-$DEFAULT_CLIPS}
echo "gpus=$NUM_GPUS x ${GPU_MB} MB, clips/gpu=$CLIPS_PER_GPU"
# On the virtualized rtx-small nodes (v572-*, v573-*), NCCL's shared-memory/P2P transports
# crash with "illegal memory access"; fall back to its socket transport.
if [[ $(hostname) == v57[0-9]-* ]]; then
    export NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1
fi
# nproc reports 1 inside the job; size data workers from the node's CPU count.
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
WORKERS=$(( CPUS / NUM_GPUS - 1 > 1 ? CPUS / NUM_GPUS - 1 : 1 ))
echo "cpus=$CPUS (nproc=$(nproc), affinity=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')) workers/gpu=$WORKERS"
OUTPUT_DIR=${OUTPUT_DIR:-$SCRATCH/glc_gazelle/$SLURM_JOB_ID}
mkdir -p "$OUTPUT_DIR"

python tools/run_net.py \
    --init_method tcp://localhost:$((10000 + SLURM_JOB_ID % 50000)) \
    --cfg ${CFG:-configs/Gazelle/MVIT_B_16x4_CONV.yaml} \
    NUM_GPUS $NUM_GPUS \
    TRAIN.BATCH_SIZE $(( CLIPS_PER_GPU * NUM_GPUS )) \
    TEST.BATCH_SIZE $(( 6 * NUM_GPUS )) \
    DATA_LOADER.NUM_WORKERS $WORKERS \
    OUTPUT_DIR "$OUTPUT_DIR" \
    "$@"
