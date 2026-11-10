#!/bin/bash
# GLC gaze paths on the same Gazelle clips as GazeFlow (tools/glc_gazelle_paths.py), one shard per GPU.
#   [CFG=...] CKPT=... OUT=... SPLIT=val_kid [MAX_CLIPS=2] sbatch scripts/glc_gazelle_paths.sbatch [cfg overrides]
# Resumable: resubmit with the same OUT/SPLIT to continue.
#SBATCH -J glc-paths
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -A CDA26011
#SBATCH --exclude=v572-222,v572-224,v573-212
#SBATCH -o /work2/11913/maxwh/stampede3/runs/%x-%j.out

set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
source $ROOT/envs/glc/bin/activate
cd $ROOT/GLC_vjepa21
export PYTHONPATH=$ROOT/GLC_vjepa21  # the glc env has GLC/ installed in develop mode; use this clone
CFG=${CFG:-configs/Gazelle/MVIT_B_16x4_CONV.yaml}
SPLIT=${SPLIT:-val_kid}
EXTRA=${MAX_CLIPS:+--max-clips $MAX_CLIPS}

for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python tools/glc_gazelle_paths.py --cfg $CFG --ckpt "$CKPT" --out "$OUT/$SPLIT" \
      --split $SPLIT --shard $g/2 $EXTRA "$@" &
done
wait

cd $ROOT/GazeFlow
$ROOT/envs/gazeflow/bin/python scripts/evaluate_dynamics.py --dataset gazelle --split $SPLIT \
    --predictions glc_com="$OUT/$SPLIT/com" glc_sample="$OUT/$SPLIT/sample" --output "$OUT/$SPLIT/dynamics.json"
