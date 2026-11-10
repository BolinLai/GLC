#!/bin/bash
# GPU smoke test of GLC_VJEPA: build, load V-JEPA 2.1, time a training step at 384 and 256 px.
#   sbatch scripts/vjepa_smoke.sbatch
#SBATCH -J glc-vjepa-smoke
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -A CDA26011
#SBATCH --exclude=v573-211
#SBATCH -o %x-%j.out
set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
source $ROOT/envs/glc/bin/activate
cd $ROOT/GLC_vjepa21
export PYTHONPATH=$PWD
nvidia-smi -L
CFG=configs/Gazelle/VJEPA21_L_8x8_FIX.yaml
echo "== 384 px, 8x8 frames"
python tools/vjepa_smoke.py --cfg $CFG --batch 1 4 8 16
echo "== 256 px, 8x8 frames"
python tools/vjepa_smoke.py --cfg $CFG --batch 1 4 8 16 DATA.TRAIN_CROP_SIZE 256 DATA.TEST_CROP_SIZE 256
