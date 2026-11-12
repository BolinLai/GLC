#!/bin/bash
# gazelle_train.sbatch with the fixation head's BCE class weights set to balance the classes in the
# training labels: weight(c) = 0.5 / share(c), from GAZELLE.FIX_LABELS_DIR/train.json (fixation_share).
#   FIX_LABELS=... OUTPUT_DIR=... CFG=... sbatch -p rtx-small scripts/gazelle_train_fixhead.sbatch [cfg overrides]
#SBATCH -J glc-fixhead
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -A CDA26011
#SBATCH -o %x-%j.out
set -euo pipefail
FIX_LABELS=${FIX_LABELS:-/work2/11913/maxwh/stampede3/gazelle/fixation_labels_neon}
W=$(python3 -c "import json; p=json.load(open('$FIX_LABELS/train.json'))['fixation_share']; print(f'[{0.5/(1-p):.4f}, {0.5/p:.4f}]')")
echo "fixation labels $FIX_LABELS; class weights [non-fixation, fixation] = $W"
exec bash /work2/11913/maxwh/stampede3/GLC_vjepa21_speech/scripts/gazelle_train.sbatch GAZELLE.FIX_LABELS_DIR "$FIX_LABELS" FIX_HEAD.CLASS_WEIGHTS "$W" "$@"
