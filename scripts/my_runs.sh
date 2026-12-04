#!/usr/bin/env bash
# Run YOUR share of the experiments.
#   bash scripts/my_runs.sh <member A|B|C> <phase A|B> <outputs_root>   (writes to <outputs_root>/phaseA or /phaseB)
# Example (Colab):
#   bash scripts/my_runs.sh A A "/content/drive/MyDrive/optimizer-project/outputs"
# Finished runs (summary file already in out_dir) are skipped, so after a Colab
# disconnect just run the same command again.
set -e
cd "$(dirname "$0")/.."
MEMBER=$1; PHASE=$2; ROOT=${3:-outputs}
OUT="$ROOT/phase$PHASE"   # phases kept apart: Phase A and B runs can share a run name
if [[ -z "$MEMBER" || -z "$PHASE" ]]; then
  echo "usage: bash scripts/my_runs.sh <A|B|C> <A|B> <out_dir>"; exit 1; fi

if [[ "$PHASE" == "A" ]]; then
  # Phase A: each member runs one LR per optimizer (low / middle / high of the grid), seed 0.
  case $MEMBER in
    A) RUNS=("sgd 0.05 0" "adamw 5e-4 0" "sfadamw 1e-3 0") ;;
    B) RUNS=("sgd 0.1 0"  "adamw 1e-3 0" "sfadamw 2.5e-3 0") ;;
    C) RUNS=("sgd 0.2 0"  "adamw 2e-3 0" "sfadamw 5e-3 0") ;;
    *) echo "member must be A, B or C"; exit 1 ;;
  esac
else
  source configs/chosen_lrs.sh
  if [[ "$CHOSEN" != "1" ]]; then
    echo "Phase B LRs are not chosen yet. Wait for the stats lead to update configs/chosen_lrs.sh, then: git pull"; exit 1; fi
  declare -A LR=( [sgd]=$SGD_LR [adamw]=$ADAMW_LR [sfadamw]=$SF_LR )
  # Phase B: rotated so every seed gets all three optimizers and each member runs all three optimizers.
  case $MEMBER in
    A) PAIRS=("sgd 0" "adamw 1" "sfadamw 2" "sgd 3" "adamw 4") ;;
    B) PAIRS=("adamw 0" "sfadamw 1" "sgd 2" "adamw 3" "sfadamw 4") ;;
    C) PAIRS=("sfadamw 0" "sgd 1" "adamw 2" "sfadamw 3" "sgd 4") ;;
    *) echo "member must be A, B or C"; exit 1 ;;
  esac
  RUNS=()
  for p in "${PAIRS[@]}"; do set -- $p; RUNS+=("$1 ${LR[$1]} $2"); done
fi

for r in "${RUNS[@]}"; do
  set -- $r
  NAME=$(python -c "print(f'cifar10_$1_lr{float(\"$2\"):g}_seed$3')")
  if [[ -f "$OUT/logs/${NAME}_summary.json" ]] && grep -q "\"phase\": \"$PHASE\"" "$OUT/logs/${NAME}_summary.json"; then
    echo "SKIP $NAME (already done)"; continue; fi
  echo "=== RUN $NAME (phase $PHASE) ==="
  python src/train.py --optimizer $1 --lr $2 --seed $3 --phase $PHASE --out_dir "$OUT"
done
echo "All phase-$PHASE runs for member $MEMBER are done. Mark them 'done' in the run tracker."
