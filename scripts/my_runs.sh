#!/usr/bin/env bash
# Run YOUR share of the experiments.
#   bash scripts/my_runs.sh <member A|B|C|D|E> <phase A|B> <outputs_root>   (writes to <outputs_root>/phaseA or /phaseB)
# Example (Colab):
#   bash scripts/my_runs.sh A A "/content/drive/MyDrive/optimizer-project/outputs"
# Finished runs (summary file already in out_dir) are skipped, so after a Colab
# disconnect just run the same command again.
set -e
cd "$(dirname "$0")/.."
MEMBER=$1; PHASE=$2; ROOT=${3:-outputs}
OUT="$ROOT/phase$PHASE"   # phases kept apart: Phase A and B runs can share a run name
if [[ -z "$MEMBER" || -z "$PHASE" ]]; then
  echo "usage: bash scripts/my_runs.sh <A|B|C|D|E> <A|B> <out_dir>"; exit 1; fi

if [[ "$PHASE" == "A" ]]; then
  # Phase A (5 members): all 9 grid points once, seed 0; each optimizer is spread over 3 members.
  case $MEMBER in
    A) RUNS=("sgd 0.05 0" "adamw 5e-4 0") ;;
    B) RUNS=("sfadamw 1e-3 0" "sgd 0.1 0") ;;
    C) RUNS=("adamw 1e-3 0" "sfadamw 2.5e-3 0") ;;
    D) RUNS=("sgd 0.2 0" "adamw 2e-3 0") ;;
    E) RUNS=("sfadamw 5e-3 0") ;;
    *) echo "member must be A, B, C, D or E"; exit 1 ;;
  esac
else
  source configs/chosen_lrs.sh
  if [[ "$CHOSEN" != "1" ]]; then
    echo "Phase B LRs are not chosen yet. Wait for the stats lead to update configs/chosen_lrs.sh, then: git pull"; exit 1; fi
  declare -A LR=( [sgd]=$SGD_LR [adamw]=$ADAMW_LR [sfadamw]=$SF_LR )
  # Phase B (5 members): one seed per member, all three optimizers.
  # Each seed's three runs share one person's Colab sessions, so any session-to-session GPU
  # difference falls on the seed (the pairing factor the paired tests already account for),
  # never on one optimizer.
  case $MEMBER in
    A) PAIRS=("sgd 0" "adamw 0" "sfadamw 0") ;;
    B) PAIRS=("sgd 1" "adamw 1" "sfadamw 1") ;;
    C) PAIRS=("sgd 2" "adamw 2" "sfadamw 2") ;;
    D) PAIRS=("sgd 3" "adamw 3" "sfadamw 3") ;;
    E) PAIRS=("sgd 4" "adamw 4" "sfadamw 4") ;;
    *) echo "member must be A, B, C, D or E"; exit 1 ;;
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
