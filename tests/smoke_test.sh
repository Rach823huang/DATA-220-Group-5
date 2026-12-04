#!/usr/bin/env bash
# Runs the whole pipeline on fake data (no CIFAR download, CPU OK). Outputs go to /tmp/smoke.
set -e
cd "$(dirname "$0")/.."
python - <<'PY'
import yaml
c = yaml.safe_load(open('configs/protocol.yaml'))
c.update(num_workers=0, batch_size=32, warmup_epochs=1, extra_checkpoint_epochs=[1])
c['optimizers']['sfadamw']['bn_recal_batches'] = 3
c['sharpness'].update(n_images=64, batch_size=32)
yaml.safe_dump(c, open('/tmp/smoke.yaml', 'w'))
PY
rm -rf /tmp/smoke && mkdir -p /tmp/smoke
python src/model.py
for spec in "sgd 0.1" "adamw 1e-3" "sfadamw 2.5e-3"; do set -- $spec
  for s in 0 1 2; do
    python src/train.py --optimizer $1 --lr $2 --seed $s --phase B --epochs 2 --config /tmp/smoke.yaml \
      --fake_data --limit_batches 3 --out_dir /tmp/smoke/out > /tmp/smoke/train_$1_$s.log
  done
done
python src/sharpness.py --ckpts "/tmp/smoke/out/checkpoints/*seed0.pt" --out /tmp/smoke/res/sharpness.csv \
  --config /tmp/smoke.yaml --fake_data --max_iters 5
# fake run has 2 epochs, so mark its final epoch for stats
python analysis/stats.py --logs /tmp/smoke/out/logs --sharpness /tmp/smoke/res/sharpness.csv --out /tmp/smoke/res --config /tmp/smoke.yaml > /dev/null 2>&1
python analysis/figures.py --logs /tmp/smoke/out/logs --results /tmp/smoke/res --out /tmp/smoke/fig > /dev/null 2>&1
echo "SMOKE TEST PASSED (numbers are meaningless: fake data, 6 steps)"
