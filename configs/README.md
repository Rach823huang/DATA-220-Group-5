Locked settings. Change only with group agreement and a note in `docs/protocol.md`.
- `protocol.yaml`: every training / sharpness / statistics setting (read by all scripts)
- `val_indices.json`: the locked 5,000-image validation split (500 per class, split seed 42)
- `chosen_lrs.sh`: Phase B learning rates. Member C fills these in after Phase A and sets `CHOSEN=1`
