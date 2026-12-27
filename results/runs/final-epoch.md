# Run final-epoch

| Metric | Value |
|---|---|
| Steps | 150 (steady window: steps 6-149, 144 steps) |
| Step time median / P95 (s) | 5.638 / 5.700 |
| Supervised tokens/s | 16,479.5 |
| Non-padding tokens/s | 40,532.3 |
| Nominal tokens/s (packs x 2048) | 40,659.5 |
| First step (s) | 15.2 |
| Environment init / model load (s) | 15.8 / 2.2 |
| Training loop / whole job (s) | 851.7 / 894.2 |
| Loss first / last step | 1.163641 / 0.755012 |
| Non-finite / skipped steps | 0 / 0 |
| Device memory peak per core / per chip (GiB) | 22.67 / 89.78 |
