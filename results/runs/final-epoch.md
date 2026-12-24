# Run final-epoch

| Metric | Value |
|---|---|
| Steps | 150 (steady window: steps 6-149, 144 steps) |
| Step time median / P95 (s) | 6.962 / 7.685 |
| Supervised tokens/s | 13,061.5 |
| Non-padding tokens/s | 32,125.5 |
| Nominal tokens/s (packs x 2048) | 32,226.3 |
| First step (s) | 18.2 |
| Environment init / model load (s) | 16.2 / 2.2 |
| Training loop / whole job (s) | 1064.0 / 1119.4 |
| Loss first / last step | 1.163641 / 0.754019 |
| Non-finite / skipped steps | 0 / 0 |
| Device memory peak per core / per chip (GiB) | 21.23 / 84.22 |
