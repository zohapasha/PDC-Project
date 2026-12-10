# Accuracy under concurrent delivery (plan 5, E12)

Medium campus, versioned splits, multi-process runtime. Per row: run seeds × delivery seeds. F1 = pairwise F1 vs GT, mean ± 95% t interval. Agreement = pairwise F1 against the deterministic in-process run of the same seed. Invariants: runs where all of I1–I5 hold at quiescence. Speed 50 = 50× real time (E4's fixed load); 0 = as fast as possible (stress: wall delays become large stream-time skew).

| Re-ID | Speed | Delivery | Runs | F1 | Agreement mean (min) | I1–I5 hold | Stale ACKs | Quiescence s | Settled p50 / p99 ms |
|---|---|---|---|---|---|---|---|---|---|
| normal | – | deterministic | 3 | 0.957 ± 0.027 | 1.0000 (1.0000) | 3/3 | 18.0 | nan | nan / nan |
| normal | 50× | mp_no_delay | 9 | 0.957 ± 0.007 | 0.9999 (0.9997) | 9/9 | 21.2 | 0.00 | 1.1 / 4.1 |
| normal | 50× | mp_uniform | 9 | 0.957 ± 0.007 | 0.9999 (0.9997) | 9/9 | 65.8 | 0.04 | 38.7 / 59.4 |
| normal | 50× | mp_heavy | 9 | 0.957 ± 0.007 | 0.9995 (0.9990) | 9/9 | 127.1 | 0.05 | 93.5 / 393.1 |
| normal | max | mp_no_delay | 9 | 0.830 ± 0.063 | 0.8666 (0.7930) | 9/9 | 305.8 | 2.46 | 142.1 / 3357.8 |
| normal | max | mp_uniform | 9 | 0.826 ± 0.068 | 0.8624 (0.7378) | 9/9 | 304.9 | 6.48 | 118.5 / 3479.7 |
| normal | max | mp_heavy | 9 | 0.831 ± 0.059 | 0.8679 (0.7721) | 9/9 | 317.0 | 8.05 | 362.6 / 3784.2 |
| hard | – | deterministic | 3 | 0.854 ± 0.051 | 1.0000 (1.0000) | 3/3 | 22.7 | nan | nan / nan |
| hard | 50× | mp_no_delay | 9 | 0.854 ± 0.014 | 0.9995 (0.9991) | 9/9 | 22.8 | 0.00 | 1.3 / 3.7 |
| hard | 50× | mp_uniform | 9 | 0.854 ± 0.014 | 0.9995 (0.9993) | 9/9 | 46.4 | 0.03 | 39.6 / 58.3 |
| hard | 50× | mp_heavy | 9 | 0.854 ± 0.014 | 0.9991 (0.9986) | 9/9 | 99.7 | 0.06 | 140.6 / 397.0 |
| hard | max | mp_no_delay | 9 | 0.730 ± 0.052 | 0.8610 (0.7696) | 9/9 | 307.8 | 2.64 | 1580.9 / 3738.0 |
| hard | max | mp_uniform | 9 | 0.740 ± 0.046 | 0.8712 (0.7827) | 9/9 | 324.6 | 6.86 | 2370.3 / 4339.9 |
| hard | max | mp_heavy | 9 | 0.739 ± 0.048 | 0.8696 (0.7858) | 9/9 | 308.2 | 7.55 | 2681.6 / 4534.9 |
