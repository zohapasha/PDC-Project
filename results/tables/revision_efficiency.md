# Sequential vs parallel, throughput with repetitions, hub CPU profile (plan 6.2, 9.1–9.5, E16)

E4's strong-scaling campus (8 buildings × 4 cameras, 2,000 people, 30 min; fixed, only the number of sites changes). T1 = one central instance in one process. Tseq = the method's work in one process, in stream order (for ours: VCSync-SEQ, all sites and the hub; for CEN-MT: the hub and every shard). Tpar = multi-process at max speed, processes pinned to cores, mean ± 95% t interval over repetitions. Throughput warm = events after the first 10% of the stream / time to process them (sustained). Comparisons = vectors scored per event, all processes together. Efficiency = Tseq / Tpar / processes.

| Sites | Method | Procs | T1 s | Tseq s | Tpar s | Speed-up vs Tseq | vs T1 | Efficiency | Throughput ev/s | Warm ev/s | Comparisons per event | Hub CPU use |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ours | 2 | 17.6 | 19.3 | 17.9 ± 0.1 | 1.08 | 0.98 | 0.54 | 2170 ± 11 | 1989 ± 10 | 5,381 | 0.15 |
| 1 | B5_centralized | 2 | 17.6 | 17.6 | 13.3 ± 0.3 | 1.32 | 1.32 | 0.66 | 2925 ± 60 | 2653 ± 56 | 5,381 | 0.98 |
| 1 | CEN-MT | 3 | 17.6 | 19.9 | 15.0 ± 0.2 | 1.33 | 1.17 | 0.44 | 2599 ± 41 | 2355 ± 37 | 5,381 | 0.52 |
| 2 | ours | 3 | 25.0 | 19.5 | 10.0 ± 0.5 | 1.96 | 2.50 | 0.65 | 3892 ± 165 | 3541 ± 151 | 3,549 | 0.68 |
| 2 | B5_centralized | 3 | 25.0 | 25.0 | 14.4 ± 0.4 | 1.74 | 1.74 | 0.58 | 2704 ± 72 | 2459 ± 64 | 5,381 | 1.00 |
| 2 | CEN-MT | 5 | 25.0 | 29.1 | 18.7 ± 2.1 | 1.58 | 1.36 | 0.32 | 2114 ± 169 | 1927 ± 139 | 5,381 | 0.46 |
| 4 | ours | 5 | 28.6 | 14.6 | 6.9 ± 0.1 | 2.10 | 4.13 | 0.42 | 5611 ± 85 | 5195 ± 79 | 2,632 | 0.99 |
| 4 | B5_centralized | 5 | 28.6 | 28.6 | 19.5 ± 0.2 | 1.47 | 1.47 | 0.29 | 1993 ± 21 | 1799 ± 19 | 5,381 | 1.00 |
| 4 | CEN-MT | 9 | 28.6 | 34.4 | 21.4 ± 0.1 | 1.61 | 1.34 | 0.18 | 1818 ± 9 | 1640 ± 8 | 5,381 | 0.54 |
| 8 | ours | 9 | 23.8 | 13.8 | 11.3 ± 0.0 | 1.22 | 2.10 | 0.14 | 3424 ± 10 | 3098 ± 10 | 2,163 | 1.00 |
| 8 | B5_centralized | 9 | 23.8 | 23.8 | 22.8 ± 0.1 | 1.05 | 1.05 | 0.12 | 1708 ± 5 | 1541 ± 5 | 5,381 | 1.00 |
| 8 | CEN-MT | 17 | 23.8 | 84.4 | 25.0 ± 0.1 | 3.37 | 0.95 | 0.20 | 1554 ± 5 | 1402 ± 4 | 5,381 | 0.70 |

## Hub CPU by category (share of the hub's handled time, mean over repetitions)

| Sites | Method | decode | record | border_matching | site_match_add | site_match_del | split_ack | split_send | snapshot | shard_dispatch | shard_apply | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ours | 6.0% | 22.7% | 0.0% | 68.4% | 3.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 1 | B5_centralized | 0.3% | 0.0% | 99.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 1 | CEN-MT | 1.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 15.4% | 83.4% | 0.0% |
| 2 | ours | 1.9% | 2.6% | 76.8% | 17.1% | 0.4% | 0.0% | 1.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2 | B5_centralized | 0.3% | 0.0% | 99.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2 | CEN-MT | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 23.7% | 75.3% | 0.0% |
| 4 | ours | 1.1% | 1.5% | 83.8% | 11.0% | 0.2% | 0.0% | 2.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| 4 | B5_centralized | 0.2% | 0.0% | 99.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 4 | CEN-MT | 0.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 16.5% | 82.6% | 0.0% |
| 8 | ours | 0.7% | 0.9% | 90.1% | 6.6% | 0.1% | 0.0% | 1.5% | 0.0% | 0.0% | 0.0% | 0.0% |
| 8 | B5_centralized | 0.2% | 0.0% | 99.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 8 | CEN-MT | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 23.6% | 75.4% | 0.0% |
