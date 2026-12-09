# Cameras supported in real time (plan 7.1)

cameras = max sustained throughput (ev/s) / real-time events per camera per s.
Max throughput = E4 `load=max` rows (mean over seeds, ± 95% CI from t). Rates are computed per workload from the stream itself.

## Synthetic E4 weak

| Sites | Cameras in stream | Events/cam/s | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |
|---|---|---|---|---|---|---|
| 1 | 8 | 0.469 | 3,266 ± 541 | 6,965 ± 1,154 | 5,406 ± 985 | 11,530 ± 2,100 |
| 2 | 16 | 0.413 | 6,678 ± 1,340 | 16,161 ± 3,244 | 3,502 ± 260 | 8,475 ± 628 |
| 4 | 32 | 0.450 | 7,674 ± 625 | 17,052 ± 1,389 | 2,107 ± 246 | 4,683 ± 547 |
| 8 | 64 | 0.431 | 5,928 ± 833 | 13,770 ± 1,936 | 1,231 ± 36 | 2,859 ± 84 |

## Synthetic E4 strong

| Sites | Cameras in stream | Events/cam/s | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |
|---|---|---|---|---|---|---|
| 1 | 32 | 0.673 | 1,174 ± 58 | 1,745 ± 87 | 1,465 ± 65 | 2,176 ± 97 |
| 2 | 32 | 0.673 | 2,430 ± 66 | 3,610 ± 98 | 993 ± 68 | 1,476 ± 101 |
| 4 | 32 | 0.673 | 4,718 ± 567 | 7,011 ± 843 | 1,246 ± 406 | 1,851 ± 603 |
| 8 | 32 | 0.673 | 4,130 ± 359 | 6,137 ± 534 | 1,567 ± 31 | 2,328 ± 47 |

## AI City campus (real, 128 cameras, 4 vCPU)

Real-time rate 62.2 ev/s = 0.486 events/cam/s (fixed-load throughput at 4 sites / replay speed 20).

| Sites | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |
|---|---|---|---|---|
| 1 | 932 ± 30 | 1,917 | 1,016 ± 9 | 2,091 |
| 2 | 2,211 ± 84 | 4,549 | 1,447 ± 43 | 2,978 |
| 4 | 3,531 ± 50 | 7,264 | 1,866 ± 32 | 3,839 |

CEN-MT (plan 6.2) is not implemented, so it has no row.
