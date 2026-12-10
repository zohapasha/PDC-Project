# Cameras supported in real time (plan 7.1)

cameras = max sustained throughput (ev/s) / real-time events per camera per s.
Max throughput = E4 `load=max` rows (mean over seeds, ± 95% CI from t). Rates are computed per workload from the stream itself.

## Synthetic E4 weak

| Sites | Cameras in stream | Events/cam/s | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |
|---|---|---|---|---|---|---|
| 1 | 8 | 0.467 | 3,678 ± 367 | 7,878 ± 785 | 5,354 ± 740 | 11,468 ± 1,585 |
| 2 | 16 | 0.410 | 7,646 ± 857 | 18,660 ± 2,092 | 3,776 ± 262 | 9,217 ± 640 |
| 4 | 32 | 0.449 | 10,573 ± 2,646 | 23,566 ± 5,897 | 2,302 ± 191 | 5,132 ± 425 |
| 8 | 64 | 0.432 | 5,936 ± 1,077 | 13,750 ± 2,494 | 1,355 ± 46 | 3,138 ± 107 |

## Synthetic E4 strong

| Sites | Cameras in stream | Events/cam/s | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |
|---|---|---|---|---|---|---|
| 1 | 32 | 0.671 | 1,613 ± 93 | 2,404 ± 139 | 2,010 ± 137 | 2,996 ± 205 |
| 2 | 32 | 0.671 | 3,565 ± 458 | 5,314 ± 682 | 1,410 ± 89 | 2,101 ± 133 |
| 4 | 32 | 0.671 | 5,102 ± 470 | 7,605 ± 701 | 1,568 ± 459 | 2,337 ± 683 |
| 8 | 32 | 0.671 | 3,729 ± 290 | 5,558 ± 433 | 1,742 ± 108 | 2,596 ± 161 |

## AI City campus (real, 128 cameras, 4 vCPU)

Real-time rate 62.2 ev/s = 0.486 events/cam/s (fixed-load throughput at 4 sites / replay speed 20).

| Sites | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |
|---|---|---|---|---|
| 1 | 932 ± 30 | 1,917 | 1,016 ± 9 | 2,091 |
| 2 | 2,211 ± 84 | 4,549 | 1,447 ± 43 | 2,978 |
| 4 | 3,531 ± 50 | 7,264 | 1,866 ± 32 | 3,839 |

CEN-MT (plan 6.2) is measured in E16 (`revision_efficiency.md`), not in E4.
