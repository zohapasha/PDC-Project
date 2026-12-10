# Embedding exposure per border radius (plan 7.2)

Exposure = share of tracklets whose appearance vector leaves their site (tracklets on border cameras; B5 centralized = 100%). Mean over seeds 0-4, joined with E9 bytes to the hub and pairwise F1.

## Normal re-ID

| Radius (s) | Vector cameras | Exposure | MiB to hub | Pairwise F1 |
|---|---|---|---|---|
| B5 centralized | 32 | 100.0% | 24.5 | 0.970 |
| 0 | 5 | 29.2% | 9.0 | 0.958 |
| 10 | 8 | 39.5% | 10.7 | 0.960 |
| 20 | 12 | 54.3% | 14.4 | 0.964 |
| 30 | 16 | 66.0% | 17.5 | 0.967 |
| 45 | 21 | 79.4% | 21.0 | 0.969 |
| all cameras | 32 | 100.0% | 25.3 | 0.971 |

## Hard re-ID

| Radius (s) | Vector cameras | Exposure | MiB to hub | Pairwise F1 |
|---|---|---|---|---|
| B5 centralized | 32 | 100.0% | 28.8 | 0.922 |
| 0 | 5 | 29.2% | 10.4 | 0.860 |
| 10 | 8 | 39.5% | 12.4 | 0.871 |
| 20 | 12 | 54.3% | 16.8 | 0.895 |
| 30 | 16 | 66.0% | 20.5 | 0.908 |
| 45 | 21 | 79.4% | 24.6 | 0.918 |
| all cameras | 32 | 100.0% | 29.7 | 0.922 |

On-demand recovery (E10, branch feat/on-demand-recovery) also exposes the vector of every queried tracklet; it is off by default and not included here.
