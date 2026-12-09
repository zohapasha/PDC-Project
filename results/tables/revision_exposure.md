# Embedding exposure per border radius (plan 7.2)

Exposure = share of tracklets whose appearance vector leaves their site (tracklets on border cameras; B5 centralized = 100%). Mean over seeds 0-4, joined with E9 bytes to the hub and pairwise F1.

## Normal re-ID

| Radius (s) | Vector cameras | Exposure | MiB to hub | Pairwise F1 |
|---|---|---|---|---|
| B5 centralized | 32 | 100.0% | 25.8 | 0.941 |
| 0 | 5 | 29.3% | 9.2 | 0.933 |
| 10 | 8 | 39.6% | 11.9 | 0.935 |
| 20 | 12 | 54.3% | 15.6 | 0.935 |
| 30 | 16 | 66.2% | 18.6 | 0.937 |
| 45 | 21 | 79.6% | 21.9 | 0.940 |
| all cameras | 32 | 100.0% | 26.8 | 0.941 |

## Hard re-ID

| Radius (s) | Vector cameras | Exposure | MiB to hub | Pairwise F1 |
|---|---|---|---|---|
| B5 centralized | 32 | 100.0% | 30.4 | 0.891 |
| 0 | 5 | 29.3% | 10.6 | 0.827 |
| 10 | 8 | 39.6% | 13.8 | 0.843 |
| 20 | 12 | 54.3% | 18.2 | 0.863 |
| 30 | 16 | 66.2% | 21.7 | 0.876 |
| 45 | 21 | 79.6% | 25.6 | 0.886 |
| all cameras | 32 | 100.0% | 31.4 | 0.889 |

On-demand recovery (E10, branch feat/on-demand-recovery) also exposes the vector of every queried tracklet; it is off by default and not included here.
