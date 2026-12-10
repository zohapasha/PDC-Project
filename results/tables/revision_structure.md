# Tree depth, backup probes and candidates (plan 2.2, E11)

Single centralized instance. Height = longest root-to-leaf path of a person's tree, measured after every merge. Backup links scanned = backup links of the cut subtree examined when a tree match is deleted (all are scanned; the best one reconnects, and no constraint check is needed because it stays inside the same, already feasible person). Synthetic: mean over 5 seeds (max = max over seeds).

| Dataset | Tracklets | Merges | Height after merge mean / p99 / max | Vertex depth mean / p99 / max | Largest person | Cuts | Backup links scanned mean / p99 / max | Cuts repaired by backup | Candidates per tracklet (w) | Vectors scored per tracklet |
|---|---|---|---|---|---|---|---|---|---|---|
| Synthetic normal | 46,085 | 45,272 | 7.6 / 18 / 25 | 7.0 / 18 / 25 | 99 | 15,676 | 70.08 / 494 / 910 | 87% | 7.67 (max 44) | 4,506 |
| Synthetic hard | 46,085 | 46,489 | 7.2 / 18 / 29 | 6.4 / 17 / 29 | 99 | 46,659 | 35.87 / 327 / 834 | 83% | 6.73 (max 46) | 5,332 |
| WILDTRACK test | 671 | 525 | 2.2 / 8 / 8 | 1.3 / 6 / 8 | 20 | 207 | 0.54 / 8 / 27 | 17% | 0.77 (max 8) | 789 |

## Tree height after a merge, by person size

| Dataset | Bin | Ops | Median height | p99 | Max |
|---|---|---|---|---|---|
| Synthetic normal | 2–5 | 16,865 | 1.0 | 3.0 | 3 |
| Synthetic normal | 5–10 | 27,549 | 3.0 | 5.4 | 8 |
| Synthetic normal | 10–20 | 52,893 | 5.0 | 9.0 | 14 |
| Synthetic normal | 20–50 | 112,879 | 9.4 | 16.8 | 25 |
| Synthetic normal | 50–100 | 16,173 | 15.2 | 21.6 | 25 |
| Synthetic hard | 2–5 | 19,897 | 1.0 | 3.0 | 3 |
| Synthetic hard | 5–10 | 31,152 | 3.0 | 6.0 | 8 |
| Synthetic hard | 10–20 | 57,662 | 5.0 | 9.2 | 14 |
| Synthetic hard | 20–50 | 109,312 | 9.2 | 16.8 | 23 |
| Synthetic hard | 50–100 | 14,424 | 14.4 | 21.6 | 29 |
| WILDTRACK test | 2–5 | 372 | 1.0 | 3.0 | 3 |
| WILDTRACK test | 5–10 | 114 | 3.0 | 6.0 | 6 |
| WILDTRACK test | 10–20 | 36 | 6.0 | 8.0 | 8 |
| WILDTRACK test | 20–50 | 3 | 6.0 | 6.0 | 6 |

## Vertex messages per merge/correction, by person size

| Dataset | Bin | Ops | Median messages | p99 | Max |
|---|---|---|---|---|---|
| Synthetic normal | 2–5 | 16,652 | 2.0 | 2.0 | 20 |
| Synthetic normal | 5–10 | 27,422 | 2.0 | 2.0 | 207 |
| Synthetic normal | 10–20 | 52,852 | 2.0 | 2.4 | 1267 |
| Synthetic normal | 20–50 | 113,101 | 2.0 | 2.0 | 5043 |
| Synthetic normal | 50–100 | 16,322 | 2.0 | 78.3 | 11088 |
| Synthetic normal | 100–200 | 10 | 776.5 | 2158.3 | 3211 |
| Synthetic hard | 2–5 | 18,666 | 2.0 | 4.0 | 21 |
| Synthetic hard | 5–10 | 30,291 | 2.0 | 18.4 | 238 |
| Synthetic hard | 10–20 | 57,653 | 2.0 | 71.4 | 1386 |
| Synthetic hard | 20–50 | 110,956 | 2.0 | 149.2 | 3928 |
| Synthetic hard | 50–100 | 15,128 | 2.0 | 700.3 | 8445 |
| Synthetic hard | 100–200 | 21 | 949.0 | 1472.5 | 2880 |
| WILDTRACK test | 2–5 | 405 | 2.0 | 11.0 | 16 |
| WILDTRACK test | 5–10 | 160 | 3.0 | 29.9 | 57 |
| WILDTRACK test | 10–20 | 42 | 2.0 | 87.3 | 114 |
| WILDTRACK test | 20–50 | 4 | 8.5 | 27.6 | 28 |

## Vertex messages per merge/correction, by total tracklets so far

| Dataset | Bin | Ops | Median messages | p99 | Max |
|---|---|---|---|---|---|
| Synthetic normal | fifth 1 of the stream | 42,566 | 2.0 | 2.0 | 1726 |
| Synthetic normal | fifth 2 of the stream | 44,981 | 2.0 | 2.0 | 5043 |
| Synthetic normal | fifth 3 of the stream | 46,318 | 2.0 | 2.4 | 11088 |
| Synthetic normal | fifth 4 of the stream | 46,242 | 2.0 | 2.0 | 9956 |
| Synthetic normal | fifth 5 of the stream | 46,252 | 2.0 | 2.0 | 8609 |
| Synthetic hard | fifth 1 of the stream | 42,908 | 2.0 | 38.4 | 2182 |
| Synthetic hard | fifth 2 of the stream | 46,087 | 2.0 | 89.7 | 3469 |
| Synthetic hard | fifth 3 of the stream | 47,823 | 2.0 | 125.8 | 3638 |
| Synthetic hard | fifth 4 of the stream | 47,687 | 2.0 | 137.7 | 4188 |
| Synthetic hard | fifth 5 of the stream | 48,210 | 2.0 | 145.7 | 8445 |
| WILDTRACK test | fifth 1 of the stream | 44 | 2.0 | 15.7 | 20 |
| WILDTRACK test | fifth 2 of the stream | 142 | 2.0 | 16.6 | 34 |
| WILDTRACK test | fifth 3 of the stream | 149 | 2.0 | 19.6 | 57 |
| WILDTRACK test | fifth 4 of the stream | 98 | 2.0 | 16.5 | 32 |
| WILDTRACK test | fifth 5 of the stream | 178 | 2.0 | 41.3 | 114 |
