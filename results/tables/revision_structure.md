# Tree depth, backup probes and candidates (plan 2.2, E11)

Single centralized instance. Height = longest root-to-leaf path of a person's tree, measured after every merge. Backup links scanned = backup links of the cut subtree examined when a tree match is deleted (all are scanned; the best one reconnects, and no constraint check is needed because it stays inside the same, already feasible person). Synthetic: mean over 5 seeds (max = max over seeds).

| Dataset | Tracklets | Merges | Height after merge mean / p99 / max | Vertex depth mean / p99 / max | Largest person | Cuts | Backup links scanned mean / p99 / max | Cuts repaired by backup | Candidates per tracklet (w) | Vectors scored per tracklet |
|---|---|---|---|---|---|---|---|---|---|---|
| Synthetic normal | 45,860 | 45,331 | 7.5 / 18 / 26 | 6.8 / 18 / 26 | 86 | 22,074 | 53.44 / 468 / 1213 | 86% | 7.50 (max 42) | 4,480 |
| Synthetic hard | 45,860 | 46,658 | 7.0 / 18 / 25 | 6.2 / 17 / 25 | 86 | 48,640 | 30.58 / 278 / 803 | 83% | 6.61 (max 46) | 5,301 |
| WILDTRACK test | 671 | 525 | 2.2 / 8 / 8 | 1.3 / 6 / 8 | 20 | 207 | 0.54 / 8 / 27 | 17% | 0.77 (max 8) | 789 |

## Tree height after a merge, by person size

| Dataset | Bin | Ops | Median height | p99 | Max |
|---|---|---|---|---|---|
| Synthetic normal | 2–5 | 19,287 | 1.0 | 3.0 | 3 |
| Synthetic normal | 5–10 | 29,885 | 3.0 | 5.9 | 8 |
| Synthetic normal | 10–20 | 54,923 | 5.0 | 9.2 | 14 |
| Synthetic normal | 20–50 | 108,738 | 9.8 | 17.4 | 25 |
| Synthetic normal | 50–100 | 13,820 | 15.4 | 21.8 | 26 |
| Synthetic hard | 2–5 | 22,638 | 1.0 | 3.0 | 3 |
| Synthetic hard | 5–10 | 33,929 | 3.0 | 6.0 | 8 |
| Synthetic hard | 10–20 | 59,931 | 5.0 | 9.2 | 15 |
| Synthetic hard | 20–50 | 104,861 | 9.2 | 16.8 | 22 |
| Synthetic hard | 50–100 | 11,932 | 14.8 | 21.8 | 25 |
| WILDTRACK test | 2–5 | 372 | 1.0 | 3.0 | 3 |
| WILDTRACK test | 5–10 | 114 | 3.0 | 6.0 | 6 |
| WILDTRACK test | 10–20 | 36 | 6.0 | 8.0 | 8 |
| WILDTRACK test | 20–50 | 3 | 6.0 | 6.0 | 6 |

## Vertex messages per merge/correction, by person size

| Dataset | Bin | Ops | Median messages | p99 | Max |
|---|---|---|---|---|---|
| Synthetic normal | 2–5 | 18,317 | 2.0 | 2.0 | 20 |
| Synthetic normal | 5–10 | 29,460 | 2.0 | 32.7 | 299 |
| Synthetic normal | 10–20 | 55,070 | 2.0 | 84.3 | 1938 |
| Synthetic normal | 20–50 | 109,719 | 2.0 | 154.4 | 6482 |
| Synthetic normal | 50–100 | 14,078 | 2.0 | 347.7 | 10859 |
| Synthetic normal | 100–200 | 9 | 2731.8 | 3992.5 | 10920 |
| Synthetic hard | 2–5 | 20,431 | 2.0 | 4.0 | 20 |
| Synthetic hard | 5–10 | 32,747 | 2.0 | 36.7 | 256 |
| Synthetic hard | 10–20 | 60,182 | 2.0 | 118.5 | 1321 |
| Synthetic hard | 20–50 | 107,338 | 2.0 | 234.4 | 4455 |
| Synthetic hard | 50–100 | 12,803 | 2.0 | 982.4 | 11164 |
| Synthetic hard | 100–200 | 14 | 531.1 | 2477.5 | 7102 |
| WILDTRACK test | 2–5 | 405 | 2.0 | 11.0 | 16 |
| WILDTRACK test | 5–10 | 160 | 3.0 | 29.9 | 57 |
| WILDTRACK test | 10–20 | 42 | 2.0 | 87.3 | 114 |
| WILDTRACK test | 20–50 | 4 | 8.5 | 27.6 | 28 |

## Vertex messages per merge/correction, by total tracklets so far

| Dataset | Bin | Ops | Median messages | p99 | Max |
|---|---|---|---|---|---|
| Synthetic normal | fifth 1 of the stream | 42,521 | 2.0 | 56.4 | 2451 |
| Synthetic normal | fifth 2 of the stream | 45,064 | 2.0 | 91.8 | 4426 |
| Synthetic normal | fifth 3 of the stream | 46,339 | 2.0 | 117.4 | 6482 |
| Synthetic normal | fifth 4 of the stream | 46,350 | 2.0 | 113.9 | 5854 |
| Synthetic normal | fifth 5 of the stream | 46,379 | 2.0 | 146.0 | 10920 |
| Synthetic hard | fifth 1 of the stream | 42,823 | 2.0 | 78.4 | 1238 |
| Synthetic hard | fifth 2 of the stream | 46,455 | 2.0 | 146.2 | 3551 |
| Synthetic hard | fifth 3 of the stream | 48,019 | 2.0 | 203.1 | 4413 |
| Synthetic hard | fifth 4 of the stream | 47,872 | 2.0 | 193.6 | 11164 |
| Synthetic hard | fifth 5 of the stream | 48,346 | 2.0 | 242.7 | 10451 |
| WILDTRACK test | fifth 1 of the stream | 44 | 2.0 | 15.7 | 20 |
| WILDTRACK test | fifth 2 of the stream | 142 | 2.0 | 16.6 | 34 |
| WILDTRACK test | fifth 3 of the stream | 149 | 2.0 | 19.6 | 57 |
| WILDTRACK test | fifth 4 of the stream | 98 | 2.0 | 16.5 | 32 |
| WILDTRACK test | fifth 5 of the stream | 178 | 2.0 | 41.3 | 114 |
