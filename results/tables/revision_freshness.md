# Periodic recomputation (FR-T) and no-constraint online matching (NC) vs ours (plan 6.1, 6.3, E13)

Medium campus, single process, mean over seeds. Update = per-event processing time (ours, NC) or one full recomputation (FR-T). CPU = processing seconds per second of stream (FR-T includes matching, measured as NC's cost; above 1 it cannot keep up in real time). Staleness = time until a new tracklet is in the answer. F1 = pairwise F1 of the answer available at 20 evenly spaced times, mean (and at the end). Backlogged = share of recomputations that outlast T.

| Method | T (s) | Update p50 / p99 ms | CPU per stream-s | Staleness p50 / p99 s | F1 over time | F1 at end | Recomputes | Backlogged |
|---|---|---|---|---|---|---|---|---|
| ours | 0 | 0.364 / 2.41 | 0.0063 | 0.000364 / 0.00241 | 0.985 ± 0.009 | 0.9706 | 0 | 0% |
| NC | 0 | 0.304 / 0.713 | 0.0043 | 0.000304 / 0.000713 | 0.917 ± 0.039 | 0.8860 | 0 | 0% |
| FR-T | 1 | 384 / 1.78e+03 | 0.5023 | 1.21 / 3.24 | 0.985 ± 0.009 | 0.9722 | 3,340 | 21% |
| FR-T | 5 | 442 / 1.8e+03 | 0.1281 | 3.27 / 6.34 | 0.983 ± 0.009 | 0.9722 | 723 | 0% |
| FR-T | 30 | 456 / 1.8e+03 | 0.0249 | 15.7 / 30.7 | 0.972 ± 0.009 | 0.9722 | 120 | 0% |
| FR-T | 60 | 479 / 1.83e+03 | 0.0147 | 30.8 / 60.2 | 0.958 ± 0.007 | 0.9722 | 60 | 0% |
