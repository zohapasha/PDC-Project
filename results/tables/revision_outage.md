# Hub crash and restart under load (plan 8.2–8.4, E14)

Medium campus at 50× real time, versioned splits. plain = no reliable layer; reliable = sequence numbers + hub snapshot every 5 s, no failure; crash = reliable, hub killed at 40% of the replay and restarted after 5 s from its last snapshot. Mean over seeds. Peak staleness = largest site-arrival → hub-applied delay. Catch-up = restart → hub has applied every frame that reached a site before the restart.

| Variant | F1 | Agreement with plain | Complete | I1–I5 | e2e p50 / p99 ms | Peak staleness s | Catch-up s | Site ev/s in outage (outside) | Site p99 ms in outage (outside) | Snapshots: n, mean / max ms, share of hub time | Frames resent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | 0.957 ± 0.027 | 1.0000 | 3/3 | 3/3 | 0.5 / 2.1 | 0.07 | – | – | – | 0, 0.0 / 0.0, 0.0% | 0 |
| reliable | 0.957 ± 0.027 | 1.0000 | 3/3 | 3/3 | 0.6 / 300.2 | 0.56 | – | – | – | 14, 208.4 / 561.4, 3.9% | 0 |
| crash | 0.951 ± 0.016 | 0.9932 | 3/3 | 3/3 | 0.7 / 10202.8 | 10.91 | 1.43 | 800 (659) | 0.70 (0.77) | 6, 360.6 / 536.6, 6.2% | 8,074 |
