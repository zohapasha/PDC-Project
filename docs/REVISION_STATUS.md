# VCSync revision plan: status against the code

Branch `feat/revision-cheap-musts`, 2026-12-10. This maps each item of the revision plan
(Dec 9, 2026) to the code and the results. All synthetic numbers are from generator v2
(no re-entry into a camera the person is still visible in), rerun with
`scripts/run_revision.sh`. Tables are in `results/tables/revision_*.md` (rebuild with
`python scripts/revision_tables.py`).

## Findings that change the paper text

1. **Tree depth is not logarithmic.** Height after a merge grows with person size: median
   1 for persons of 2–4 tracklets, 5 at 10–19, about 15 at 50–99. On the medium campus,
   mean height is 7.6, p99 18 and max 25 (hard: max 29). Mean vertex depth is 7.0 normal,
   6.4 hard. AI City: max height 23, max depth 15. Report the mean next to p99 and max,
   not as a bound.
2. **Cost follows person size, not graph size.** The median merge or correction costs 2
   vertex messages at every graph size. The tail grows with person size (normal p99:
   2 under 50 tracklets, 78 at 50–99; hard: 700 at 50–99).
3. **Backup reconnection scans every backup link of the cut subtree** (normal mean 70,
   p99 494, max 910; 87% of cuts repaired. AI City max 408, 81% repaired). No constraint
   check runs per link, because the replacement stays inside the same feasible person.
   The plan's "stop at the first feasible backup" (2.2) and line 15 of Algorithm 1 do not
   apply. Describe the probe as one scan that picks the strongest link.
4. **Two-level vs centralized (10 seeds, paired):**
   - Normal: Δ F1 −0.012 ± 0.003. Hard: −0.061 ± 0.010. Both CIs exclude 0, 0/10 seeds
     better. At 5 seeds the normal CI included 0; at 10 it does not. The loss is real
     but small in the normal setting.
   - It shrinks with the radius. It is within noise at radius 45 (normal) and with all
     cameras sending vectors (hard).
   - E7: two-level is 0.002–0.017 below centralized at every p_cross, and every CI
     excludes 0.
   - AI City: −0.001 ± 0.003 (no difference). NLPR: equal within 0.01.
5. **Ours vs B1 (offline):**
   - Synthetic: slightly but consistently below (normal −0.002 ± 0.001, hard
     −0.009 ± 0.001; 0/10 seeds better). Say "within 0.01 of", not "matches".
   - AI City: +0.010 ± 0.012 by scene (CI includes 0), so "beats B1" is not supported.
   - WILDTRACK: −0.001, bootstrap [−0.008, +0.006]. NLPR: within ±0.012.
6. **Corrections help (ours vs B3):** synthetic normal +0.012 and hard +0.020 (10/10
   seeds). AI City +0.086 (10/10 scenes). Not significant on WILDTRACK (+0.009, bootstrap
   [−0.019, +0.036]).
7. **Option b vs option a:** b is better in every paired comparison (synthetic +0.012 /
   +0.018, AI City +0.019; CIs exclude 0).
8. **Exposure:** radius 0 exposes 29% of tracklets' vectors. Reaching centralized F1 in the
   hard setting needs radius 45, which exposes 79% (B5: 100%).
9. **Cameras supported** (about 0.45–0.67 events per camera per second):
   - Synthetic strong scaling at 4 sites: ours about 7,600 cameras vs about 2,300 for B5.
   - AI City at 4 sites: 7,264 vs 3,839.
   - At 1 site B5 serves more than ours (weak: 11,470 vs 7,880), since ours runs a site
     plus a hub.
10. **Concurrent delivery (E12, multi-process):**
    - At 50× real time, F1 equals the deterministic run (agreement ≥ 0.999 under every
      delay model), and I1–I5 hold in every run.
    - At maximum speed, agreement drops to about 0.87 and F1 drops to 0.83 (normal; hard:
      0.73–0.74). This is an overload effect, not a safety failure: invariants still hold
      in every run (all runs), but the hub's queue grows (settle p99 3–4.5 s) and the
      processing order differs. The paper should give the load at which results are
      deterministic.
11. **Freshness (E13):**
    - Ours: update p50 0.36 ms, p99 2.4 ms, F1 0.97 at the end.
    - NC (online matching without constraints): F1 0.89.
    - FR-T (periodic recompute) reaches the same final F1, but each recompute takes about
      0.4–1.8 s. At T = 1 s it uses half a core and is backlogged 21% of the time. At
      T = 60 s, staleness is up to 60 s and F1 over time is 0.958 vs 0.985.
12. **Hub crash (E14):**
    - With snapshots every 5 s and a 5 s outage, the hub restarts and every run
      completes. I1–I5 hold.
    - F1 is 0.951 vs 0.957 (agreement 0.993), catch-up takes 1.4 s, and peak staleness is
      10.9 s.
    - Sites keep their rate during the outage. Snapshots cost 4–6% of hub time.
13. **Faster walkers (E15):**
    - When some people walk faster than the nominal minimum, the constraints block true
      transitions and F1 falls (20% fast walkers: 0.97 → 0.83).
    - A margin of 0.2 recovers only part of this. A margin of 0.3 covers the slowest-fast
      ratio (0.7) and restores F1 to 0.964.
    - With no fast walkers, each 0.1 of margin costs about 0.003 F1.
    - Real data: NLPR blocks 10–13% of true transitions at margin 0, 1.3–3% at 0.1, and
      ≤1.5% at 0.2. AI City blocks 1.9% at 0 and 1.1% at 0.1–0.3, with F1 flat.
    - **Decision:** the real-data default margin is now 0.2 (`estimate_topology`,
      `build_split_streams`). WILDTRACK is unchanged (all D = 0). AI City E1 at 0.2 equals
      0.1 (margin sweep). NLPR improves (subset 4 normal: 0.924 → 0.970, now above B4 at 0.960).
14. **Efficiency (E16, 10 repetitions, pinned cores):**
    - Ours at 4 sites: 6.9 s vs 14.6 s sequential (speed-up 2.1×, 4.1× vs one central
      instance), 5,600 ev/s.
    - B5 and CEN-MT stay at 1,500–2,900 ev/s, since every event still crosses the hub.
    - At 8 sites ours falls back to 3,400 ev/s. The hub is 100% busy, 90% of it on border
      matching. That is the bottleneck to name in the paper.
    - Comparisons per event: ours 2,163–5,381 vs 5,381 for central.
15. **Neo4j sink (E8):** sustains 16k–40k deltas/s (batch 500–20,000), 640–1,540× the
    stream's 26 deltas/s.

## Item-by-item status

| # | Item | Priority | Status |
|---|---|---|---|
| 1 | Overlap closure, shared compatibility, counterexample | Must | **Done.** Union-find closure; both checks use `ConstraintChecker.compatible`; counterexample and randomized tests. Closure counts: WILDTRACK 21 → 21; AI City adds pairs in every scene (8–24 detected → 24–45 closed, `real_nvidia_profile.json`). |
| 2 | Merge sorted lists, first conflicting pair | Must | **Already in code.** `can_merge` returns the witness pair. |
| 3 | Depth, backup probes, candidate window | Must | **Done (E11)**, synthetic, WILDTRACK and AI City (`revision_structure.md`, `real_nvidia_e11.csv`). |
| 4 | Correction path vs Algorithm 1 | Should | **Done.** Rollback restores trees, backup links and labels; line 15 does not apply (finding 3). |
| 5 | Versioned split requests, stale ACKs | Must | **Done.** Versions on SplitRequest/SplitAck; stale ACKs counted (E12). |
| 6 | Invariants I1–I5 in the randomized tester | Must | **Done.** Checked in `sim` and after every E12/E14 run. |
| 7 | Accuracy under concurrent delivery | Must | **Done (E12)**, synthetic and AI City (`revision_concurrency.md`, `real_nvidia_e12.csv`). |
| 8 | FR-T | Should | **Done (E13).** |
| 9 | CEN-MT | Should | **Done** (`argus/sync/sharded.py`, mode `central_mt`; E16). |
| 10 | NC latency | Should | **Done (E13).** |
| 11 | Cameras supported | Must | **Done** (`revision_cameras_supported.md`). |
| 12 | Embedding exposure per radius | Must | **Done** (`revision_exposure.md`). |
| 13–15 | Sequence numbers, snapshots, outage, duplicates | Should | **Done (E14).** |
| 16–20 | VCSync-SEQ, CIs/pinning, hub profile, event definition | Should | **Done (E16).** The 8 vCPU rerun (19) ran on this 12-core machine with pinned cores, not a separate 8 vCPU box. |
| 21 | MTMMC | Should | **Replaced by NLPR_MCT** (real trajectories, simulated appearance; `scripts/run_nlpr.py`, `real_nlpr.md`). MTMMC is still possible if access arrives. |
| 22 | Walking-time margin check | Must | **Done** on AI City (Kaggle, `real_nvidia_margin.csv`) and NLPR. |
| 23 | Missing metrics | Must | **Done.** B-cubed, P/R, IDF1 and per-scene F1 in every E1 output. |
| 24 | Varying walking speeds | Should | **Done (E15)**: `fast_walker_frac`, `fast_walker_slack`. |
| 25 | Paired statistics | Must | **Done at 10 seeds** for E1, E7, E9; AI City by scene; WILDTRACK by bootstrap. |
