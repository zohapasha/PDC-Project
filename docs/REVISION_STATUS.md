# VCSync revision plan: status against the code

Branch `feat/revision-cheap-musts`, 2026-12-09. This maps each item of the revision plan
(Dec 9, 2026) to the code as it is, and lists what this branch added. Tables are in
`results/tables/revision_*.md` (rebuild with `python scripts/revision_tables.py`).

## Findings that change the paper text

1. **Tree depth is not logarithmic (plan 2.1 confirmed).** Height after a merge grows with
   person size: median 1 for persons of 2–4 tracklets, 5 at 10–19, about 15 at 50–99. Over
   45k merges on the medium campus, p99 is 18 and the maximum 26 (persons of at most 86
   tracklets). Mean vertex depth is 6.8 (normal) and 6.2 (hard), close to the 6.5 in the
   paper. Report 6.5 as an empirical mean next to p99 and max, not as a bound.
2. **Cost follows person size, not graph size.** The median merge or correction costs 2
   vertex messages at every graph size. The tail grows with person size (p99: 2 messages
   for persons under 5, 348 for persons of 50–99). Over the stream the tail also grows
   (p99 56 → 146 from the first to the last fifth), because persons get bigger, not
   because the graph does. Say both.
3. **Backup reconnection scans every backup link of the cut subtree** (mean 53, p99 468,
   max 1,213 per cut on normal; 86% of cuts are repaired). No constraint check runs per
   link: the replacement link stays inside the same, already feasible person. The plan's
   "stop at the first feasible backup" (2.2) and line 15 of its Algorithm 1 do not apply to
   this engine. Describe the probe as one scan that picks the strongest link.
4. **Two-level vs centralized (plan 11, paired over seeds):**
   - Normal: Δ F1 −0.008 ± 0.008 (95% CI includes 0). The text should not claim a
     loss in the normal setting.
   - Hard: Δ −0.064 ± 0.021 (CI excludes 0, 0/5 seeds better). The loss is real.
   - It shrinks with the radius and is within noise only with all cameras sending
     vectors.
   - E7: two-level is 0.004–0.012 below centralized at every p_cross, with the CI
     excluding 0 in 5 of 6 settings.
5. **Ours vs B1 (offline):**
   - Synthetic: ours is slightly but consistently below B1 (normal −0.003 ± 0.001,
     hard −0.010 ± 0.002; 0/5 seeds better). Say "within 0.01 of", not "matches".
   - AI City: +0.010 ± 0.012 by scene (8 of 9 non-tied scenes better, but the CI
     includes 0), so "beats B1" is not supported.
   - WILDTRACK: −0.001, bootstrap interval [−0.008, +0.006].
6. **Corrections help (ours vs B3):**
   - Significant on synthetic data (normal +0.012, hard +0.022) and on AI City
     (+0.086, Wilcoxon p = 0.002, 10/10 scenes).
   - Not significant on WILDTRACK (+0.009, bootstrap [−0.019, +0.036]).
7. **Option b vs option a:** b is better in every paired comparison (synthetic and AI City
   CIs exclude 0).
8. **Statistics at 5 seeds:** with n = 5, a two-sided Wilcoxon test cannot reach
   p < 0.05 (the minimum is 0.0625). Use the t interval, or move to 10 seeds (plan 11.1).
9. **Exposure (plan 7.2):** radius 0 exposes 29% of tracklets' embeddings. Reaching
   centralized F1 in the hard setting needs radius 45, which exposes 80% (B5: 100%).
10. **Cameras supported (plan 7.1):** at about 0.45–0.67 events per camera per second:
    - Synthetic strong scaling: ours serves about 7,000 cameras at 4 sites vs about
      1,850 for B5.
    - AI City campus: 7,264 vs 3,839 at 4 sites.
    - At 1 site B5 serves more than ours (weak: 11,530 vs 6,965 cameras), since ours
      runs a site plus a hub. Throughput is in events (tracklets plus vector revisions),
      so the per-camera rate is in events too.

## Item-by-item status

| # | Item | Priority | Status |
|---|---|---|---|
| 1 | Overlap closure, shared compatibility, counterexample | Must | **Already in code.** `overlap_groups()` is union-find, and both checks use `ConstraintChecker.compatible`. This branch adds the counterexample as a fixed test, a randomized test that always contains a non-transitive chain, and closure counts in the real-data pipeline. WILDTRACK: 21 detected pairs, 21 after closure (closure adds nothing). AI City counts come with the next Kaggle run. |
| 2 | Merge sorted lists, return first conflicting pair | Must | **Already in code.** `can_merge` returns the witness pair. It joins the two sorted lists with timsort, which is linear on two runs. |
| 3 | Depth, backup probes, candidate window | Must | **Done (E11).** `configs/e11_structure*.yaml`, `results/tables/revision_structure.md`. Engine counters: `IdentityEngine.cut_stats`, `IdentityNode.n_candidates_total`. AI City needs a Kaggle run. |
| 4 | Correction path vs Algorithm 1 | Should | **Mostly already in code.** The snapshot rollback restores trees, backup links and labels. A rejected new match stays stored as a scored match (not accepted, not a backup link). Line 15 does not apply (finding 3). |
| 5 | Versioned split requests, stale ACKs | Must | Not done. No versions in the protocol today. |
| 6 | Invariants I1–I5 in the randomized tester | Must | Partly. I1, I2 and the hub-side I4 (site persons inside hub persons) are tested in `sim`. I3 and the site-side blocked-pair check need item 5. |
| 7 | Accuracy under concurrent delivery | Must | Not done. `mp.py` already returns hub and site partitions; the delay injector and its runs are missing. |
| 8–10 | FR-T, CEN-MT, NC latency | Should | Not done. |
| 11 | Cameras supported | Must | **Done.** `results/tables/revision_cameras_supported.md`. No CEN-MT row (item 9). |
| 12 | Embedding exposure per radius | Must | **Done.** `results/tables/revision_exposure.md`. |
| 13–15 | Sequence numbers, snapshots, outage, duplicates | Should | Not done. |
| 16–20 | VCSync-SEQ, efficiency/CIs/pinning, hub profile, 8 vCPU rerun, event definition | Should | Not done. |
| 21 | MTMMC | Should | Blocked on dataset access. |
| 22 | Walking-time margin check | Must | Not done. Not informative on WILDTRACK (one overlap group, D = 0). Needs the AI City run on Kaggle. |
| 23 | Missing metrics | Must | **Mostly already computed.** B-cubed, precision, recall and IDF1 are in every E1 CSV; WILDTRACK IDF1 is 0.540. This branch adds per-scene F1 for the AI City scenes (`revision_paired_stats.md`). Only the paper is missing them. |
| 24 | Varying walking speeds | Should | Partly. The generator already draws an actual/minimum walking ratio of 1.0–1.4 (`walk_slack`). Walkers faster than the nominal minimum are not simulated. |
| 25 | Paired statistics | Must | **Done for 5 seeds**, AI City by scene and WILDTRACK by bootstrap over persons (`revision_paired_stats.md`). The rerun at 10 seeds is not done. |
