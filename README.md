# ARGUS — Parallel Vertex-Centric Synchronization Toward a Central Graph

Implementation and experiment harness for the ARGUS paper (FAST-NUCES Lahore:
Ammar Bin Mudassar, Muhammad Ammar Hussain, Zoha Pasha).

Every tracklet is a vertex. Accepted matches inside a person form one tree, with spare
accepted matches kept as *backup links*. Merges, conflict resolution and deletions are
vertex programs that touch only the persons involved. Each site runs this engine on its
own cameras and streams only the **changes** to a hub. The hub runs the **same engine**
to build the central (global) graph, and sends a `SplitRequest` back when global
evidence shows a site match is wrong.

## Install

```bash
uv venv .venv --python 3.12          # or: python -m venv .venv
uv pip install -r requirements.txt    # or: pip install -r requirements.txt
python -m pytest -q                   # 26 tests, ~12k Hypothesis cases, ~1 min
```

## Reproduce every number and figure

```bash
bash scripts/run_revision.sh          # every synthetic experiment (generator v2) + figures + tables, ~10 h on 12 cores
bash scripts/run_all.sh               # original E1-E9 set (5 seeds) + figures
# or one experiment at a time:
python scripts/run_experiment.py configs/e1_accuracy.yaml --seeds 0-9 --jobs 10 --fresh
python scripts/make_figures.py        # reads results/*.csv only -> results/figures/*.pdf, results/tables/
python scripts/revision_tables.py     # revision tables -> results/tables/revision_*.md
python scripts/run_nlpr.py            # NLPR_MCT trajectories with simulated re-ID
python scripts/calibrate.py           # similarity histograms (add --real <train.parquet>)
```

Each result row stores the seed, the config hash, the git commit, the CPU, core counts,
RAM, and the Python version. Timed experiments (E2, E3, E4, E13, E16) and the ones that
spawn processes (E12, E14, E16) run seeds one after another; close other apps and keep the
machine from sleeping while they run. The rest run seeds in parallel. E8 needs a running
Neo4j container (`docker start argus-neo4j`) and is not in `run_revision.sh`.

| Config | Exp. | Claim | Output |
|---|---|---|---|
| `e1_accuracy.yaml`, `e1_accuracy_hard.yaml` | E1 accuracy (10 seeds) | C1 | `tables/e1_*.{md,tex}`, `tables/revision_paired_stats.md` |
| `e2_incremental.yaml` | E2 incremental vs full recompute | C2 | `fig_e2_incremental` |
| `e3_corrections.yaml` | E3 cost of corrections vs B2 | C2 | `fig_e3_corrections`, `tables/e3_summary` |
| `e4_weak.yaml`, `e4_strong.yaml` | E4 scaling with sites (multi-process) | C3 | `fig_e4_{weak,strong}`, `tables/revision_cameras_supported.md` |
| `e5_bytes.yaml` | E5 bytes to hub vs B5/B6 | C3 | `fig_e5_bytes` |
| `e6_noise.yaml` | E6 re-ID noise sweep | C1, C2 | `fig_e6_noise` |
| `e7_cross.yaml` | E7 cross-site movement, option (b) / (a) vs centralized (10 seeds) | C3, C4 | `fig_e7_cross` |
| `e8_neo4j.yaml` | E8 Neo4j sink throughput, stored graph = hub partition | C3 | `tables/e8_neo4j` |
| `e9_radius.yaml`, `e9_radius_hard.yaml` | E9 hub matching radius: bytes vs accuracy (10 seeds) | C1, C3 | `fig_e9_radius*`, `tables/revision_exposure.md` |
| `e11_structure*.yaml` | E11 tree height, backup scans, candidates | C2 | `tables/revision_structure.md` |
| `e12_concurrency*.yaml` | E12 accuracy and I1–I5 under concurrent delivery | C4 | `tables/revision_concurrency.md` |
| `e13_freshness.yaml` | E13 ours vs FR-T (periodic recompute) vs NC | C2 | `tables/revision_freshness.md` |
| `e14_outage.yaml` | E14 hub crash and restart from snapshot | C4 | `tables/revision_outage.md` |
| `e15_walking*.yaml` | E15 faster walkers vs walking-time margin | C1 | `tables/revision_walking.md` |
| `e16_efficiency.yaml` | E16 Tseq/Tpar, CEN-MT, hub CPU profile (10 reps, pinned) | C3 | `tables/revision_efficiency.md` |
| `real_wildtrack.yaml` | E1 on WILDTRACK (OSNet features) | C1 | `tables/real_wildtrack` |

## Headline results (synthetic generator v2; E1/E7/E9 10 seeds, others 3–5; 12-core / 32 GB Windows machine, 2026-12-10)

Two-level = site engines plus a hub (option b, SplitRequest) unless stated otherwise. Full
tables are in `results/tables/`; the paper-facing findings are in `docs/REVISION_STATUS.md`.

| Exp | Result |
|---|---|
| E1 (medium, ~46k tracklets) | Ours pairwise F1 **0.970**, IDF1 0.960, **0 violations**. B1 offline 0.973, B3 no-correction 0.958, B4 no-constraints 0.887 with ~34 violations. Agreement with B1: 0.995. Two-level: option b 0.958, option a 0.946. |
| E1 hard | Ours 0.922 vs B1 0.930, B3 0.902, B4 0.772 (83 violations). Two-level at the minimum-bytes radius: option b 0.860, option a 0.842. E9 shows this gap closing with a larger radius. |
| E2 | Per-update latency at 200k tracklets: **3.1 ms mean / 7.5 ms p99**, growing slowly with graph size. One full recompute (B1) takes **12.3 s** and grows super-linearly. |
| E3 | Corrections vs B2 (whole-person rebuild): p50 **0.20 vs 0.74 ms**, p99 **3.8 vs 24.7 ms**, 3.2× fewer vertex messages (234 vs 744), 18.0 vs 26.7 vertices touched, identical F1 (0.941). About 63% of deleted tree matches are repaired via a backup link. |
| E4 weak (250 people/site) | Max throughput **3.7k → 7.6k → 10.6k ev/s** at 1 → 2 → 4 sites, then 5.9k at 8 sites because the hub saturates. B5 centralized *drops* from 5.4k to 1.4k ev/s. At fixed load, p99 for ours stays at **1.4–2.8 ms**; B5 reaches **13 s** at 8 sites. |
| E4 strong (2000 people, 32 cams) | **1.6k → 3.6k → 5.1k ev/s** (1 → 2 → 4 sites), 3.7k at 8 sites. B5 stays at 1.4–2.0k ev/s. At fixed load, p99 for ours is 2–8 ms vs 0.1–9.5 s for B5. |
| E5 | Bytes to hub: ours **9.2 MiB** (SplitRequest 0.02 MiB), B5 26.0 MiB, B6 22–445 MiB (T = 30 s … 1 s), with 0.5–15 s staleness for B6. |
| E6 | F1 stays at ≥ 0.95 up to σ = 0.7, then collapses for all methods (by σ = 0.9). Ours ≥ B3 ≥ B4 up to σ = 0.8. |
| E7 | As p_cross goes from 0.05 to 0.5, agreement with centralized is 0.99 → 0.98 for option b and 0.99 → 0.96 for option a. Option b F1 is 0.958–0.960 vs centralized 0.962–0.975. |
| E8 (Neo4j 5, batched UNWIND) | The stream produces 26 BelongsTo deltas/s (94k per run). The sink sustains **16k–40k deltas/s** (batch 500 → 20 000): 640–1540× headroom, flush p99 63–560 ms. The stored graph equals the hub partition in **5/5** runs. |
| E9 (hub matching radius) | Normal: option b 0.958 → 0.971 as bytes go from 9.0 to 25.3 MiB (centralized 0.970 at 24.5 MiB). Hard: 0.860 → 0.922 (centralized 0.922); radius 45 s gives 0.918 at 24.6 MiB. |
| E11 | Tree height after a merge grows with person size (median 1 at 2–4 tracklets, ~15 at 50–99; max 25). Median vertex messages per merge or correction: 2 at every graph size. |
| E12 | At 50× real time, multi-process runs agree ≥ 0.999 with the deterministic run under every delay model; I1–I5 hold in all runs. At max speed the hub overloads and agreement drops to ~0.87 (invariants still hold). |
| E13 | Ours: update p99 2.4 ms, F1 0.97. NC (no constraints): 0.89. FR-T: each recompute 0.4–1.8 s; T = 1 s is backlogged 21% of the time; T = 60 s is up to 60 s stale. |
| E14 | Hub killed at 40% and restarted from a 5 s snapshot after 5 s: all runs complete, I1–I5 hold, F1 0.951 vs 0.957, catch-up 1.4 s. |
| E15 | 20% faster walkers cut F1 0.97 → 0.83 at margin 0; margin 0.3 restores 0.964. Each 0.1 of margin costs ~0.003 F1 when nobody is faster. |
| E16 | At 4 sites ours runs in 6.9 s vs 14.6 s sequential (2.1×; 4.1× vs one central instance), 5.6k ev/s; B5 and CEN-MT stay at 1.5–2.9k ev/s. At 8 sites the hub is 100% busy, 90% of it on border matching. |
| Real: WILDTRACK test (671 tracklets, 125 people) | Ours F1 0.314 / IDF1 0.540, 0 violations; B1 0.315; B3 0.305; B4 0.034 with 12 violations; two-level b 0.316 (agreement 0.994). Low absolute accuracy because association is appearance-only (see below). |
| Real: NLPR_MCT (simulated re-ID) | Ours within ±0.016 of B1 on all 4 subsets; 0 violations vs 1–4 for B4. Margin 0 blocks 10–13% of true transitions; 0.2 blocks ≤ 1.5% (`tables/real_nlpr.md`). |

Limits to report: the hub saturates beyond about 4 sites (E4, E16). At the minimum-bytes
radius the two-level design loses accuracy compared with centralized, significantly in both
settings at 10 seeds (E1, E9). Buying it back costs bytes and exposure (E9). Overload at
max speed makes multi-process results order-dependent (E12). Absolute accuracy on WILDTRACK
is low.

## Layout

```
argus/common/   topology (shortest walking-time metric, overlap groups, sites, border cams),
                constraints (linear feasibility check), types
argus/core/     engine.py (merge / conflict resolution / cut + backup reconnection / B2, B3 modes),
                vertex.py (vertex-program scheduler + message counters), matcher.py (windowed
                cosine candidates on per-camera ring buffers), node.py (matcher + engine)
argus/gen/      campus.py synthetic campus generator -> Parquet stream (+ topology.json)
argus/data/     wildtrack.py, mtmmc.py, tracklets.py (GT boxes -> tracklets, topology
                estimation, threshold choice), features.py (OSNet on Colab)
argus/sync/     protocol.py (msgpack messages), nodes.py (Site, Hub, CentralHub),
                sim.py (deterministic in-process drivers), mp.py (multi-process pyzmq runtime)
argus/baselines/offline.py  B1 full recompute (also the offline reference), B4 no constraints
argus/eval/     metrics (pairwise, B-cubed, IDF1, violations, agreement), experiments E1–E7,
                harness, sysinfo
argus/sink/     neo4j_sink.py (optional, batched UNWIND; off for all timed runs)
```

Baselines: **B1** full recompute (Kruskal over all stored matches), **B2** `mode="component"`
(on any cut, rebuild the whole person), **B3** `mode="no_correction"`, **B4** connected
components without constraints, **B5** `CentralHub` (sites forward everything with vectors),
**B6** `sim.b6_bytes` (periodic full-table sync).

## Where this differs from the written plan (update the Methodology section)

1. **Hub protocol: the hub mirrors site matches and can send them back (option b).** Sites send
   `TrackletRecord` (every tracklet, no vector), `BorderTracklet`/`BorderRevise` (vectors,
   only for cameras within `border_radius` of a cross-site entrance) and
   `EdgeAdd(a, b, score)`/`EdgeDel` for every change to their match trees. The hub runs the
   unmodified engine on all of this, with site matches at their **real scores**. So it
   resolves conflicts exactly as a single instance would. When it cuts or rejects a site
   match, it sends `SplitRequest(a, b)`. The site deletes and blocks the match, then
   streams the resulting deltas back. Invariant I4 (every site person lies inside one
   global person) holds whenever no `SplitRequest` is outstanding. Tests cover this for the
   in-process and the multi-process runtime.
   - The site is authoritative for its scores: the hub never re-scores a site match, and the
     site sends score changes as `EdgeAdd`.
   - Option (a) (`engine: {ownership: a}`) mirrors site matches as +∞ edges. The hub then
     never cuts them, and I4 holds by construction. But a site's mistakes (it cannot see a
     person's visits in other buildings) become permanent. In E1-hard this cost
     0.08 pairwise F1. Option (a) is kept as an ablation (E1, E7, E9).
   - With no cross-site candidates, two-level equals centralized exactly under both options
     (`tests/test_equivalence.py`).
   - Hub fast path: a merge of two *site-pure* hub persons (one site, joined only by that
     site's matches) needs no constraint check, because the union is a subset of a feasible
     site person.

2. **The constraint lemma needed a fix.** "Check each pair of consecutive visits" is wrong
   once overlap groups exist. Take cam 0 then cam 1 (which overlaps cam 0) ending later, then
   cam 0 again while the first visit is still running. The latest-ending earlier visit is on
   cam 1, so that check misses the same-camera overlap. The correct linear check compares each
   visit with (i) the latest-ending earlier visit and (ii) the latest-ending earlier visit on
   the same camera. The proof is in `argus/common/constraints.py`. The check is tested against
   an all-pairs brute force on 3,000 random cases. Hypothesis found a real engine failure
   caused by the original version.
3. **Conflict resolution is atomic.** If the new match turns out to be the weakest after some
   cuts, every cut is rolled back from a snapshot of the two persons involved. The snapshot
   costs O(|A|+|B|) copies. It counts toward latency but not toward vertex messages.
4. **The smaller side is relabelled on a split** (union-by-size in reverse). The deltas are
   still exactly that side's tracklets.
5. **Matching window.** A candidate must satisfy
   `t.ts − D(c′,c) − W ≤ u.te ≤ t.ts − D(c′,c)`, so W is slack *on top of* the minimum
   walking time. With the plan's `W = 120 s` taken as an absolute window, people could never
   be matched between buildings 60–300 s apart. Defaults: `W = 300 s`, `τ_keep = 0.5`,
   `τ_accept = 0.6`, `D_max = 600 s`.
6. **Rejected matches are not retried** when a later split would make them feasible. The
   offline reference (B1) does retry them, which accounts for the remaining disagreement
   (agreement ≈ 0.99).
7. **Synthetic defaults:** σ = 0.5, σ_cam = 0.3, rests with a mean of 120 s,
   `p_frag = 0.1`. A true pair scores ≈ 0.75 on average; a random pair ≈ 0.
8. **Two runtimes.** `sim.py` delivers site messages to the hub immediately and in stream
   order, so it is deterministic; E1, E5 and E7 use it. `mp.py` is the real multi-process
   system used for E4. Its cross-site interleaving is nondeterministic, so the hub result
   varies slightly between runs (agreement with `sim` ≈ 0.96).
9. **Not implemented:** `tc netem` network delay (single Windows machine; all processes talk over
   loopback TCP). MTMMC is not run: the team has to request access. The loader assumes a
   MOT-style layout.
10. **IDF1 with GT boxes:** every frame belongs to exactly one tracklet, so
    IDF1 = IDTP / total frames, with IDTP taken from the optimal assignment between
    predicted and GT identities. Synthetic "frames" are duration × 10 fps. For very large
    instances, the assignment keeps only the 8 heaviest predicted IDs per GT ID, which
    gives a lower bound.
11. **Constraint check windowing.** When merging a small person S into a large one L, only
    L's visits within max walking time + longest visit of S's visits can conflict. The check
    runs on that slice. This is exact (proof in `constraints.py`, tested against brute force).

## Real data: WILDTRACK (run), MTMMC (needs access)

```bash
# 1. download + extract (the official zip has >4 GB offsets written without zip64;
#    extract per entry at offset ± 2^32, every file is CRC-checked)
# 2. OSNet-AIN x1.0 trained on all of MSMT17 (cross-domain), CPU is enough (~8 min)
.venv-feat/Scripts/python.exe scripts/extract_features.py wildtrack     --root data/raw/Wildtrack_extract/Wildtrack_dataset --out data/real/wildtrack
# 3. tracklets from GT boxes, temporal split 100 s train / 100 s test, walking times and
#    overlap groups from train, features centred with the train mean, tau chosen on train
python scripts/prepare_real.py wildtrack --root data/raw/Wildtrack_extract/Wildtrack_dataset     --vec data/real/wildtrack_vec.npy --prov data/real/wildtrack_prov.npy     --sites "0,1,2,3;4,5,6" --out data/real/wildtrack          # -> tau_accept = 0.5
python scripts/run_experiment.py configs/real_wildtrack.yaml --seeds 0 --fresh
```

WILDTRACK test split (671 tracklets, 125 people, 7 overlapping cameras split into 2 sites):

| Method | Pairwise P / R / F1 | B³ F1 | IDF1 | Violations | Agreement w/ B1 |
|---|---|---|---|---|---|
| Ours | 0.338 / 0.293 / **0.314** | 0.521 | 0.540 | 0 | 0.884 |
| Ours two-level (option b) | 0.342 / 0.293 / 0.316 | 0.522 | 0.541 | 0 | 0.890 |
| Ours two-level (option a) | 0.331 / 0.291 / 0.310 | 0.519 | 0.539 | 0 | 0.867 |
| B1 offline | 0.340 / 0.294 / 0.315 | 0.520 | 0.536 | 0 | 1.000 |
| B3 no correction | 0.322 / 0.289 / 0.305 | 0.518 | 0.539 | 0 | 0.717 |
| B4 no constraints | 0.018 / 0.438 / 0.034 | 0.488 | 0.398 | 12 | 0.068 |

The relative claims hold on real appearance features:
- ours ≈ the offline optimum;
- corrections help (B3 is lower);
- without constraints, merges chain through the whole crowd (B4: F1 0.03, 12 physical violations);
- two-level ≈ centralized.

**Absolute accuracy is low, and the paper should say why.** WILDTRACK is one plaza seen
by 7 overlapping cameras. Every camera pair overlaps (D = 0, one overlap group), so the
walking-time constraints carry no information beyond "not twice on the same camera". Association
is then appearance-only, across very different viewpoints of a dense crowd. True-match AUC of
the centred OSNet features is 0.83 (mean cosine 0.27 for true pairs vs 0.00 for false pairs).
Multi-view methods on WILDTRACK use ground-plane geometry, which we do not. **MTMMC** is the
dataset that matches the setting (a multi-building campus with real walking times). Request
access, then use `argus/data/mtmmc.py`. It *assumes* a MOT-format `gt/gt.txt` per camera
with global IDs, so check that against the release.

## Real data on Kaggle: NVIDIA MTMC_Tracking_2024 (AI City 2024 Track 1)

Dataset: [`nvidia/PhysicalAI-SmartSpaces`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces)
on Hugging Face, subset `MTMC_Tracking_2024`, CC-BY-4.0, no request form. It has 90
synthetic indoor scenes (warehouses, hospitals, retail) with 7–16 cameras each, people
with IDs that are consistent across cameras, and public ground truth for the test
scenes too. Loader: `argus/data/nvidia_mtmc.py`. Sites are spatially contiguous groups
of cameras, ordered by the mean floor position of the people each camera sees
(`site_map_by_fov`).

Everything runs **on Kaggle** (GPU + internet). The local machine only builds and pushes
the kernel and pulls results back; no video or ground truth is downloaded locally.

```bash
python kaggle-run/build.py smoke            # modes: smoke | full | campus | e4
kaggle kernels push -p kaggle-run/smoke
kaggle kernels status ammarhussain16/argus-nvidia-mtmc-smoke
PYTHONUTF8=1 kaggle kernels output ammarhussain16/argus-nvidia-mtmc-smoke     -p kaggle-run/output/smoke --file-pattern "(results/|\.log$)"   # results + log only
```

`build.py` embeds the current working tree (argus/, scripts/, tests/, configs/) in the
kernel script, so no GitHub push is needed. On Kaggle, the kernel:
1. installs the missing packages and fetches the OSNet-AIN MSMT17 weights;
2. runs the test suite (and stops if it fails);
3. runs `scripts/nvidia_pipeline.py`.

The pipeline handles one scene at a time: download, GT tracklets, OSNet features from
the videos on the GPU, delete the videos, then a temporal train/test split. Walking
times, overlap groups, centering and tau are fitted on train. Then it runs:
- **Per scene:** E1 + E5 on test, with the scene's cameras split into 2 sites (one building).
- **Campus:** several 16-camera scenes are combined into one stream. Each scene is a
  building, with disjoint cameras and people, all on one clock. Buildings are grouped into
  1/2/4 sites. E4 runs strong scaling on it (multi-process, timed), plus E1 and E5 at the
  largest site count.

| Mode | What it runs | Kaggle time (measured) |
|---|---|---|
| `smoke` | E1/E5 on scene_061; campus of scene_061–062, 1–2 sites, 1 seed | 20 min |
| `full` | E1/E5 on scene_061–070, then the campus (scene_071–078) | 1 h 25 min for the 10 scenes |
| `campus` | campus only: scene_071–078 (128 cams), E1/E5 at 4 sites, E4 1/2/4 sites | 2 h 38 min |
| `e4` | E4 only, CPU, on the features cached by `campus` (attached as kernel input) | 20 min |

The results in the repository come from `full` (its 10 per-scene runs; its campus part
stopped on a broken video in the release, see below), then `campus`, then `e4`. Features
take about 8.5 min per 10-camera scene and 15 min per 16-camera scene on a Kaggle GPU kernel.

**Broken video in the release:** `test/scene_071/camera_0649/video.mp4` is a 262 KB stub
(no moov atom). The other cameras' videos are 115–304 MB. It is the only such file
among the 30 test scenes. The pipeline now checks every video and drops cameras it cannot
read (logged, and recorded as `dropped_cam_ids` in the profile).

**BLAS threads in E4:** by default, every process (hub, sites, player) starts one
math-library thread per core. On a 4-vCPU machine that oversubscribes the CPU: in the
first E4 run, ours *fell* from 996 to 432 ev/s as sites were added
(`results/real_nvidia_e4_blas_default.csv`). The real-data E4 config therefore sets
`blas_threads: 1` (every child process, both methods). Synthetic configs do not set it,
so their results reproduce unchanged.

Outputs: `results/real_nvidia_{e1,e5,e4}.csv`, `results/real_nvidia_campus_{e1,e5}.csv`,
`results/real_nvidia_profile.json` (per-scene data statistics, timings and topology:
overlap groups, border cameras, walking times), `results/tables/real_nvidia_e1.md`
and `results/tables/real_nvidia_campus.md`.

### Results (Kaggle, 2026-11-07)

**Per scene** (test scenes 061–070, 10 cameras and 20–25 people each, 800 s, 6,637 test
tracklets in total, 2 sites per scene). Mean ± std over the 10 scenes:

| Method | Pairwise F1 | IDF1 | Violations | Agreement w/ B1 |
|---|---|---|---|---|
| Ours | **0.738 ± 0.086** | 0.929 | 0 | 0.922 |
| Ours two-level (option b) | 0.738 ± 0.085 | 0.928 | 0 | 0.925 (0.987 w/ centralized) |
| Ours two-level (option a) | 0.718 ± 0.092 | 0.919 | 0 | 0.885 (0.917 w/ centralized) |
| B1 offline | 0.729 ± 0.095 | 0.928 | 0 | 1.000 |
| B3 no correction | 0.653 ± 0.114 | 0.872 | 0 | 0.777 |
| B4 no constraints | 0.183 ± 0.170 | 0.309 | 20 in total | 0.188 |

- Ours beats B3 in every scene. Against B1 it is above in 8 of 10 scenes, tied in 1 and below in 1 (scene_067: 0.808 vs 0.831).
- Option b ≥ option a, as on synthetic data.
- The hub sent 18–469 SplitRequests per scene, so the correction path is exercised.
- Bytes inside one building: ours 26.4 MiB vs B5 26.1 MiB over the 10 scenes. People
  visit 8–9 of the 10 cameras, so every camera is a border camera and the two-level
  design saves nothing within a building.
- The indoor cameras overlap heavily: 1–3 overlap groups per scene. Within a
  building, the constraints mostly enforce "not in two places at once".

**Campus** (scene_071–078: 8 buildings × 16 cameras = 128 cameras, 255 people,
12,892 test tracklets, 4 sites):
- Accuracy: ours F1 0.746 / IDF1 0.908, 0 violations; B1 0.739, B3 0.635, B4 0.091
  with 16 violations.
- Bytes: ours **0.78 MiB vs 50.8 MiB** for B5 (65×), with no staleness; B6 needs
  15.5 MiB for 0.5 s staleness.
- Caveat: nobody moves between the buildings (each scene is its own synthetic world).
  So no camera is a border camera, the hub needs no vectors, two-level equals
  centralized by construction, and there are 0 SplitRequests. The paper should present
  this as *independent* buildings.

**E4 on the campus** (4 vCPU, 1 BLAS thread per process, 3 seeds):

| Sites | Ours max ev/s | B5 max ev/s | Ours e2e p99 | B5 e2e p99 |
|---|---|---|---|---|
| 1 | 932 | 1,016 | 4.1 ms | 8.7 s |
| 2 | 2,211 | 1,447 | 4.5 ms | 8.6 s |
| 4 | **3,531** (3.8×) | 1,866 | 29 ms | 11.0 s |

At 20× real time (about 1,240 ev/s offered), neither method keeps up with 1 site. With
2 and 4 sites, ours keeps up with p99 ≤ 6.1 ms, while B5 has p99 of 1.5–3.5 s. With 4
sites, the machine runs 6 processes on 4 vCPUs, so the 4-site numbers are a lower bound.
Full tables: `results/tables/real_nvidia_e1.md`, `results/tables/real_nvidia_campus.md`.

### Revision run (Kaggle T4, 2026-12-10, scenes 061–070)

`python kaggle-run/build.py revision` re-extracts features and runs E1, E5, E11, E12 and a
walking-time margin sweep per scene (`results/real_nvidia_{e1,e5,e11,e12,margin}.csv`,
`results/real_nvidia_profile.json`).
- E1 is unchanged from the November run (ours 0.738, B1 0.729, B3 0.653).
- Overlap closure adds pairs in every scene: 8–24 detected → 24–45 after closure.
- E12: multi-process runs agree 0.978–0.982 with the deterministic run. I1–I5 hold in
  every run, with 0 violations.
- E11: max tree height 23, max vertex depth 15, 81% of cuts repaired by a backup link.
- Margin: 1.9% of true test transitions are blocked at margin 0 and 1.1% at 0.1–0.3.
  F1 is flat (0.738).

## Real data: NLPR_MCT (real trajectories, simulated re-ID)

`python scripts/run_nlpr.py` downloads the NLPR_MCT ground truth (subsets 1–4, 3–5
non-overlapping cameras). It keeps the real tracklets, times and walking times, and draws
appearance vectors from the synthetic normal and hard models, with 5 seeds each. The
split is temporal 50/50, and walking times and tau come from train. Results are in
`results/tables/real_nlpr.md`.
- Ours is within ±0.016 of B1 and has 0 violations (B4: 1–4).
- B4 beats ours only on subset 4 normal (0.960 vs 0.924).
- At margin 0, 10–13% of real test transitions are faster than the train estimate. A
  margin of 0.1–0.2 brings that to ≤ 3%. On subset 4 normal, ours goes 0.924 → 0.970 at
  margin 0.2.

## Limitations to state in the paper

- Python implementation on one machine. Sites and hub are separate processes over ZeroMQ, but there is no real network: we did not use `tc netem` delay or loss.
- GT tracklets, not tracker output.
- The hub processes metadata for every tracklet, so it saturates at about 4 sites (E4, E16; hub CPU ≈ 1.0, 90% border matching at 8 sites). Values slightly above 1.0 are BLAS threads.
- Greedy online decisions (agreement with offline ≈ 0.995 normal, 0.98 hard).
- Two-level vs centralized accuracy is a bytes trade-off (E9). At the cheapest radius, the hard setting loses 0.06 F1 and the normal setting 0.012.
- Real data:
  - WILDTRACK is small (2 × 100 s, 7 overlapping cameras) and appearance-only.
  - NVIDIA MTMC 2024 is rendered (synthetic people in indoor scenes), with heavily
    overlapping cameras inside each building. Its "campus" combines independent scenes,
    so it has no movement between buildings.
  - MTMMC (a real multi-building campus with real walking times) was not obtained in time;
    NLPR_MCT gives real trajectories and walking times but simulated appearance.
  - Real-data E4 ran on a 4-vCPU Kaggle machine; the 12-core synthetic E4 remains the
    main scaling evidence.
