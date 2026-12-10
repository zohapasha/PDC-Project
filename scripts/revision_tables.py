"""Revision-plan tables from existing results (no timed reruns).

  python scripts/revision_tables.py            -> results/tables/revision_*.md

  1. cameras supported   (plan 7.1)  from results/e4_{weak,strong}.csv, real_nvidia_e4.csv
  2. embedding exposure  (plan 7.2)  share of tracklets whose vector leaves its site, per
                                     border radius, joined with E9 bytes and F1
  3. paired statistics   (plan 11)   per-seed / per-scene differences for the comparisons
                                     the text makes; WILDTRACK: bootstrap over GT persons
  4. tree structure      (plan 2.2)  from results/e11_structure*.csv
  5-9. E12 concurrency, E13 FR-T/NC, E14 outage, E15 walking speed, E16 efficiency
       (each skipped until its CSV exists)
Throughput is counted in events (a tracklet or a vector revision), the unit of E4, so the
per-camera rate is events per camera per second of stream time.
"""
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from argus.eval.experiments import generator_config  # noqa: E402
from argus.gen.campus import load_or_generate  # noqa: E402

OUT = "results/tables"
SEEDS = range(5)


def _ci95(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def _write(name, text):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as file:
        file.write(text)
    print(f"wrote {OUT}/{name}")


# ------------------------------------------------------------------ 1. cameras supported
def _synthetic_event_rate_per_camera(kind, n_sites, seed):
    params = {"preset": "medium", "gen": {"cams_per_building": 8, "duration": 1800.0, "p_revise": 0.1}} \
        if kind == "weak" else \
        {"preset": "medium", "gen": {"n_buildings": 8, "cams_per_building": 4, "n_people": 2000,
                                     "duration": 1800.0, "p_revise": 0.1}}
    config = generator_config(params, seed)
    if kind == "weak":
        config = replace(config, n_buildings=n_sites, n_sites=n_sites, n_people=250 * n_sites)
    else:
        config = replace(config, n_sites=n_sites)
    stream = load_or_generate(config)
    return len(stream.event_times) / stream.topology.n_cameras / float(stream.event_times.max())


def cameras_supported():
    lines = ["# Cameras supported in real time (plan 7.1)", "",
             "cameras = max sustained throughput (ev/s) / real-time events per camera per s.",
             "Max throughput = E4 `load=max` rows (mean over seeds, ± 95% CI from t). "
             "Rates are computed per workload from the stream itself.", ""]
    for kind, path in (("weak", "results/e4_weak.csv"), ("strong", "results/e4_strong.csv")):
        table = pd.read_csv(path)
        table = table[table.load == "max"]
        lines += [f"## Synthetic E4 {kind}", "",
                  "| Sites | Cameras in stream | Events/cam/s | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |",
                  "|---|---|---|---|---|---|---|"]
        for n_sites, group in table.groupby("n_sites"):
            rate = np.mean([_synthetic_event_rate_per_camera(kind, int(n_sites), int(seed))
                            for seed in sorted(group.seed.unique())])
            cells = []
            for method in ("ours", "B5_centralized"):
                values = group[group.method == method].throughput_ev_s
                cells += [f"{values.mean():,.0f} ± {_ci95(values):,.0f}",
                          f"{values.mean() / rate:,.0f} ± {_ci95(values) / rate:,.0f}"]
            lines.append(f"| {n_sites} | {int(group.n_cams.iloc[0])} | {rate:.3f} | " + " | ".join(cells) + " |")
        lines.append("")
    real = pd.read_csv("results/real_nvidia_e4.csv")
    # fixed-load runs replay at 20x real time; at 4 sites ours keeps up, so its fixed-load
    # throughput / 20 is the real-time event rate of the campus stream
    real_time_rate = real[(real.load == "fixed") & (real.n_sites == real.n_sites.max())
                          & (real.method == "ours")].throughput_ev_s.mean() / 20.0
    rate = real_time_rate / int(real.n_cams.iloc[0])
    lines += ["## AI City campus (real, 128 cameras, 4 vCPU)", "",
              f"Real-time rate {real_time_rate:.1f} ev/s = {rate:.3f} events/cam/s "
              "(fixed-load throughput at 4 sites / replay speed 20).", "",
              "| Sites | Ours ev/s | Ours cameras | B5 ev/s | B5 cameras |", "|---|---|---|---|---|"]
    real = real[real.load == "max"]
    for n_sites, group in real.groupby("n_sites"):
        cells = []
        for method in ("ours", "B5_centralized"):
            values = group[group.method == method].throughput_ev_s
            cells += [f"{values.mean():,.0f} ± {_ci95(values):,.0f}", f"{values.mean() / rate:,.0f}"]
        lines.append(f"| {n_sites} | " + " | ".join(cells) + " |")
    lines += ["", "CEN-MT (plan 6.2) is measured in E16 (`revision_efficiency.md`), not in E4."]
    _write("revision_cameras_supported.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 2. exposure
def exposure():
    lines = ["# Embedding exposure per border radius (plan 7.2)", "",
             "Exposure = share of tracklets whose appearance vector leaves their site "
             "(tracklets on border cameras; B5 centralized = 100%). Mean over seeds 0-4, "
             "joined with E9 bytes to the hub and pairwise F1.", ""]
    for name, gen in (("normal", {"p_revise": 0.1}),
                      ("hard", {"p_revise": 0.3, "sigma": 0.7, "lookalike_frac": 0.25})):
        path = "results/e9_radius.csv" if name == "normal" else "results/e9_radius_hard.csv"
        e9 = pd.read_csv(path)
        params = {"preset": "medium", "gen": gen}
        records = []
        for seed in SEEDS:
            stream = load_or_generate(generator_config(params, seed))
            records.append({"seed": seed, "radius": "B5", "exposure": 1.0, "vector_cams": stream.topology.n_cameras})
            for radius in sorted(e9.radius.dropna().unique()):
                topology = stream.topology.with_border_radius(radius)
                records.append({"seed": seed, "radius": radius,
                                "exposure": float(topology.is_border_camera[stream.camera_ids].mean()),
                                "vector_cams": int(topology.is_border_camera.sum())})
        exposure_table = pd.DataFrame(records)
        lines += [f"## {name.capitalize()} re-ID", "",
                  "| Radius (s) | Vector cameras | Exposure | MiB to hub | Pairwise F1 |", "|---|---|---|---|---|"]
        for radius, group in exposure_table.groupby("radius", sort=False):
            if radius == "B5":
                rows = e9[e9.method == "centralized"]
                label = "B5 centralized"
            else:
                rows = e9[(e9.method == "ours_two_level_b") & (e9.radius == radius)]
                label = "all cameras" if radius >= 1e8 else f"{radius:g}"
            lines.append(f"| {label} | {group.vector_cams.mean():.0f} | {100 * group.exposure.mean():.1f}% "
                         f"| {rows.total_bytes.mean() / 2**20:.1f} | {rows.pw_f1.mean():.3f} |")
        lines.append("")
    lines.append("On-demand recovery (E10, branch feat/on-demand-recovery) also exposes the vector "
                 "of every queried tracklet; it is off by default and not included here.")
    _write("revision_exposure.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 3. paired statistics
def _paired(table, key, method_a, method_b, metric="pw_f1", where=None):
    table = table if where is None else table[where(table)]
    a = table[table.method == method_a].set_index(key)[metric]
    b = table[table.method == method_b].set_index(key)[metric]
    common = a.index.intersection(b.index)
    delta = (a[common] - b[common]).to_numpy()
    n = len(delta)
    if n == 0:
        return None
    if n > 1 and np.any(delta != 0):
        p_value = stats.wilcoxon(delta, alternative="two-sided").pvalue
    else:
        p_value = float("nan")
    ci = _ci95(delta)
    return {"n": n, "mean": delta.mean(), "ci": ci, "p": p_value,
            "excludes_0": bool(n > 1 and (delta.mean() - ci > 0 or delta.mean() + ci < 0)),
            "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum())}


def _paired_line(label, result):
    if result is None:
        return f"| {label} | – | – | – | – | – |"
    return (f"| {label} | {result['n']} | {result['mean']:+.4f} | ± {result['ci']:.4f} "
            f"| {'**yes**' if result['excludes_0'] else 'no'} | {result['p']:.3f} "
            f"| {result['wins']}/{result['n'] - result['ties']} |")


def paired_statistics():
    header = ["| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |",
              "|---|---|---|---|---|---|---|"]
    lines = ["# Paired statistics (plan 11)", "",
             "Δ = pairwise F1(A) − F1(B) on the same seed (synthetic) or scene (AI City). "
             "With n = 5 the smallest possible two-sided Wilcoxon p is 0.0625, so the test "
             "cannot reach 0.05 at 5 seeds: use the t interval, or move to 10 seeds (plan 11.1).", ""]
    for name, path in (("E1 normal", "results/e1_accuracy.csv"), ("E1 hard", "results/e1_accuracy_hard.csv")):
        table = pd.read_csv(path)
        lines += [f"## {name}", ""] + header
        for a, b in (("ours", "B1_offline"), ("ours", "B3_no_correction"), ("ours", "B4_no_constraints"),
                     ("ours_two_level", "ours"), ("ours_two_level", "ours_two_level_a")):
            lines.append(_paired_line(f"{a} − {b}", _paired(table, "seed", a, b)))
        lines.append("")
    for name, path in (("E9 normal", "results/e9_radius.csv"), ("E9 hard", "results/e9_radius_hard.csv")):
        table = pd.read_csv(path)
        central = table[table.method == "centralized"].set_index("seed").pw_f1
        lines += [f"## {name}: two-level (b) at each radius − centralized", ""] + header
        for radius in sorted(table.radius.dropna().unique()):
            rows = table[(table.method == "ours_two_level_b") & (table.radius == radius)].set_index("seed").pw_f1
            delta = (rows - central.reindex(rows.index)).to_numpy()
            ci = _ci95(delta)
            p_value = stats.wilcoxon(delta).pvalue if np.any(delta != 0) else float("nan")
            label = "all cameras" if radius >= 1e8 else f"{radius:g} s"
            lines.append(_paired_line(f"radius {label}", {
                "n": len(delta), "mean": delta.mean(), "ci": ci, "p": p_value,
                "excludes_0": bool(delta.mean() - ci > 0 or delta.mean() + ci < 0),
                "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum())}))
        lines.append("")
    table = pd.read_csv("results/e7_cross.csv")
    lines += ["## E7: two-level (b) − centralized, per p_cross", ""] + header
    for p_cross in sorted(table.p_cross.unique()):
        lines.append(_paired_line(f"p_cross {p_cross:g}", _paired(
            table, "seed", "ours_two_level", "centralized", where=lambda t: t.p_cross == p_cross)))
    lines.append("")
    table = pd.read_csv("results/real_nvidia_e1.csv")
    lines += ["## AI City per scene (paired by scene, n = 10)", ""] + header
    for a, b in (("ours", "B1_offline"), ("ours", "B3_no_correction"),
                 ("ours_two_level", "ours"), ("ours_two_level", "ours_two_level_a")):
        lines.append(_paired_line(f"{a} − {b}", _paired(table, "scene", a, b)))
    lines += ["", "Per-scene pairwise F1 (plan 10.3):", "",
              "| Scene | Ours | B1 offline | B3 | Two-level (b) |", "|---|---|---|---|---|"]
    pivot = table.pivot_table(index="scene", columns="method", values="pw_f1")
    for scene, row in pivot.iterrows():
        lines.append(f"| {scene} | {row['ours']:.3f} | {row['B1_offline']:.3f} | "
                     f"{row['B3_no_correction']:.3f} | {row['ours_two_level']:.3f} |")
    lines += ["", *_wildtrack_bootstrap()]
    _write("revision_paired_stats.md", "\n".join(lines) + "\n")


def _wildtrack_bootstrap(n_boot=1000, seed=0):
    """Bootstrap over GT persons (plan 11.1.5). A person drawn k times contributes k
    copies; copies after the first get their own predicted labels so a copy can only
    agree with itself, while first copies keep cross-person false merges."""
    from argus.baselines.offline import connected_components, full_recompute
    from argus.eval.metrics import pairwise
    from argus.gen.campus import Stream
    from argus.sync.sim import run_single, run_two_level
    stream = Stream.load("data/real/wildtrack_test.parquet")
    config = dict(window_slack=300.0, tau_keep=0.5, tau_accept=0.5, max_walk_time=600.0)
    engine = run_single(stream, config)[0].engine
    partitions = {"ours": engine.partition(), "B1_offline": full_recompute(engine)[0],
                  "B4_no_constraints": connected_components(engine),
                  "B3_no_correction": run_single(stream, config, mode="no_correction")[0].engine.partition(),
                  "ours_two_level": run_two_level(stream, dict(config, ownership="b"))["hub"].engine.partition()}
    truth = stream.gt_person_ids
    persons = np.unique(truth)
    members = {person: np.nonzero(truth == person)[0] for person in persons}
    predicted = {method: np.array([partition[t] for t in range(stream.n_tracklets)])
                 for method, partition in partitions.items()}
    rng = np.random.default_rng(seed)
    comparisons = (("ours", "B1_offline"), ("ours", "B3_no_correction"),
                   ("ours", "B4_no_constraints"), ("ours_two_level", "ours"))
    deltas = {comparison: [] for comparison in comparisons}
    for _ in range(n_boot):
        draw = rng.choice(persons, size=len(persons), replace=True)
        copy_of = {}
        index, truth_labels, copy_labels = [], [], []
        for slot, person in enumerate(draw):
            copy = copy_of.get(person, 0)
            copy_of[person] = copy + 1
            index.append(members[person])
            truth_labels.append(np.full(len(members[person]), slot))
            copy_labels.append(np.full(len(members[person]), copy))
        index, truth_labels, copy_labels = (np.concatenate(x) for x in (index, truth_labels, copy_labels))
        f1 = {}
        for method, labels in predicted.items():
            boot_labels = labels[index].astype(np.int64) * (copy_labels.max() + 1) + copy_labels
            f1[method] = pairwise(boot_labels, truth_labels)["pw_f1"]
        for a, b in comparisons:
            deltas[(a, b)].append(f1[a] - f1[b])
    full_f1 = {method: pairwise(labels, truth)["pw_f1"] for method, labels in predicted.items()}
    lines = ["## WILDTRACK test (bootstrap over 125 GT persons, 1,000 resamples)", "",
             "| Comparison (A − B) | Δ F1 (full data) | 95% bootstrap interval | Interval excludes 0 |",
             "|---|---|---|---|"]
    for a, b in comparisons:
        low, high = np.percentile(deltas[(a, b)], [2.5, 97.5])
        lines.append(f"| {a} − {b} | {full_f1[a] - full_f1[b]:+.4f} | [{low:+.4f}, {high:+.4f}] "
                     f"| {'**yes**' if low > 0 or high < 0 else 'no'} |")
    return lines


# ------------------------------------------------------------------ 4. structure
def structure():
    lines = ["# Tree depth, backup probes and candidates (plan 2.2, E11)", "",
             "Single centralized instance. Height = longest root-to-leaf path of a person's tree, "
             "measured after every merge. Backup links scanned = backup links of the cut "
             "subtree examined when a tree match is deleted (all are scanned; the best one "
             "reconnects, and no constraint check is needed because it stays inside the "
             "same, already feasible person). Synthetic: mean over 5 seeds (max = max over seeds).", "",
             "| Dataset | Tracklets | Merges | Height after merge mean / p99 / max | Vertex depth mean / p99 / max "
             "| Largest person | Cuts | Backup links scanned mean / p99 / max | Cuts repaired by backup "
             "| Candidates per tracklet (w) | Vectors scored per tracklet |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    by_size = {}
    for name, path in (("Synthetic normal", "results/e11_structure.csv"),
                       ("Synthetic hard", "results/e11_structure_hard.csv"),
                       ("WILDTRACK test", "results/e11_structure_wildtrack.csv")):
        if not os.path.exists(path):
            continue
        table = pd.read_csv(path)
        summary = table[table.row_kind == "summary"]
        mean, top = summary.mean(numeric_only=True), summary.max(numeric_only=True)
        lines.append(
            f"| {name} | {mean.n_tracklets:,.0f} | {mean.n_merges:,.0f} "
            f"| {mean.height_after_merge_mean:.1f} / {mean.height_after_merge_p99:.0f} / {top.height_after_merge_max:.0f} "
            f"| {mean.vertex_depth_mean:.1f} / {mean.vertex_depth_p99:.0f} / {top.vertex_depth_max:.0f} "
            f"| {top.person_size_max:.0f} | {mean.n_cuts:,.0f} "
            f"| {mean.backup_scanned_mean:.2f} / {mean.backup_scanned_p99:.0f} / {top.backup_scanned_max:.0f} "
            f"| {100 * mean.cut_repaired_frac:.0f}% | {mean.candidates_per_tracklet:.2f} (max {top.candidates_max:.0f}) "
            f"| {mean.scored_per_tracklet:,.0f} |")
        by_size[name] = table
    for kind, title, value in (("height_by_person_size", "Tree height after a merge, by person size", "height"),
                               ("messages_by_person_size", "Vertex messages per merge/correction, by person size", "messages"),
                               ("messages_by_graph_size", "Vertex messages per merge/correction, by total tracklets so far", "messages")):
        lines += ["", f"## {title}", "", f"| Dataset | Bin | Ops | Median {value} | p99 | Max |", "|---|---|---|---|---|---|"]
        for name, table in by_size.items():
            rows = table[table.row_kind == kind].copy()
            if kind == "messages_by_graph_size":     # per-seed edges: group by fifth of the stream
                rows["bin_low"] = rows.groupby("seed").bin_low.rank(method="dense")
                rows["bin_high"] = rows.bin_low
            grouped = rows.groupby(["bin_low", "bin_high"]).agg(
                n=("n", "sum"), median=("median", "mean"), p99=("p99", "mean"), max=("max", "max"))
            for (low, high), row in grouped.iterrows():
                if kind == "messages_by_graph_size":
                    label = f"fifth {low:.0f} of the stream"
                else:
                    label = f"≥ {low:,.0f}" if not np.isfinite(high) else f"{low:,.0f}–{high:,.0f}"
                lines.append(f"| {name} | {label} | {row.n:,.0f} | {row['median']:.1f} | {row.p99:.1f} | {row['max']:.0f} |")
    _write("revision_structure.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 5. concurrency (E12)
def _pm(values, digits=3):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.{digits}f} ± {_ci95(values):.{digits}f}" if len(values) > 1 else f"{values.mean():.{digits}f}"


def concurrency():
    lines = ["# Accuracy under concurrent delivery (plan 5, E12)", "",
             "Medium campus, versioned splits, multi-process runtime. Per row: run seeds × "
             "delivery seeds. F1 = pairwise F1 vs GT, mean ± 95% t interval. Agreement = "
             "pairwise F1 against the deterministic in-process run of the same seed. "
             "Invariants: runs where all of I1–I5 hold at quiescence. Speed 50 = 50× real "
             "time (E4's fixed load); 0 = as fast as possible (stress: wall delays become "
             "large stream-time skew).", "",
             "| Re-ID | Speed | Delivery | Runs | F1 | Agreement mean (min) | I1–I5 hold | Stale ACKs | "
             "Quiescence s | Settled p50 / p99 ms |", "|---|---|---|---|---|---|---|---|---|---|"]
    found = False
    for label, path in (("normal", "results/e12_concurrency.csv"), ("hard", "results/e12_concurrency_hard.csv")):
        if not os.path.exists(path):
            continue
        found = True
        table = pd.read_csv(path)
        invariant_columns = [column for column in table.columns if column.startswith("inv_")]
        table["all_invariants"] = table[invariant_columns].astype(bool).all(axis=1)
        for (speed, mode), rows in table.groupby(["speed", "mode"], sort=False):
            if mode == "deterministic" and speed != 0:
                continue
            speed_label = "–" if mode == "deterministic" else ("max" if speed == 0 else f"{speed:g}×")
            lines.append(
                f"| {label} | {speed_label} | {mode} | {len(rows)} | {_pm(rows.pw_f1)} "
                f"| {rows.agree_deterministic.mean():.4f} ({rows.agree_deterministic.min():.4f}) "
                f"| {int(rows.all_invariants.sum())}/{len(rows)} | {rows.stale_acks.mean():.1f} "
                f"| {rows.get('quiescence_s', pd.Series([np.nan])).mean():.2f} "
                f"| {rows.get('settled_ms_p50', pd.Series([np.nan])).mean():.1f} / "
                f"{rows.get('settled_ms_p99', pd.Series([np.nan])).mean():.1f} |")
    if found:
        _write("revision_concurrency.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 6. FR-T and NC (E13)
def freshness():
    path = "results/e13_freshness.csv"
    if not os.path.exists(path):
        return
    table = pd.read_csv(path)
    table = table[table.method != "B1_cost_grid"]
    lines = ["# Periodic recomputation (FR-T) and no-constraint online matching (NC) vs ours (plan 6.1, 6.3, E13)", "",
             "Medium campus, single process, mean over seeds. Update = per-event processing "
             "time (ours, NC) or one full recomputation (FR-T). CPU = processing seconds per "
             "second of stream (FR-T includes matching, measured as NC's cost; above 1 it "
             "cannot keep up in real time). Staleness = time until a new tracklet is in the "
             "answer. F1 = pairwise F1 of the answer available at 20 evenly spaced times, "
             "mean (and at the end). Backlogged = share of recomputations that outlast T.", "",
             "| Method | T (s) | Update p50 / p99 ms | CPU per stream-s | Staleness p50 / p99 s "
             "| F1 over time | F1 at end | Recomputes | Backlogged |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (method, period), rows in table.groupby(["method", "period_s"], sort=False):
        mean = rows.mean(numeric_only=True)
        lines.append(
            f"| {method} | {period:g} | {mean.update_ms_p50:.3g} / {mean.update_ms_p99:.3g} "
            f"| {mean.cpu_per_stream_s:.4f} | {mean.staleness_s_p50:.3g} / {mean.staleness_s_p99:.3g} "
            f"| {_pm(rows.f1_mean)} | {mean.f1_final:.4f} | {mean.n_recomputes:,.0f} "
            f"| {100 * mean.frac_backlogged:.0f}% |")
    _write("revision_freshness.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 7. outage (E14)
def outage():
    path = "results/e14_outage.csv"
    if not os.path.exists(path):
        return
    table = pd.read_csv(path)
    invariant_columns = [column for column in table.columns if column.startswith("inv_")]
    table["all_invariants"] = table[invariant_columns].astype(bool).all(axis=1)
    lines = ["# Hub crash and restart under load (plan 8.2–8.4, E14)", "",
             "Medium campus at 50× real time, versioned splits. plain = no reliable layer; "
             "reliable = sequence numbers + hub snapshot every 5 s, no failure; crash = "
             "reliable, hub killed at 40% of the replay and restarted after 5 s from its last "
             "snapshot. Mean over seeds. Peak staleness = largest site-arrival → hub-applied "
             "delay. Catch-up = restart → hub has applied every frame that reached a site "
             "before the restart.", "",
             "| Variant | F1 | Agreement with plain | Complete | I1–I5 | e2e p50 / p99 ms | Peak staleness s "
             "| Catch-up s | Site ev/s in outage (outside) | Site p99 ms in outage (outside) "
             "| Snapshots: n, mean / max ms, share of hub time | Frames resent |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for variant, rows in table.groupby("variant", sort=False):
        mean = rows.mean(numeric_only=True)
        if variant == "crash":
            catch_up = f"{mean.catch_up_s:.2f}"
            site_rate = f"{mean.site_ev_s_in_outage:.0f} ({mean.site_ev_s_outside:.0f})"
            site_p99 = f"{mean.site_ms_p99_in_outage:.2f} ({mean.site_ms_p99_outside:.2f})"
        else:
            catch_up = site_rate = site_p99 = "–"
        lines.append(
            f"| {variant} | {_pm(rows.pw_f1)} | {mean.agree_plain:.4f} "
            f"| {int(rows.complete.sum())}/{len(rows)} | {int(rows.all_invariants.sum())}/{len(rows)} "
            f"| {mean.e2e_ms_p50:.1f} / {mean.e2e_ms_p99:.1f} | {mean.peak_staleness_s:.2f} "
            f"| {catch_up} | {site_rate} | {site_p99} "
            f"| {mean.n_snapshots:.0f}, {mean.snapshot_ms_mean:.1f} / {mean.snapshot_ms_max:.1f}, "
            f"{100 * mean.snapshot_share_of_hub_wall:.1f}% | {mean.n_resent:,.0f} |")
    _write("revision_outage.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 8. walking speed (E15)
def walking():
    lines = ["# Faster walkers vs walking-time margin (plan 10.4, E15)", "",
             "Medium campus, mean over seeds. A share of people walk faster than the nominal "
             "minimum walking time (actual/minimum 0.7–0.95); the constraints use D·(1 − margin). "
             "Blocked = true consecutive transitions faster than the constraint allows. "
             "Infeasible = true persons the constraints reject (includes a generator case no "
             "margin fixes: a walk into an overlapping view and back while still visible).", "",
             "| Re-ID | Fast share | Margin | Blocked true transitions | Infeasible true persons "
             "| Ours F1 | B1 F1 | B4 F1 |", "|---|---|---|---|---|---|---|---|"]
    found = False
    for label, path in (("normal", "results/e15_walking.csv"), ("hard", "results/e15_walking_hard.csv")):
        if not os.path.exists(path):
            continue
        found = True
        table = pd.read_csv(path)
        for (share, margin), rows in table.groupby(["fast_walker_frac", "margin"]):
            by_method = {method: group for method, group in rows.groupby("method")}
            ours = by_method["ours"]
            lines.append(
                f"| {label} | {share:g} | {margin:g} | {ours.gt_n_violating.mean():,.0f} "
                f"({100 * ours.gt_frac_violating.mean():.1f}%) | {ours.gt_infeasible_persons.mean():.1f} "
                f"| {_pm(ours.pw_f1)} | {_pm(by_method['B1_offline'].pw_f1)} "
                f"| {_pm(by_method['B4_no_constraints'].pw_f1)} |")
    if found:
        _write("revision_walking.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 9. efficiency (E16)
def efficiency():
    path = "results/e16_efficiency.csv"
    if not os.path.exists(path):
        return
    table = pd.read_csv(path)
    lines = ["# Sequential vs parallel, throughput with repetitions, hub CPU profile (plan 6.2, 9.1–9.5, E16)", "",
             "E4's strong-scaling campus (8 buildings × 4 cameras, 2,000 people, 30 min; fixed, "
             "only the number of sites changes). T1 = one central instance in one process. Tseq = the method's work in "
             "one process, in stream order (for ours: VCSync-SEQ, all sites and the hub; for "
             "CEN-MT: the hub and every shard). Tpar = multi-process at max speed, processes "
             "pinned to cores, mean ± 95% t interval over repetitions. Throughput warm = "
             "events after the first 10% of the stream / time to process them (sustained). "
             "Comparisons = vectors scored per event, all processes together. Efficiency = "
             "Tseq / Tpar / processes.", "",
             "| Sites | Method | Procs | T1 s | Tseq s | Tpar s | Speed-up vs Tseq | vs T1 | Efficiency "
             "| Throughput ev/s | Warm ev/s | Comparisons per event | Hub CPU use |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    share_columns = [column for column in table.columns if column.startswith("hub_share_")]
    profile_lines = ["", "## Hub CPU by category (share of the hub's handled time, mean over repetitions)", "",
                     "| Sites | Method | " + " | ".join(column[len("hub_share_"):] for column in share_columns) + " |",
                     "|---|---|" + "---|" * len(share_columns)]
    for (n_sites, method), rows in table.groupby(["n_sites", "method"], sort=False):
        mean = rows.mean(numeric_only=True)
        lines.append(
            f"| {n_sites} | {method} | {mean.n_processes:.0f} | {mean.T1_s:.1f} | {mean.Tseq_s:.1f} "
            f"| {_pm(rows.Tpar_s, 1)} | {mean.speedup_vs_seq:.2f} | {mean.speedup_vs_T1:.2f} "
            f"| {mean.efficiency:.2f} | {_pm(rows.throughput_ev_s, 0)} | {_pm(rows.throughput_warm_ev_s, 0)} "
            f"| {mean.comparisons_per_event:,.0f} | {mean.hub_cpu_util:.2f} |")
        profile_lines.append(f"| {n_sites} | {method} | "
                             + " | ".join(f"{100 * mean[column]:.1f}%" for column in share_columns) + " |")
    _write("revision_efficiency.md", "\n".join(lines + profile_lines) + "\n")


if __name__ == "__main__":
    structure()
    exposure()
    cameras_supported()
    paired_statistics()
    concurrency()
    freshness()
    outage()
    walking()
    efficiency()
