"""NLPR_MCT trajectories with simulated re-ID (see argus/data/nlpr_mct.py).

  python scripts/run_nlpr.py [--seeds 0-4] [--jobs 3]
      -> results/real_nlpr.csv, results/tables/real_nlpr.md

Per subset (1-4), appearance setting (normal, hard) and appearance seed:
  GT boxes -> tracklets (1 s gap) -> temporal split 50/50 -> walking times and overlap
  groups from train (margin 0.1), tau chosen on train -> E1 on test (ours, B1, B3, B4,
  two-level with the cameras split into 2 sites).
Margin check (plan 10.4): for margins 0-0.3, the test transitions the train-estimated
walking times would block, and ours' F1 with that margin (tau kept).
Trajectories and walking times are real; appearance vectors are simulated.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from argus.data import nlpr_mct, tracklets  # noqa: E402
from argus.eval.experiments import DEFAULT_ENGINE_CONFIG, e1_accuracy  # noqa: E402

RAW = "data/raw/nlpr_mct"
OUT = "data/real/nlpr"
MARGINS = (0.0, 0.05, 0.1, 0.2, 0.3)


def parse_seeds(spec):
    if "-" in spec:
        low, high = spec.split("-")
        return list(range(int(low), int(high) + 1))
    return [int(value) for value in spec.split(",")]


def run_one(task):
    subset, noise, seed = task
    boxes = nlpr_mct.load_boxes(nlpr_mct.annotation_path(RAW, subset))
    n_cameras = int(boxes.camera_id.max()) + 1
    site_of_camera = [camera * 2 // n_cameras for camera in range(n_cameras)]
    table = tracklets.boxes_to_tracklets(boxes, fps=nlpr_mct.FPS, gap_s=1.0)
    final, provisional = nlpr_mct.simulated_vectors(table, n_cameras, seed=seed * 100 + subset,
                                                    **nlpr_mct.NOISE_SETTINGS[noise])
    quiet = lambda *args, **kwargs: None  # noqa: E731
    prefix = os.path.join(OUT, f"mct{subset}_{noise}_s{seed}")
    summary = tracklets.build_split_streams(table, final, provisional, nlpr_mct.FPS, n_cameras,
                                            site_of_camera, prefix, center=False,
                                            engine_config=DEFAULT_ENGINE_CONFIG, log=quiet, margin=0.1)
    engine = {"tau_accept": summary["tau_accept"], "tau_keep": min(0.5, summary["tau_accept"])}
    common = {"subset": subset, "noise": noise, "seed": seed, "n_cams": n_cameras,
              "tau_accept": summary["tau_accept"], "n_test_tracklets": summary["n_test_tracklets"],
              "n_test_people": summary["n_test_people"]}
    rows = []
    for row in e1_accuracy({"stream": summary["test_path"], "engine": engine}, 0):
        rows.append({"kind": "e1", **common, "margin": 0.1, **row,
                     **{key: summary[key] for key in summary if key.startswith("test_n_")
                        or key.startswith("test_frac") or key.startswith("test_min")}})
    for margin in MARGINS:
        margin_summary = tracklets.build_split_streams(
            table, final, provisional, nlpr_mct.FPS, n_cameras, site_of_camera,
            f"{prefix}_m{margin:g}", center=False, log=quiet, margin=margin)
        ours = [row for row in e1_accuracy({"stream": margin_summary["test_path"], "engine": engine}, 0)
                if row["method"] in ("ours", "B4_no_constraints")]
        for row in ours:
            rows.append({"kind": "margin", **common, "margin": margin, **row,
                         **{key: margin_summary[key] for key in margin_summary
                            if key.startswith("test_n_") or key.startswith("test_frac")
                            or key.startswith("test_min")}})
    print(f"  mct{subset} {noise} seed {seed} done", flush=True)
    return rows


def write_table(results, path):
    e1 = results[results.kind == "e1"]
    lines = ["# NLPR_MCT trajectories with simulated re-ID", "",
             "Real trajectories and walking times (NLPR_MCT subsets 1-4, non-overlapping cameras, "
             "one clock); appearance vectors simulated with the synthetic normal / hard model. "
             "Temporal 50/50 split; walking times, overlap groups and tau from train. Pairwise F1 "
             "on test, mean ± sd over appearance seeds. Two-level: cameras split into 2 sites.", "",
             "| Subset | Cams | Test people | Re-ID | Ours | B1 offline | B3 no corr. | B4 no constr. "
             "| Two-level (b) | Violations ours / B4 |", "|---|---|---|---|---|---|---|---|---|---|"]

    def cell(rows, method, column="pw_f1"):
        values = rows[rows.method == method][column]
        return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}" if len(values) > 1 else (
            f"{values.mean():.3f}" if len(values) else "–")

    for (subset, noise), rows in e1.groupby(["subset", "noise"]):
        lines.append(
            f"| {subset} | {rows.n_cams.iloc[0]} | {rows.n_test_people.mean():.0f} | {noise} "
            f"| {cell(rows, 'ours')} | {cell(rows, 'B1_offline')} | {cell(rows, 'B3_no_correction')} "
            f"| {cell(rows, 'B4_no_constraints')} | {cell(rows, 'ours_two_level')} "
            f"| {rows[rows.method == 'ours'].violations.mean():.1f} / "
            f"{rows[rows.method == 'B4_no_constraints'].violations.mean():.1f} |")
    margin = results[(results.kind == "margin") & (results.method == "ours")]
    lines += ["", "## Walking-time margin check (plan 10.4)", "",
              "Walking times estimated on train with D·(1 − margin); blocked = true test "
              "transitions faster than that (or between camera pairs never seen connected in "
              "train). F1 = ours on test with that margin (tau unchanged).", "",
              "| Subset | Re-ID | Margin | True test transitions | Blocked | Min gap / D | Ours F1 |",
              "|---|---|---|---|---|---|---|"]
    for (subset, noise, value), rows in margin.groupby(["subset", "noise", "margin"]):
        lines.append(
            f"| {subset} | {noise} | {value:g} | {rows.test_n_transitions.mean():.0f} "
            f"| {rows.test_n_violating.mean():.0f} ({100 * rows.test_frac_violating.mean():.1f}%) "
            f"| {rows.test_min_gap_ratio.mean():.2f} | {rows.pw_f1.mean():.3f} ± {rows.pw_f1.std(ddof=1):.3f} |")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--subsets", default="1,2,3,4")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for subset in parse_seeds(args.subsets):              # download once, before the workers
        nlpr_mct.annotation_path(RAW, subset)
    tasks = [(subset, noise, seed) for subset in parse_seeds(args.subsets)
             for noise in ("normal", "hard") for seed in parse_seeds(args.seeds)]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        results = pd.DataFrame([row for rows in pool.map(run_one, tasks) for row in rows])
    results.to_csv("results/real_nlpr.csv", index=False)
    write_table(results, "results/tables/real_nlpr.md")
