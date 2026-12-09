"""Experiments E1-E9. Each function takes (params, seed) and returns a list of result
rows (dicts). The harness adds provenance and appends rows to results/<exp>.csv.
Row keys are result-CSV column names (read by scripts/make_figures.py)."""
from __future__ import annotations

import os
import time
from dataclasses import replace

import numpy as np

from ..baselines.offline import connected_components, full_recompute
from ..common.constraints import ConstraintChecker
from ..common.types import (CORRECTION_OP_KINDS, OP_CONFLICT_REJECTED, OP_CONFLICT_RESOLVED,
                            OP_DELETE_BACKUP, OP_DELETE_TREE_EDGE, OP_KIND_NAMES, OP_MERGE,
                            EVENT_TRACKLET)
from ..gen.campus import GenConfig, Stream, cache_path, load_or_generate
from ..sync.sim import b6_periodic_sync_bytes, run_centralized_hub, run_single, run_two_level
from .metrics import agreement, evaluate

PRESETS = {
    "small":  dict(n_buildings=2, cams_per_building=4, n_people=200, duration=1800.0),
    "medium": dict(n_buildings=4, cams_per_building=8, n_people=1000, duration=3600.0),
    "large":  dict(n_buildings=8, cams_per_building=12, n_people=3000, duration=5400.0),
}
# window_slack = W (walking slack on top of the minimum walking time, s);
# max_walk_time = D_max (camera pairs farther apart are never matched, s)
DEFAULT_ENGINE_CONFIG = dict(window_slack=300.0, tau_keep=0.5, tau_accept=0.6, max_walk_time=600.0)


def generator_config(params: dict, seed: int) -> GenConfig:
    settings = dict(PRESETS[params.get("preset", "medium")])
    settings.update(params.get("gen", {}))
    return GenConfig(seed=seed, **settings)


def load_stream(params: dict, seed: int) -> Stream:
    """Real-data configs give `stream: path.parquet` (prepared by scripts/prepare_real.py);
    otherwise the synthetic generator is used with the given seed."""
    if params.get("stream"):
        return _apply_border_radius(Stream.load(params["stream"]), params)
    return _load_synthetic(generator_config(params, seed), params)


def _apply_border_radius(stream: Stream, params: dict) -> Stream:
    radius = float(params.get("border_radius", 0.0))
    return stream.with_topology(stream.topology.with_border_radius(radius)) if radius > 0 else stream


def _load_synthetic(config: GenConfig, params: dict) -> Stream:
    """Synthetic stream with the config's hub matching radius applied to its topology."""
    return _apply_border_radius(load_or_generate(config), params)


def engine_config(params: dict) -> dict:
    config = dict(DEFAULT_ENGINE_CONFIG)
    config.update(params.get("engine", {}))
    return config


def _percentiles(values, quantiles=(50, 95, 99)):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {f"p{q}": float("nan") for q in quantiles}
    return {f"p{q}": float(np.percentile(values, q)) for q in quantiles}


def _accuracy_metrics(partition, stream, checker, offline_partition=None):
    metrics = evaluate(partition, stream, checker)
    if offline_partition is not None:
        metrics["agree_offline"] = agreement(partition, offline_partition)
    return metrics


def _stream_info(stream: Stream):
    return {"n_tracklets": stream.n_tracklets, "n_events": len(stream.event_times),
            "n_cams": stream.topology.n_cameras, "n_sites": stream.topology.n_sites}


def _mean_or_nan(values):
    return float(np.mean(values)) if values else float("nan")


# ============================================================================ E1
def e1_accuracy(params, seed):
    stream = load_stream(params, seed)
    config = engine_config(params)
    checker = ConstraintChecker(stream.topology)
    rows = []
    node, _ = run_single(stream, config, mode="full")
    engine = node.engine
    offline_partition, _ = full_recompute(engine)
    info = _stream_info(stream)
    rows.append({"method": "ours", **info,
                 **_accuracy_metrics(engine.partition(), stream, checker, offline_partition)})
    rows.append({"method": "B1_offline", **info,
                 **_accuracy_metrics(offline_partition, stream, checker, offline_partition)})
    rows.append({"method": "B4_no_constraints", **info,
                 **_accuracy_metrics(connected_components(engine), stream, checker, offline_partition)})
    no_correction_node, _ = run_single(stream, config, mode="no_correction")
    rows.append({"method": "B3_no_correction", **info,
                 **_accuracy_metrics(no_correction_node.engine.partition(), stream, checker,
                                     offline_partition)})
    if stream.topology.n_sites > 1:
        for ownership, method in (("b", "ours_two_level"), ("a", "ours_two_level_a")):
            two_level = run_two_level(stream, dict(config, ownership=ownership))
            hub_partition = two_level["hub"].engine.partition()
            row = _accuracy_metrics(hub_partition, stream, checker, offline_partition)
            row["agree_centralized"] = agreement(hub_partition, engine.partition())
            row["split_requests"] = two_level["hub"].n_split_requests
            row["total_bytes"] = sum(two_level["bytes"].values())
            rows.append({"method": method, **info, **row})
    return rows


# ============================================================================ E2
def e2_incremental(params, seed):
    """Per-update latency of ours vs. the cost of one full recomputation (B1) at the same
    graph size."""
    stream = _load_synthetic(generator_config(params, seed), params)
    config = engine_config(params)
    checkpoints = [n for n in params.get("checkpoints",
                                         [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000])
                   if n <= stream.n_tracklets]
    recompute_at = {}          # n_tracklets -> (B1 seconds, n stored matches)

    def on_checkpoint(n_tracklets, node):
        _, seconds = full_recompute(node.engine)
        n_stored_matches = sum(len(scores) for scores in node.engine.match_scores.values()) // 2
        recompute_at[n_tracklets] = (seconds, n_stored_matches)

    node, latencies = run_single(stream, config, checkpoints=checkpoints,
                                 on_checkpoint=on_checkpoint, time_events=True)
    latencies = np.array(latencies, dtype=np.float64)    # (event_type, ns, n_tracklets)
    rows, previous_checkpoint = [], 0
    for n_tracklets in checkpoints:
        in_range = ((latencies[:, 2] > max(previous_checkpoint, n_tracklets * 0.8))
                    & (latencies[:, 2] <= n_tracklets))
        update_ms = latencies[in_range, 1] / 1e6
        recompute_seconds, n_stored_matches = recompute_at[n_tracklets]
        rows.append({"n_tracklets": n_tracklets, "n_stored_matches": n_stored_matches,
                     "method": "ours", "update_ms_mean": float(update_ms.mean()),
                     **{f"update_ms_{k}": v for k, v in _percentiles(update_ms).items()}})
        recompute_ms = recompute_seconds * 1e3
        rows.append({"n_tracklets": n_tracklets, "n_stored_matches": n_stored_matches,
                     "method": "B1_full_recompute", "update_ms_mean": recompute_ms,
                     "update_ms_p50": recompute_ms, "update_ms_p95": recompute_ms,
                     "update_ms_p99": recompute_ms})
        previous_checkpoint = n_tracklets
    return rows


# ============================================================================ E3
def e3_corrections(params, seed):
    """Per-correction cost: ours (subtree + backup links) vs B2 (component rebuild).
    Returns summary rows; per-op rows are written to results/e3_ops_<tag>_<seed>.parquet."""
    stream = _load_synthetic(generator_config(params, seed), params)
    config = engine_config(params)
    operator_rate = params.get("op_rate", 0.0)        # operator corrections per minute
    rows, op_rows = [], []
    for method, mode in (("ours", "full"), ("B2_component", "component")):
        node, _ = run_single(stream, config, mode=mode,
                             operator_corrections_per_minute=operator_rate, seed=seed)
        op_log = node.engine.op_log
        n_vertices = len(node.engine.vertices)
        for record in op_log:
            if record.kind in (OP_CONFLICT_RESOLVED, OP_CONFLICT_REJECTED, OP_DELETE_TREE_EDGE,
                               OP_DELETE_BACKUP):
                op_rows.append({"method": method, "seed": seed, "kind": OP_KIND_NAMES[record.kind],
                                "msgs": record.n_messages, "touched": record.n_touched,
                                "person_size": record.person_size, "graph_size": record.graph_size,
                                "latency_us": record.latency_ns / 1e3, "extra": record.extra})
        corrections = [record for record in op_log if record.kind in CORRECTION_OP_KINDS]
        deletions = [record for record in op_log
                     if record.kind in (OP_DELETE_TREE_EDGE, OP_DELETE_BACKUP)]
        tree_deletions = [record for record in op_log if record.kind == OP_DELETE_TREE_EDGE]
        row = {"method": method, "n_vertices": n_vertices, "n_corrections": len(corrections),
               "n_conflict_ok": sum(record.kind == OP_CONFLICT_RESOLVED for record in op_log),
               "n_conflict_rej": sum(record.kind == OP_CONFLICT_REJECTED for record in op_log),
               "n_deletions": len(deletions),
               "frac_del_hit_backup": (sum(record.kind == OP_DELETE_BACKUP for record in deletions)
                                       / len(deletions)) if deletions else float("nan"),
               "frac_treedel_repaired_by_backup": (sum(record.extra for record in tree_deletions)
                                                   / len(tree_deletions))
               if tree_deletions else float("nan"),
               "touched_mean": _mean_or_nan([record.n_touched for record in corrections]),
               "touched_over_size_max": float(max(
                   (record.n_touched / max(record.person_size, 1) for record in corrections),
                   default=float("nan"))),
               "msgs_mean": _mean_or_nan([record.n_messages for record in corrections]),
               **{f"corr_us_{k}": v / 1e3 for k, v in
                  _percentiles([record.latency_ns for record in corrections]).items()}}
        depths = node.engine.depths()
        row.update({"tree_depth_mean": float(np.mean(depths)), "tree_depth_max": int(np.max(depths))})
        row.update(_accuracy_metrics(node.engine.partition(), stream,
                                     ConstraintChecker(stream.topology)))
        rows.append(row)
    os.makedirs("results", exist_ok=True)
    import pandas as pd
    pd.DataFrame(op_rows).to_parquet(f"results/e3_ops_{params.get('tag', 'default')}_{seed}.parquet")
    return rows


# ============================================================================ E4
def e4_scaling(params, seed):
    """Throughput and end-to-end latency vs #sites (multi-process). kind=weak|strong.
    Real data: `streams: {n_sites: path}` gives one prepared stream per site count (the
    same scene split into that many sites); the generator is not used."""
    from ..sync.mp import run_mp
    kind = params.get("kind", "weak")
    rows = []
    real_streams = params.get("streams")        # real data: {n_sites: prepared stream path}
    for n_sites in params.get("sites", [1, 2, 4, 8]):
        if real_streams:
            path = real_streams[n_sites] if n_sites in real_streams else real_streams[str(n_sites)]
            stream = _apply_border_radius(Stream.load(path), params)
        else:
            if kind == "weak":
                config = replace(generator_config(params, seed), n_buildings=n_sites,
                                 n_sites=n_sites,
                                 n_people=params.get("people_per_site", 250) * n_sites)
            else:
                config = replace(generator_config(params, seed), n_sites=n_sites)
            stream = _load_synthetic(config, params)
            path = cache_path(config)
        for method in params.get("methods", ["two_level", "central"]):
            for load_name, speed in (("max", None), ("fixed", params.get("speed", 20.0))):
                run = run_mp(path, stream.topology, engine_config(params), mode=method, speed=speed,
                             blas_threads=params.get("blas_threads"))
                hub, sites = run["hub"], run["sites"]
                e2e_ms = hub["e2e_latency_ns"] / 1e6
                site_ms = np.concatenate([site["site_latency_ns"] for site in sites]) / 1e6
                rows.append({
                    "kind": kind, "n_sites": n_sites,
                    "method": "ours" if method == "two_level" else "B5_centralized",
                    "load": load_name, "speed": speed or 0, **_stream_info(stream),
                    "throughput_ev_s": run["throughput"], "elapsed_s": run["elapsed_s"],
                    **{f"e2e_ms_{k}": v for k, v in _percentiles(e2e_ms).items()},
                    **{f"site_ms_{k}": v for k, v in _percentiles(site_ms).items()},
                    "hub_cpu_util": hub["cpu_seconds"] / max(run["elapsed_s"], 1e-9),
                    "hub_rss_mb": hub["peak_rss_bytes"] / 2**20,
                    "site_rss_mb_max": max(site["peak_rss_bytes"] for site in sites) / 2**20,
                    "hub_msgs": hub["n_messages"],
                    "split_requests": hub.get("n_split_requests", 0),
                    "sr_bytes": hub.get("split_request_bytes", 0),
                })
    return rows


# ============================================================================ E5
def e5_bytes(params, seed):
    stream = load_stream(params, seed)
    config = engine_config(params)
    rows = []
    two_level = run_two_level(stream, config)
    info = _stream_info(stream)
    rows.append({"method": "ours", **info, "total_bytes": sum(two_level["bytes"].values()),
                 "staleness_s": 0.0, **{f"bytes_{k}": v for k, v in two_level["bytes"].items()}})
    centralized = run_centralized_hub(stream, config)
    rows.append({"method": "B5_centralized", **info, "total_bytes": sum(centralized["bytes"].values()),
                 "staleness_s": 0.0, **{f"bytes_{k}": v for k, v in centralized["bytes"].items()}})
    for period in params.get("periods", [1, 5, 30]):
        periodic = b6_periodic_sync_bytes(stream, config, float(period))
        rows.append({"method": f"B6_periodic_T{period}", **info,
                     "total_bytes": sum(periodic["bytes"].values()),
                     "staleness_s": periodic["staleness_mean"],
                     **{f"bytes_{k}": v for k, v in periodic["bytes"].items()}})
    return rows


# ============================================================================ E6
def e6_noise(params, seed):
    rows = []
    for sigma in params.get("sigmas", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]):
        sweep_params = dict(params)
        sweep_params["gen"] = dict(params.get("gen", {}), sigma=sigma)
        stream = _load_synthetic(generator_config(sweep_params, seed), sweep_params)
        config = engine_config(sweep_params)
        checker = ConstraintChecker(stream.topology)
        duration_min = stream.metadata["gen"]["duration"] / 60.0
        node, _ = run_single(stream, config)
        engine = node.engine
        corrections = [record for record in engine.op_log if record.kind in CORRECTION_OP_KINDS]
        row = _accuracy_metrics(engine.partition(), stream, checker)
        rows.append({"sigma": sigma, "method": "ours", **row,
                     "corrections_per_min": len(corrections) / duration_min,
                     **{f"corr_us_{k}": v / 1e3 for k, v in
                        _percentiles([record.latency_ns for record in corrections]).items()}})
        rows.append({"sigma": sigma, "method": "B4_no_constraints",
                     **_accuracy_metrics(connected_components(engine), stream, checker)})
        no_correction_node, _ = run_single(stream, config, mode="no_correction")
        rows.append({"sigma": sigma, "method": "B3_no_correction",
                     **_accuracy_metrics(no_correction_node.engine.partition(), stream, checker)})
    return rows


# ============================================================================ E7
def e7_cross(params, seed):
    rows = []
    for p_cross in params.get("p_cross", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]):
        sweep_params = dict(params)
        sweep_params["gen"] = dict(params.get("gen", {}), p_cross=p_cross)
        stream = _load_synthetic(generator_config(sweep_params, seed), sweep_params)
        config = engine_config(sweep_params)
        checker = ConstraintChecker(stream.topology)
        node, _ = run_single(stream, config)
        central_partition = node.engine.partition()
        for ownership, method in (("b", "ours_two_level"), ("a", "ours_two_level_a")):
            start = time.perf_counter()
            two_level = run_two_level(stream, dict(config, ownership=ownership))
            sim_wall_s = time.perf_counter() - start
            hub_engine = two_level["hub"].engine
            hub_partition = hub_engine.partition()
            duration = stream.metadata["gen"]["duration"]
            rows.append({"p_cross": p_cross, "method": method, **_stream_info(stream),
                         **_accuracy_metrics(hub_partition, stream, checker),
                         "agree_centralized": agreement(hub_partition, central_partition),
                         "hub_msgs_per_stream_s": sum(two_level["message_counts"].values()) / duration,
                         "hub_ops_per_stream_s": len(hub_engine.op_log) / duration,
                         "hub_cross_cuts": sum(1 for record in hub_engine.op_log
                                               if record.kind == OP_CONFLICT_RESOLVED),
                         "split_requests": two_level["hub"].n_split_requests,
                         "total_bytes": sum(two_level["bytes"].values()), "sim_wall_s": sim_wall_s})
        rows.append({"p_cross": p_cross, "method": "centralized", **_stream_info(stream),
                     **_accuracy_metrics(central_partition, stream, checker),
                     "agree_centralized": 1.0})
    return rows


# ============================================================================ E8
def e8_neo4j(params, seed):
    """Persistence sink: replay the hub's BelongsTo deltas (two-level, option b) into
    Neo4j with batched UNWIND writes; throughput per batch size, compared with the rate
    the stream produces them; the final graph must equal the hub partition."""
    from ..sink.neo4j_sink import Neo4jSink
    stream = load_stream(params, seed)
    config = engine_config(params)
    deltas = []
    two_level = run_two_level(stream, config,
                              on_belongs_to=lambda event_time, new_deltas: deltas.extend(new_deltas))
    hub_partition = two_level["hub"].engine.partition()
    duration = (stream.metadata["gen"].get("duration")
                or float(stream.end_times.max() - stream.start_times.min()))
    rows = []
    uri = params.get("uri", "bolt://localhost:7687")
    auth = tuple(params.get("auth", ["neo4j", "argus-pass"]))
    for batch_size in params.get("batches", [500, 2000, 5000, 20000]):
        sink = Neo4jSink(uri, auth, batch_size=batch_size)
        with sink.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        start = time.perf_counter()
        flush_ms = []
        for batch_start in range(0, len(deltas), batch_size):
            flush_start = time.perf_counter()
            sink.push(deltas[batch_start:batch_start + batch_size])
            sink.flush()
            flush_ms.append((time.perf_counter() - flush_start) * 1e3)
        sink_wall_s = time.perf_counter() - start
        with sink.driver.session() as session:
            stored_partition = {record["tid"]: record["pid"] for record in session.run(
                "MATCH (t:Tracklet)-[:BELONGS_TO]->(p:Person) RETURN t.tid AS tid, p.pid AS pid")}
            n_relationships = session.run(
                "MATCH (:Tracklet)-[r:BELONGS_TO]->() RETURN count(r) AS c").single()["c"]
        sink.close()
        rows.append({"method": "ours_two_level", "batch": batch_size, **_stream_info(stream),
                     "n_deltas": len(deltas), "deltas_per_stream_s": len(deltas) / duration,
                     "sink_deltas_per_s": len(deltas) / sink_wall_s, "sink_wall_s": sink_wall_s,
                     "headroom": (len(deltas) / sink_wall_s) / (len(deltas) / duration),
                     **{f"flush_ms_{k}": v for k, v in _percentiles(flush_ms).items()},
                     "graph_equals_hub": bool(stored_partition == hub_partition),
                     "n_belongs_rel": int(n_relationships)})
    return rows


# ============================================================================ E9
def e9_radius(params, seed):
    """Accuracy vs bytes as the hub's cross-site matching radius grows (option b), with
    option (a) at radius 0 and the centralized instance as references."""
    base_stream = load_or_generate(generator_config(params, seed))
    config = engine_config(params)
    checker = ConstraintChecker(base_stream.topology)
    central_partition = run_single(base_stream, config)[0].engine.partition()
    rows = [{"method": "centralized", "radius": float("nan"), **_stream_info(base_stream),
             **_accuracy_metrics(central_partition, base_stream, checker), "agree_centralized": 1.0,
             "total_bytes": sum(run_centralized_hub(base_stream, config)["bytes"].values())}]
    for ownership in ("a", "b"):
        radii = params.get("radii", [0, 10, 20, 30, 45, 1e9]) if ownership == "b" else [0]
        for radius in radii:
            stream = base_stream.with_topology(base_stream.topology.with_border_radius(radius))
            two_level = run_two_level(stream, dict(config, ownership=ownership))
            hub_partition = two_level["hub"].engine.partition()
            rows.append({"method": f"ours_two_level_{ownership}", "radius": float(radius),
                         **_stream_info(stream),
                         "vector_cams": int(stream.topology.is_border_camera.sum()),
                         **_accuracy_metrics(hub_partition, stream, checker),
                         "agree_centralized": agreement(hub_partition, central_partition),
                         "split_requests": two_level["hub"].n_split_requests,
                         "total_bytes": sum(two_level["bytes"].values()),
                         **{f"bytes_{k}": v for k, v in two_level["bytes"].items()}})
    return rows


# ============================================================================ E11
def _tree_height(engine, person):
    """Height of a person's tree (root depth 0), by a walk over child lists."""
    vertices = engine.vertices
    height, frontier = 0, [person.root_id]
    while True:
        next_frontier = [child for vertex_id in frontier for child in vertices[vertex_id].child_ids]
        if not next_frontier:
            return height
        height += 1
        frontier = next_frontier


def _binned(values_x, values_y, edges, label):
    """Median / p99 / mean of y per bin of x (edges are bin lower bounds)."""
    values_x, values_y = np.asarray(values_x), np.asarray(values_y)
    rows = []
    for low, high in zip(edges, list(edges[1:]) + [np.inf]):
        mask = (values_x >= low) & (values_x < high)
        if mask.any():
            rows.append({"row_kind": label, "bin_low": float(low), "bin_high": float(high),
                         "n": int(mask.sum()), "median": float(np.median(values_y[mask])),
                         "mean": float(values_y[mask].mean()),
                         "p99": float(np.percentile(values_y[mask], 99)),
                         "max": float(values_y[mask].max())})
    return rows


def e11_structure(params, seed):
    """Tree depth, backup-link probes, candidates per tracklet and per-update cost vs
    person size and vs graph size (single centralized instance, no timing claims)."""
    from ..core.node import IdentityNode
    from ..sync.sim import _iterate_events
    stream = load_stream(params, seed)
    config = engine_config(params)
    node = IdentityNode(stream.topology, config)
    engine = node.engine
    merge_size_height = []                      # (merged person size, tree height after)
    merge_persons = engine._merge_persons

    def merge_and_measure(tracklet_a, tracklet_b, score):
        merge_persons(tracklet_a, tracklet_b, score)
        person = engine.persons[engine.vertices[tracklet_a].person_id]
        merge_size_height.append((person.size, _tree_height(engine, person)))
    engine._merge_persons = merge_and_measure
    for event_type, tracklet_id, camera_id, start_time, end_time, vector, _ in _iterate_events(stream):
        if event_type == EVENT_TRACKLET:
            node.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
        else:
            node.on_revise(tracklet_id, vector)
    sizes, heights = (np.array(column) for column in zip(*merge_size_height))
    vertex_depths = np.array(engine.depths())
    final_heights = np.array([_tree_height(engine, person) for person in engine.persons.values()])
    cut_stats = np.array(engine.cut_stats) if engine.cut_stats else np.zeros((0, 3))
    duration = float(stream.end_times.max() - stream.start_times.min())
    info = _stream_info(stream)
    summary = {"row_kind": "summary", **info, "duration_s": duration,
               "tracklets_per_cam_s": stream.n_tracklets / stream.topology.n_cameras / duration,
               "n_merges": len(sizes),
               "height_after_merge_mean": float(heights.mean()),
               "height_after_merge_p99": float(np.percentile(heights, 99)),
               "height_after_merge_max": int(heights.max()),
               "vertex_depth_mean": float(vertex_depths.mean()),
               "vertex_depth_p99": float(np.percentile(vertex_depths, 99)),
               "vertex_depth_max": int(vertex_depths.max()),
               "final_height_max": int(final_heights.max()),
               "person_size_max": int(max(person.size for person in engine.persons.values())),
               "n_cuts": len(cut_stats),
               "backup_scanned_mean": float(cut_stats[:, 1].mean()) if len(cut_stats) else 0.0,
               "backup_scanned_p99": float(np.percentile(cut_stats[:, 1], 99)) if len(cut_stats) else 0.0,
               "backup_scanned_max": int(cut_stats[:, 1].max()) if len(cut_stats) else 0,
               "cut_subtree_mean": float(cut_stats[:, 0].mean()) if len(cut_stats) else 0.0,
               "cut_repaired_frac": float(cut_stats[:, 2].mean()) if len(cut_stats) else 0.0,
               "candidates_per_tracklet": node.n_candidates_total / max(1, node._n_matched_tracklets),
               "candidates_max": node.max_candidates,
               "scored_per_tracklet": node.matcher.n_scored / max(1, node._n_matched_tracklets)}
    rows = [summary]
    size_edges = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    rows += _binned(sizes, heights, size_edges, "height_by_person_size")
    ops = [op for op in engine.op_log if op.kind in (OP_MERGE,) + CORRECTION_OP_KINDS]
    person_sizes = [op.person_size for op in ops]
    graph_sizes = [op.graph_size for op in ops]
    messages = [op.n_messages for op in ops]
    rows += _binned(person_sizes, messages, size_edges, "messages_by_person_size")
    graph_edges = list(np.linspace(0, stream.n_tracklets, 6)[:-1])
    rows += _binned(graph_sizes, messages, graph_edges, "messages_by_graph_size")
    for row in rows:
        row.setdefault("dataset", params.get("tag", ""))
    return rows


# ============================================================================ E12
def _stream_path(params, seed):
    if params.get("stream"):
        return params["stream"]
    return cache_path(generator_config(params, seed))


def e12_concurrency(params, seed):
    """Accuracy under real concurrent delivery (revision plan 5): the deterministic
    in-process run vs the multi-process runtime with no injected delay, uniform
    0-20 ms and heavy-tailed delays, each over several delivery seeds. Versioned splits.
    Replays at each of `speeds` x real time (default 50, as E4's fixed load, and 0 = as
    fast as possible, a stress test that turns 20 ms of wall delay into many seconds of
    stream skew between sites).
    I1-I5 are checked at quiescence on the returned hub and site states."""
    from ..sync.des import check_invariants
    from ..sync.mp import run_mp
    stream = load_stream(params, seed)
    path = _stream_path(params, seed)
    config = dict(engine_config(params), ownership="b", versioned_splits=True)
    checker = ConstraintChecker(stream.topology)
    info = _stream_info(stream)
    deterministic = run_two_level(stream, config)
    det_partition = deterministic["hub"].engine.partition()
    rows = [{"mode": "deterministic", "delivery_seed": -1, **info,
             **_accuracy_metrics(det_partition, stream, checker), "agree_deterministic": 1.0,
             **{f"inv_{k}": v for k, v in check_invariants(deterministic["hub"],
                                                           deterministic["sites"]).items()},
             "split_requests": deterministic["hub"].n_split_requests,
             "stale_acks": deterministic["hub"].n_stale_acks, "speed": 0.0}]
    runs = [(speed, mode, delay, delivery_seed)
            for speed in params.get("speeds", [50.0, 0.0])
            for mode, delay in (("mp_no_delay", None), ("mp_uniform", "uniform"), ("mp_heavy", "heavy"))
            for delivery_seed in params.get("delivery_seeds", [0, 1, 2, 3, 4])]
    for speed, mode, delay, delivery_seed in runs:
            run = run_mp(path, stream.topology, config, delay=delay, delivery_seed=delivery_seed,
                         speed=speed or None,
                         return_state=True, blas_threads=params.get("blas_threads"),
                         timeout=params.get("timeout", 1800))
            hub = run["hub"]["hub"]
            sites = [result["site"] for result in run["sites"]]
            partition = hub.engine.partition()
            settled = run["hub"]["settled_ns"] / 1e6
            rows.append({"mode": mode, "delivery_seed": delivery_seed, **info,
                         **_accuracy_metrics(partition, stream, checker),
                         "agree_deterministic": agreement(partition, det_partition),
                         **{f"inv_{k}": v for k, v in check_invariants(hub, sites).items()},
                         "split_requests": run["hub"]["n_split_requests"],
                         "stale_acks": run["hub"]["n_stale_acks"],
                         "quiescence_s": run["quiescence_s"], "throughput_ev_s": run["throughput"],
                         "speed": speed,
                         "settled_ms_p50": float(np.percentile(settled, 50)) if len(settled) else float("nan"),
                         "settled_ms_p99": float(np.percentile(settled, 99)) if len(settled) else float("nan")})
    return rows


# ============================================================================ E13
def _labels_now(partition_of, tracklet_ids):
    """Label array for tracklet_ids; tracklets the answer does not hold yet are singletons."""
    labels = np.fromiter((partition_of.get(tracklet_id, -1 - tracklet_id)
                          for tracklet_id in tracklet_ids), np.int64, len(tracklet_ids))
    return labels


def _frt_schedule(first_time, last_time, period, cost_at):
    """FR-T run in real time, one recompute at a time: start s_0 = first + T,
    s_k+1 = s_k + max(T, c(s_k)) (a recompute that outlasts T delays the next one).
    Returns (starts, finishes) covering every arrival up to last_time."""
    starts, finishes = [], []
    start = first_time + period
    while True:
        cost = float(cost_at(start))
        starts.append(start)
        finishes.append(start + cost)
        if start >= last_time:
            break
        start += max(period, cost)
    return np.array(starts), np.array(finishes)


def e13_freshness(params, seed):
    """FR-T (periodic full recomputation, plan 6.1) and NC (online, no constraints, plan
    6.3) against ours: per-update latency, CPU per stream-second, staleness, accuracy.

    Ours and NC are timed per event (same matcher). FR-T(T) recomputes B1 every T stream
    seconds, one recompute at a time, in real time (a recompute taking c > T seconds
    delays the next). Recompute cost c(t) is measured on a grid of stream times and
    interpolated. Staleness = for each tracklet, the time until it is in an answer (ours,
    NC: the event's processing time; FR-T: the end of the first recompute that starts
    after it arrives). Accuracy = pairwise F1 over the tracklets arrived so far, at
    `n_queries` evenly spaced stream times, of the answer available then (FR-T: the last
    finished recompute; later tracklets count as singletons)."""
    from ..baselines.nc import NCNode
    from ..core.node import IdentityNode
    from ..sync.sim import _iterate_events
    from .metrics import pairwise
    stream = _load_synthetic(generator_config(params, seed), params)
    config = engine_config(params)
    periods = [float(period) for period in params.get("periods", [1, 5, 30, 60])]
    grid_step = float(params.get("cost_grid_s", 60.0))
    n_queries = int(params.get("n_queries", 20))
    first_time, last_time = float(stream.event_times[0]), float(stream.event_times[-1])
    duration = last_time - first_time
    query_times = first_time + duration * np.linspace(0.1, 1.0, n_queries)
    query_times[-1] = last_time + 1e-6
    grid_times = list(np.arange(first_time + grid_step, last_time, grid_step)) + [last_time]
    gt = stream.gt_person_ids
    clock_ns = time.perf_counter_ns

    def f1_of(partition_of, tracklet_ids):
        return pairwise(_labels_now(partition_of, tracklet_ids), gt[tracklet_ids])["pw_f1"]

    # ---- pass 1: ours and NC timed per event; recompute cost grid; ours/NC accuracy
    ours, nc = IdentityNode(stream.topology, config), NCNode(stream.topology, config)
    ours_ns, nc_ns, arrival_times, arrived = [], [], [], []
    grid_costs, quality = [], {"ours": [], "NC": []}
    grid_index = query_index = 0
    for event_type, tracklet_id, camera_id, start_time, end_time, vector, event_time in \
            _iterate_events(stream):
        while grid_index < len(grid_times) and event_time > grid_times[grid_index]:
            grid_costs.append(full_recompute(ours.engine)[1])
            grid_index += 1
        while query_index < n_queries and event_time > query_times[query_index]:
            ids = np.array(arrived, np.int64)
            quality["ours"].append(f1_of(ours.engine.partition(), ids))
            quality["NC"].append(f1_of(nc.partition(), ids))
            query_index += 1
        start = clock_ns()
        if event_type == EVENT_TRACKLET:
            ours.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
        else:
            ours.on_revise(tracklet_id, vector)
        middle = clock_ns()
        if event_type == EVENT_TRACKLET:
            nc.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
            arrival_times.append(event_time)
            arrived.append(tracklet_id)
        else:
            nc.on_revise(tracklet_id, vector)
        ours_ns.append(middle - start)
        nc_ns.append(clock_ns() - middle)
    while grid_index < len(grid_times):
        grid_costs.append(full_recompute(ours.engine)[1])
        grid_index += 1
    ids = np.array(arrived, np.int64)
    while query_index < n_queries:
        quality["ours"].append(f1_of(ours.engine.partition(), ids))
        quality["NC"].append(f1_of(nc.partition(), ids))
        query_index += 1
    arrival_times = np.array(arrival_times)

    def cost_at(stream_time):
        return np.interp(stream_time, grid_times, grid_costs)

    # ---- FR-T schedules; which recompute answers each query
    schedules, needed_starts = {}, set()
    for period in periods:
        starts, finishes = _frt_schedule(first_time, last_time, period, cost_at)
        answering = [int(np.searchsorted(finishes, query, "right")) - 1 for query in query_times]
        schedules[period] = (starts, finishes, answering)
        needed_starts.update(float(starts[k]) for k in answering if k >= 0)

    # ---- pass 2: rebuild ours' state; recompute at the needed start times
    answers = {}
    pending = sorted(needed_starts)
    replay = IdentityNode(stream.topology, config)
    for event_type, tracklet_id, camera_id, start_time, end_time, vector, event_time in \
            _iterate_events(stream):
        while pending and event_time > pending[0]:
            answers[pending.pop(0)] = full_recompute(replay.engine)[0]
        if event_type == EVENT_TRACKLET:
            replay.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
        else:
            replay.on_revise(tracklet_id, vector)
    for start in pending:
        answers[start] = full_recompute(replay.engine)[0]

    arrived_by_query = [ids[:int(np.searchsorted(arrival_times, query, "right"))]
                        for query in query_times]
    info = _stream_info(stream)
    rows = []
    for method, per_event_ns in (("ours", ours_ns), ("NC", nc_ns)):
        update_ms = np.array(per_event_ns) / 1e6
        rows.append({"method": method, "period_s": 0.0, **info,
                     "update_ms_mean": float(update_ms.mean()),
                     **{f"update_ms_{k}": v for k, v in _percentiles(update_ms).items()},
                     "cpu_per_stream_s": float(update_ms.sum() / 1e3 / duration),
                     "staleness_s_p50": float(np.percentile(update_ms, 50) / 1e3),
                     "staleness_s_p99": float(np.percentile(update_ms, 99) / 1e3),
                     "f1_mean": float(np.mean(quality[method])), "f1_final": quality[method][-1],
                     "n_recomputes": 0, "frac_backlogged": 0.0})
    matcher_cpu = float(np.sum(nc_ns) / 1e9 / duration)       # FR-T still has to match
    for period in periods:
        starts, finishes, answering = schedules[period]
        costs = finishes - starts
        first_after = np.searchsorted(starts, arrival_times, "left")
        delay = finishes[np.minimum(first_after, len(starts) - 1)] - arrival_times
        f1s = [f1_of(answers[float(starts[k])] if k >= 0 else {}, arrived_ids)
               for k, arrived_ids in zip(answering, arrived_by_query)]
        rows.append({"method": f"FR-T", "period_s": period, **info,
                     "update_ms_mean": float(costs.mean() * 1e3),
                     **{f"update_ms_{k}": v * 1e3 for k, v in _percentiles(costs).items()},
                     "cpu_per_stream_s": float(costs[starts <= last_time].sum() / duration) + matcher_cpu,
                     "recompute_cpu_per_stream_s": float(costs[starts <= last_time].sum() / duration),
                     "staleness_s_p50": float(np.percentile(delay, 50)),
                     "staleness_s_p99": float(np.percentile(delay, 99)),
                     "f1_mean": float(np.mean(f1s)), "f1_final": f1s[-1],
                     "n_recomputes": int((starts <= last_time).sum()),
                     "frac_backlogged": float((costs > period).mean())})
    rows.append({"method": "B1_cost_grid", "period_s": grid_step, **info,
                 "update_ms_mean": float(np.mean(grid_costs) * 1e3),
                 "update_ms_p99": float(np.max(grid_costs) * 1e3)})
    return rows


# ============================================================================ E14
def e14_outage(params, seed):
    """Hub crash and restart under load (revision plan 8.2-8.4), multi-process, versioned
    splits, reliable channels. Three runs at `speed` x real time:
      plain    : no reliable layer (reference partition and latency)
      reliable : sequence numbers + hub snapshots every `snapshot_every` s, no failure
                 (snapshot overhead)
      crash    : as reliable; the hub is killed after a share `crash_at` of the replay and
                 restarted `outage` wall seconds later from its last snapshot.
    During the outage sites keep serving: their throughput and latency in the outage
    window are reported. catch_up_s = from the restart to the hub having applied every
    frame that arrived at a site before the restart; peak_staleness_s = largest
    site-arrival -> hub-applied delay."""
    from ..sync.des import check_invariants
    from ..sync.mp import run_mp
    stream = load_stream(params, seed)
    path = _stream_path(params, seed)
    config = dict(engine_config(params), ownership="b", versioned_splits=True)
    checker = ConstraintChecker(stream.topology)
    info = _stream_info(stream)
    speed = float(params.get("speed", 50.0))
    common = dict(speed=speed, return_state=True, blas_threads=params.get("blas_threads"),
                  timeout=params.get("timeout", 1800))
    reliable = dict(reliable=True, snapshot_every=float(params.get("snapshot_every", 5.0)))
    variants = [("plain", {}), ("reliable", reliable),
                ("crash", dict(reliable, crash_at=float(params.get("crash_at", 0.4)),
                               outage=float(params.get("outage", 5.0))))]
    rows, reference = [], None
    for variant, kwargs in variants:
        run = run_mp(path, stream.topology, config, **common, **kwargs)
        hub_result = run["hub"]
        hub, sites = hub_result["hub"], [result["site"] for result in run["sites"]]
        partition = hub.engine.partition()
        reference = reference or partition
        e2e_s = hub_result["e2e_latency_ns"] / 1e9
        applied_ns = hub_result["e2e_applied_ns"]
        arrival_ns = applied_ns - hub_result["e2e_latency_ns"]
        site_arrival = np.concatenate([result["site_arrival_ns"] for result in run["sites"]])
        site_ms = np.concatenate([result["site_latency_ns"] for result in run["sites"]]) / 1e6
        snapshots = np.array(hub_result["snapshot_seconds"])
        row = {"variant": variant, "speed": speed, **info,
               **_accuracy_metrics(partition, stream, checker),
               "agree_plain": agreement(partition, reference),
               "complete": len(partition) == stream.n_tracklets,
               **{f"inv_{k}": v for k, v in check_invariants(hub, sites).items()},
               "e2e_ms_p50": float(np.percentile(e2e_s, 50) * 1e3),
               "e2e_ms_p99": float(np.percentile(e2e_s, 99) * 1e3),
               "peak_staleness_s": float(e2e_s.max()),
               "site_ms_p50": float(np.percentile(site_ms, 50)),
               "site_ms_p99": float(np.percentile(site_ms, 99)),
               "hub_cpu_s": hub_result["cpu_seconds"], "hub_wall_s": hub_result["wall_seconds"],
               "n_snapshots": len(snapshots),
               "snapshot_ms_mean": float(snapshots.mean() * 1e3) if len(snapshots) else 0.0,
               "snapshot_ms_max": float(snapshots.max() * 1e3) if len(snapshots) else 0.0,
               "snapshot_share_of_hub_wall": float(snapshots.sum() / hub_result["wall_seconds"]),
               "n_resent": sum(result["n_resent"] for result in run["sites"]),
               "peak_site_log": max(result["peak_log"] for result in run["sites"]),
               "duplicates_dropped": hub_result["n_duplicates_dropped"],
               "stale_acks": hub_result["n_stale_acks"], "quiescence_s": run["quiescence_s"]}
        crash = run.get("crash")
        if crash:
            crash_ns, restart_ns = crash["crash_ns"], crash["restart_ns"]
            in_outage = (site_arrival >= crash_ns) & (site_arrival < restart_ns)
            outside = ~in_outage
            outage_s = (restart_ns - crash_ns) / 1e9
            before_restart = arrival_ns < restart_ns
            row.update({
                "outage_s": outage_s,
                "site_events_in_outage": int(in_outage.sum()),
                "site_ev_s_in_outage": float(in_outage.sum() / outage_s),
                "site_ev_s_outside": float(outside.sum() / max(
                    (site_arrival.max() - site_arrival.min()) / 1e9 - outage_s, 1e-9)),
                "site_ms_p99_in_outage": float(np.percentile(site_ms[in_outage], 99))
                if in_outage.any() else float("nan"),
                "site_ms_p99_outside": float(np.percentile(site_ms[outside], 99)),
                "catch_up_s": float((applied_ns[before_restart].max() - restart_ns) / 1e9)
                if before_restart.any() else 0.0,
                "restored": hub_result["restored"]})
        rows.append(row)
    return rows


# ============================================================================ E15
def e15_walking(params, seed):
    """Faster walkers vs the walking-time margin (revision plan 10.4). A share of people
    walk faster than the minimum walking time the constraints assume (generator option
    fast_walker_frac); the constraints use D (1 - margin). Per (share, margin): how many
    true transitions the constraints block, how many true persons become infeasible, and
    accuracy of ours, B1 and B4 (no constraints)."""
    from .metrics import transition_violations
    config = engine_config(params)
    rows = []
    for fast_walker_frac in params.get("fast_walker_fracs", [0.0, 0.05, 0.1, 0.2]):
        generator = replace(generator_config(params, seed),
                            fast_walker_frac=float(fast_walker_frac))
        stream = _load_synthetic(generator, params)
        gt_partition = {tracklet_id: int(person)
                        for tracklet_id, person in enumerate(stream.gt_person_ids)}
        for margin in params.get("margins", [0.0, 0.1, 0.2, 0.3]):
            topology = stream.topology.with_walk_margin(margin) if margin else stream.topology
            margin_stream = stream.with_topology(topology)
            checker = ConstraintChecker(topology)
            blocked = transition_violations(stream.camera_ids, stream.start_times,
                                            stream.end_times, stream.gt_person_ids, topology)
            node, _ = run_single(margin_stream, config)
            offline_partition, _ = full_recompute(node.engine)
            common = {"fast_walker_frac": float(fast_walker_frac), "margin": float(margin),
                      **_stream_info(stream), **{f"gt_{k}": v for k, v in blocked.items()},
                      "gt_infeasible_persons": evaluate(gt_partition, stream, checker)["violations"]}
            for method, partition in (("ours", node.engine.partition()),
                                      ("B1_offline", offline_partition),
                                      ("B4_no_constraints", connected_components(node.engine))):
                rows.append({"method": method, **common,
                             **_accuracy_metrics(partition, stream, checker, offline_partition)})
    return rows


# ============================================================================ E16
def e16_efficiency(params, seed):
    """Parallel efficiency (revision plan 9.1-9.5), strong scaling of one campus over
    `sites` site counts:
      T1   : one central instance, in process (run_single)
      Tseq : VCSync-SEQ, every site and the hub in one process, in stream order
             (run_two_level, no IPC)
      Tpar : the multi-process runtime at max speed, `reps` repetitions, processes
             pinned to cores, throughput also after a `warmup` share of the stream.
    Methods in parallel: ours, B5 (central) and CEN-MT with as many matcher shards as
    sites. Also candidate comparisons (vectors scored) per event and the hub CPU split
    by category. One row per (n_sites, method, rep)."""
    from ..sync.mp import run_mp
    from ..sync.sharded import run_sharded_central
    rows = []
    reps = int(params.get("reps", 10))
    pin = bool(params.get("pin_cores", True))
    warmup = float(params.get("warmup", 0.1))
    for n_sites in params.get("sites", [1, 2, 4, 8]):
        generator = replace(generator_config(params, seed), n_sites=n_sites)
        stream = _load_synthetic(generator, params)
        path = cache_path(generator)
        config = engine_config(params)
        n_events = len(stream.event_times)
        start = time.perf_counter()
        node, _ = run_single(stream, config)
        t1 = time.perf_counter() - start
        start = time.perf_counter()
        two_level = run_two_level(stream, config)
        t_seq = time.perf_counter() - start
        sequential = {
            "two_level": (t_seq, (sum(site.node.matcher.n_scored for site in two_level["sites"])
                                  + two_level["hub"].node.matcher.n_scored) / n_events),
            "central": (t1, node.matcher.n_scored / n_events)}
        if "central_mt" in params.get("methods", ["two_level", "central", "central_mt"]):
            start = time.perf_counter()
            _, shards = run_sharded_central(stream, config, max(n_sites, 1))
            sequential["central_mt"] = (time.perf_counter() - start,
                                        sum(shard.matcher.n_scored for shard in shards) / n_events)
        for method in params.get("methods", ["two_level", "central", "central_mt"]):
            t_method_seq, comparisons = sequential[method]
            n_processes = 1 + n_sites + (n_sites if method == "central_mt" else 0)
            for rep in range(reps):
                run = run_mp(path, stream.topology, config, mode=method, speed=None,
                             n_shards=max(n_sites, 1), pin_cores=pin, warmup=warmup,
                             blas_threads=params.get("blas_threads", 1),
                             timeout=params.get("timeout", 1800))
                hub = run["hub"]
                category_ns = hub["category_ns"]
                category_total = sum(category_ns.values()) or 1
                t_par = run["elapsed_s"]
                rows.append({
                    "n_sites": n_sites, "rep": rep,
                    "method": {"two_level": "ours", "central": "B5_centralized",
                               "central_mt": "CEN-MT"}[method],
                    "n_processes": n_processes, **_stream_info(stream),
                    "T1_s": t1, "Tseq_s": t_method_seq, "Tpar_s": t_par,
                    "speedup_vs_seq": t_method_seq / t_par, "speedup_vs_T1": t1 / t_par,
                    "efficiency": t_method_seq / t_par / n_processes,
                    "comparisons_per_event": comparisons,
                    "throughput_ev_s": run["throughput"],
                    "throughput_warm_ev_s": run.get("throughput_warm", float("nan")),
                    "hub_cpu_util": hub["cpu_seconds"] / max(t_par, 1e-9),
                    **{f"hub_share_{name}": value / category_total
                       for name, value in category_ns.items()},
                    "hub_cpu_s": hub["cpu_seconds"],
                    "sites_cpu_s": sum(site["cpu_seconds"] for site in run["sites"]),
                    "shards_cpu_s": sum(shard["cpu_seconds"] for shard in run.get("shards", [])),
                    "pinned": pin})
    return rows


EXPERIMENTS = {"e1": e1_accuracy, "e2": e2_incremental, "e3": e3_corrections, "e4": e4_scaling,
               "e5": e5_bytes, "e6": e6_noise, "e7": e7_cross, "e8": e8_neo4j, "e9": e9_radius,
               "e11": e11_structure, "e12": e12_concurrency, "e13": e13_freshness,
               "e14": e14_outage, "e15": e15_walking, "e16": e16_efficiency}
