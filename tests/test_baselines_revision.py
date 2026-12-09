"""Revision baselines and options: CEN-MT (sharded matching), NC, FR-T schedule, faster
walkers and the walking-time margin (revision plan 6.1-6.3, 10.4)."""
from dataclasses import replace

import numpy as np

from argus.baselines.nc import NCNode
from argus.baselines.offline import connected_components
from argus.common.constraints import ConstraintChecker
from argus.eval.experiments import _frt_schedule
from argus.eval.metrics import agreement, evaluate, transition_violations
from argus.gen.campus import GenConfig, generate
from argus.sync.sharded import MatcherShard, ShardedHub, run_sharded_central
from argus.sync.sim import _iterate_events, run_centralized_hub, run_single

ENGINE_CONFIG = dict(window_slack=300.0, tau_keep=0.5, tau_accept=0.6, max_walk_time=600.0)
BASE = GenConfig(n_buildings=3, cams_per_building=5, n_people=120, duration=900, p_cross=0.4,
                 p_revise=0.3, lookalike_frac=0.3, sigma=0.7, seed=11)
_STREAM = None


def _stream():
    global _STREAM
    if _STREAM is None:
        _STREAM = generate(BASE)
    return _STREAM


# ------------------------------------------------------------------ CEN-MT
def test_sharded_matching_in_order_equals_centralized():
    stream = _stream()
    central = run_centralized_hub(stream, ENGINE_CONFIG)["hub"].engine.partition()
    for n_shards in (1, 3):
        hub, shards = run_sharded_central(stream, ENGINE_CONFIG, n_shards)
        assert agreement(hub.engine.partition(), central) == 1.0
        # every stored tracklet lives in exactly one shard
        assert sum(len(shard.matcher.location) for shard in shards) <= stream.n_tracklets


def test_sharded_hub_waits_for_every_shard_and_rescores_after_revision():
    stream = _stream()
    hub = ShardedHub(stream.topology, ENGINE_CONFIG, n_shards=2)
    shards = [MatcherShard(stream.topology, ENGINE_CONFIG, k, 2) for k in range(2)]
    from argus.sync.nodes import forward_messages
    events = list(_iterate_events(stream))[:400]
    for event_type, tracklet_id, camera_id, start_time, end_time, vector, _ in events:
        for message in forward_messages(event_type, tracklet_id, camera_id, start_time,
                                        end_time, vector):
            shard_message = hub.handle(message, tag=tracklet_id)
            if shard_message is None:
                continue
            first = hub.on_reply(shards[0].handle(shard_message))
            assert first is None and hub.busy()       # one shard has not answered yet
            assert hub.on_reply(shards[1].handle(shard_message)) == tracklet_id
    assert not hub.busy()
    # stored scores are the hub's current cosine, not a shard's stale one
    for tracklet_a, scores in hub.engine.match_scores.items():
        for tracklet_b, score in scores.items():
            expected = float(hub.vectors[tracklet_a] @ hub.vectors[tracklet_b])
            assert abs(score - expected) < 1e-5


# ------------------------------------------------------------------ NC
def test_nc_equals_connected_components_without_revisions():
    stream = generate(replace(BASE, p_revise=0.0))
    nc = NCNode(stream.topology, ENGINE_CONFIG)
    for event_type, tracklet_id, camera_id, start_time, end_time, vector, _ in _iterate_events(stream):
        nc.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
    node, _ = run_single(stream, ENGINE_CONFIG, mode="no_correction")
    # same matcher, same tau_accept, no constraints: B4 over the stored matches
    assert agreement(nc.partition(), connected_components(node.engine)) == 1.0


# ------------------------------------------------------------------ FR-T schedule
def test_frt_schedule_backlogs_when_recompute_outlasts_period():
    starts, finishes = _frt_schedule(0.0, 100.0, 10.0, lambda t: 2.0)
    assert np.allclose(np.diff(starts), 10.0) and starts[-1] >= 100.0
    starts, finishes = _frt_schedule(0.0, 100.0, 1.0, lambda t: 3.0)
    assert np.allclose(np.diff(starts), 3.0)            # one recompute at a time
    assert np.allclose(finishes - starts, 3.0)


# ------------------------------------------------------------------ faster walkers, margin
def test_fast_walkers_default_leaves_stream_and_key_unchanged():
    assert replace(BASE, fast_walker_frac=0.0).cache_key() == BASE.cache_key()
    assert replace(BASE, fast_walker_frac=0.2).cache_key() != BASE.cache_key()


def test_margin_unblocks_faster_walkers():
    stream = generate(replace(BASE, fast_walker_frac=0.3, fast_walker_slack=(0.75, 0.95)))
    args = (stream.camera_ids, stream.start_times, stream.end_times, stream.gt_person_ids)
    blocked = transition_violations(*args, stream.topology)
    assert blocked["n_violating"] > 0 and blocked["min_gap_ratio"] >= 0.75 - 1e-9
    relaxed = stream.topology.with_walk_margin(0.3)
    assert transition_violations(*args, relaxed)["n_violating"] == 0
    gt_partition = {tracklet_id: int(person) for tracklet_id, person in enumerate(stream.gt_person_ids)}
    infeasible_nominal = evaluate(gt_partition, stream, ConstraintChecker(stream.topology))["violations"]
    infeasible_relaxed = evaluate(gt_partition, stream, ConstraintChecker(relaxed))["violations"]
    # what is left is not speed: a walk A -> overlapping B -> back to A while still in A's
    # view gives two simultaneous tracklets on one camera, which no margin can allow
    assert infeasible_relaxed < infeasible_nominal / 3
    # no faster walkers: the true persons are feasible under the nominal walking times
    plain = generate(BASE)
    assert transition_violations(plain.camera_ids, plain.start_times, plain.end_times,
                                 plain.gt_person_ids, plain.topology)["n_violating"] == 0


def test_multiprocess_central_mt_matches_centralized():
    from argus.gen.campus import cache_path, load_or_generate
    from argus.sync.mp import run_mp
    stream = load_or_generate(BASE)
    run = run_mp(cache_path(BASE), stream.topology, ENGINE_CONFIG, mode="central_mt",
                 n_shards=3, timeout=300)
    assert len(run["shards"]) == 3
    assert all(shard["n_requests"] > 0 for shard in run["shards"])
    central = run_centralized_hub(stream, ENGINE_CONFIG)["hub"].engine.partition()
    # replies interleave across shards, so the order differs a little from in-order B5
    assert agreement(run["hub"]["partition"], central) > 0.97
    assert len(run["hub"]["e2e_latency_ns"]) == len(stream.event_times)
