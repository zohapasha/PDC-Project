"""On-demand cross-site recovery (argus/sync/recovery.py).

Hand-built fixture (2 sites, 4 cameras; walking times 1-0: 20 s, 0-2: 100 s, 2-3: 20 s):

    site A                         site B
    cam1 (interior) - cam0 (border) ---- cam2 (border) - cam3 (interior)
         X                W               V               U, Y

X belongs with V, U, Y. Its vector matches U (0.75) but V and Y only weakly (0.525), so
border-only matching can never find it (X and U are both interior). Site A first matches
X to a wrong W (0.65); an operator then deletes X-W at site A. Scores come from real
vectors; nothing is injected.
"""
import numpy as np
import pytest

from argus.common.topology import Topology, overlap_groups, shortest_paths
from argus.common.types import EVENT_TRACKLET
from argus.gen.campus import GenConfig, generate
from argus.sync import protocol
from argus.sync.recovery import (STATUS_BAD_VECTOR, STATUS_OK, RecoveryCache,
                                 window_compatible)
from argus.sync.sim import TwoLevelRuntime, run_single, run_two_level

ENGINE_CONFIG = dict(window_slack=300.0, tau_keep=0.5, tau_accept=0.6, max_walk_time=600.0)
ON = dict(mode="on-demand")
DIM = 8
X, W, V, U, Y, X2 = 0, 1, 2, 3, 4, 5


def _topology():
    corridors = [(1, 0, 20.0), (0, 2, 100.0), (2, 3, 20.0)]
    walk_time, _ = shortest_paths(4, corridors)
    return Topology(4, walk_time, overlap_groups(4, []), np.array([0, 0, 1, 1]),
                    np.array([True, False, True, False]), np.array([0, 1]), corridors)


def _unit(*pairs):
    vector = np.zeros(DIM, np.float32)
    for axis, value in pairs:
        vector[axis] = value
    return vector / np.linalg.norm(vector)


VECTORS = {
    U: _unit((0, 1.0)),
    V: _unit((0, 0.7), (2, 0.714)),
    Y: _unit((0, 0.7), (3, 0.714)),
    X: _unit((0, 0.75), (4, 0.661)),
    W: _unit((4, 0.983), (5, 0.183)),
    X2: _unit((0, 0.45), (4, 0.45), (6, 0.771)),   # X's fragment: matches X only (0.635)
}
# tracklet -> (camera, start, end)
TRACKLETS = {W: (0, 0.0, 10.0), X: (1, 40.0, 50.0), X2: (1, 52.0, 58.0),
             V: (2, 200.0, 210.0), U: (3, 240.0, 250.0), Y: (3, 270.0, 280.0)}


def _runtime(recovery=None, include=(W, X, V, U, Y), extra_config=None):
    config = dict(ENGINE_CONFIG, **(extra_config or {}))
    if recovery is not None:
        config["recovery"] = recovery
    runtime = TwoLevelRuntime(_topology(), config)
    for tracklet_id in sorted(include, key=lambda t: TRACKLETS[t][2]):
        camera, start, end = TRACKLETS[tracklet_id]
        runtime.on_event(EVENT_TRACKLET, tracklet_id, camera, start, end,
                         VECTORS[tracklet_id], end)
    return runtime


def _together(runtime, *tracklet_ids):
    vertices = runtime.hub.engine.vertices
    return len({vertices[t].person_id for t in tracklet_ids}) == 1


def _check_scores():
    assert VECTORS[X] @ VECTORS[U] >= 0.6
    assert VECTORS[X] @ VECTORS[V] < 0.6 and VECTORS[X] @ VECTORS[Y] < 0.6
    assert VECTORS[X] @ VECTORS[W] >= 0.6 and VECTORS[V] @ VECTORS[U] >= 0.6


def test_fixture_scores_have_the_intended_order():
    _check_scores()
    assert _topology().is_border_camera.tolist() == [True, False, True, False]


def test_recovery_off_border_only_cannot_find_interior_partner():
    runtime = _runtime()
    assert _together(runtime, X, W) and _together(runtime, V, U, Y)
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    assert not _together(runtime, X, U)
    assert runtime.hub.recovery is None
    assert not any(name.startswith("Recovery") for name in runtime.result()["bytes"])


def test_recovery_on_discovers_interior_partner_without_moving_its_vector():
    runtime = _runtime(ON)
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    stats = runtime.hub.recovery.stats
    assert _together(runtime, X, V, U, Y) and not _together(runtime, X, W)
    assert stats.accepted == 1 and stats.accepted_pairs[0][:2] == (X, U)
    assert stats.forwards == stats.requests       # only site B is eligible (X and W queried)
    counts = runtime.result()["message_counts"]
    # X's vector went site A -> hub -> site B once each; replies carry ids and scores only
    assert counts["RecoveryQuery"] == stats.requests - stats.expired
    reply = runtime.sites[1].recovery.on_forward(
        [protocol.MSG_RECOVERY_FORWARD, 99, X, 1, 40.0, 50.0, 0,
         protocol.vector_to_bytes(VECTORS[X]), 300.0])
    assert reply[3] == STATUS_OK and [row[0] for row in reply[4]] == [U]
    assert all(not isinstance(value, bytes) for row in reply[4] for value in row)
    runtime.hub.engine.check_invariants()


def test_entirely_interior_target_group():
    runtime = _runtime(ON, include=(W, X, U, Y))      # no border tracklet at site B
    assert not runtime.topology.is_border_camera[3]
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    assert _together(runtime, X, U, Y)


def test_detached_group_with_several_tracklets_is_recovered():
    runtime = _runtime(ON, include=(W, X, X2, V, U, Y))
    assert _together(runtime, X, X2, W)
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    assert _together(runtime, X, X2, V, U, Y) and not _together(runtime, X, W)


def test_component_conflict_is_resolved_by_the_engine_not_forced():
    # X's group also contains Z on cam0 at 262-268 s; Y is on cam3 at 270-280 s, but
    # cam0 -> cam3 needs 120 s: the full groups cannot be one person.
    Z = 6
    VECTORS[Z] = _unit((0, 0.45), (4, 0.45), (7, 0.771))
    TRACKLETS[Z] = (0, 262.0, 268.0)
    try:
        runtime = _runtime(ON, include=(W, X, V, U, Y, Z))
        assert _together(runtime, X, Z, W)
        runtime.site_correction(0, X, W, event_time=300.0)
        runtime.finish()
        engine = runtime.hub.engine
        engine.check_invariants()                     # includes physical feasibility
        assert not _together(runtime, X, Z, U, Y)
        # the engine cut the weaker X-Z (0.635) to accept X-U (0.75); Z's site got a
        # SplitRequest for it
        assert _together(runtime, X, U, Y) and runtime.hub.n_split_requests >= 1
        site_vertices = runtime.sites[0].node.engine.vertices
        assert site_vertices[X].person_id != site_vertices[Z].person_id
    finally:
        del VECTORS[Z], TRACKLETS[Z]


def test_expired_vectors_give_an_explicit_outcome():
    runtime = _runtime(dict(ON, horizon=100.0))
    runtime.site_correction(0, X, W, event_time=1000.0)
    runtime.finish()
    stats = runtime.hub.recovery.stats
    assert stats.accepted == 0 and not _together(runtime, X, U)
    assert stats.too_old + stats.expired >= 1
    runtime.hub.engine.check_invariants()


def test_partner_evicted_by_capacity_is_not_found():
    runtime = _runtime(dict(ON, capacity=1))      # site B keeps only Y's vector
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    assert not _together(runtime, X, U)
    assert runtime.sites[1].recovery.cache.n_evicted == 2
    # metadata and site/hub graphs are untouched by eviction
    assert U in runtime.sites[1].node.engine.vertices and _together(runtime, V, U, Y)


@pytest.mark.parametrize("vector", [np.full(DIM, np.nan, np.float32), np.zeros(DIM, np.float32),
                                    np.ones(DIM + 1, np.float32), np.zeros(0, np.float32)])
def test_malformed_query_vector_is_rejected(vector):
    cache = RecoveryCache(horizon=1000.0)
    cache.add(U, 3, 240.0, 250.0, VECTORS[U])
    status, candidates, *_ = cache.search(_topology(), 300.0, 600.0, 1, 40.0, 50.0, vector,
                                          0.6, 3, 300.0)
    assert status == STATUS_BAD_VECTOR and candidates == []


def test_recovery_edge_survives_later_site_deltas():
    runtime = _runtime(ON)
    runtime.site_correction(0, X, W, event_time=300.0)
    assert _together(runtime, X, U, Y)
    # site B later splits Y off U (its own correction) and sees an unrelated tracklet
    runtime.site_correction(1, U, Y, event_time=320.0)
    runtime.on_event(EVENT_TRACKLET, 7, 3, 330.0, 335.0, _unit((7, 1.0)), 335.0)
    runtime.finish()
    assert _together(runtime, X, U) and not _together(runtime, U, Y)
    runtime.hub.engine.check_invariants()


def test_blocked_pair_is_never_resurrected():
    runtime = _runtime(ON)
    runtime.hub.engine.blocked_pairs.add((U, X))
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    assert not _together(runtime, X, U)
    assert runtime.hub.recovery.stats.blocked == 1


def test_unchanged_state_is_not_queried_twice_and_duplicate_replies_are_idempotent():
    runtime = _runtime(ON)
    runtime.site_correction(0, X, W, event_time=300.0)
    scheduler = runtime.hub.recovery
    n_requests = scheduler.stats.requests
    scheduler.on_separated(X, W)                    # same state again
    runtime.finish()
    assert scheduler.stats.requests == n_requests
    assert scheduler.stats.suppressed_unchanged >= 1
    # replaying the same reply twice changes nothing
    reply = [protocol.MSG_RECOVERY_REPLY, 0, 1, STATUS_OK, [[U, 0.75, 0]], 3, 3, 3, False]
    partition = runtime.hub.engine.partition()
    assert scheduler.apply_replies(X, [reply, reply]) == []
    assert runtime.hub.engine.partition() == partition


def test_reply_from_wrong_owner_is_ignored():
    runtime = _runtime(ON)
    runtime.hub.engine.remove_match(X, W)
    reply = [protocol.MSG_RECOVERY_REPLY, 0, 0, STATUS_OK, [[U, 0.75, 0]], 1, 1, 1, False]
    runtime.hub.recovery.apply_replies(X, [reply])  # site 0 does not own U
    assert runtime.hub.recovery.stats.invalid_owner == 1 and not _together(runtime, X, U)


def test_zero_budget_defers_everything_and_terminates():
    runtime = _runtime(dict(ON, queries_per_round=0))
    runtime.site_correction(0, X, W, event_time=300.0)
    runtime.finish()
    stats = runtime.hub.recovery.stats
    assert stats.requests == 0 and stats.deferred_at_end == 2
    assert not _together(runtime, X, U)


def test_window_is_symmetric_in_time_and_matches_the_matcher():
    topology = _topology()
    cams, starts, ends = np.array([3, 3, 3]), np.array([240.0, 100.0, 900.0]), \
        np.array([250.0, 110.0, 910.0])
    # X on cam1 at 40-50: U (gap 190 >= 140) ok; 100-110 too close; 900 > 140 + 300 too far
    assert window_compatible(topology, 300.0, 600.0, 1, 40.0, 50.0, cams, starts, ends).tolist() \
        == [True, False, False]
    # retrospective: X after the row
    assert window_compatible(topology, 300.0, 600.0, 1, 400.0, 410.0, np.array([3]),
                             np.array([240.0]), np.array([250.0])).tolist() == [True]


def _stream(seed=3):
    return generate(GenConfig(n_buildings=3, cams_per_building=5, n_people=150, duration=1200,
                              p_cross=0.4, p_revise=0.3, lookalike_frac=0.3, sigma=0.7,
                              seed=seed))


def _same_partition(partition_a, partition_b):
    label_b_of_label_a = {}
    for tracklet_id, label_a in partition_a.items():
        if label_b_of_label_a.setdefault(label_a, partition_b[tracklet_id]) != partition_b[tracklet_id]:
            return False
    return len(set(label_b_of_label_a.values())) == len(label_b_of_label_a)


def test_recovery_off_is_identical_to_no_recovery_config():
    stream = _stream()
    base = run_two_level(stream, ENGINE_CONFIG)
    off = run_two_level(stream, dict(ENGINE_CONFIG, recovery=dict(mode="off")))
    assert base["bytes"] == off["bytes"]
    assert _same_partition(base["hub"].engine.partition(), off["hub"].engine.partition())


@pytest.mark.parametrize("seed", [3, 4])
def test_generated_stream_invariants_and_determinism_with_recovery(seed):
    stream = _stream(seed)
    config = dict(ENGINE_CONFIG, recovery=ON)
    first = run_two_level(stream, config)
    second = run_two_level(stream, config)
    hub_engine = first["hub"].engine
    hub_engine.check_invariants()                 # forest, metadata, constraints
    assert first["bytes"] == second["bytes"]
    assert _same_partition(hub_engine.partition(), second["hub"].engine.partition())
    assert first["hub"].recovery.stats.requests > 0
    hub_partition = hub_engine.partition()        # I4: site persons inside hub persons
    for site in first["sites"]:
        hub_persons = {}
        for tracklet_id, site_person in site.node.engine.partition().items():
            hub_persons.setdefault(site_person, set()).add(hub_partition[tracklet_id])
        assert all(len(persons) == 1 for persons in hub_persons.values())


def test_recovery_with_option_a_is_refused():
    with pytest.raises(ValueError):
        TwoLevelRuntime(_topology(), dict(ENGINE_CONFIG, ownership="a", recovery=ON))
