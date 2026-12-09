"""Concurrent delivery, versioned splits, duplicates/reordering and hub restart
(revision plan 4, 8.5). Invariants I1-I5 are checked at quiescence (des.check_invariants)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from argus.eval.metrics import agreement
from argus.gen.campus import GenConfig, generate
from argus.sync import protocol
from argus.sync.des import AsyncTwoLevel, check_invariants
from argus.sync.nodes import Hub, Site
from argus.sync.reliable import SeqReceiver, SeqSender
from argus.sync.sim import run_two_level

ENGINE_CONFIG = dict(window_slack=300.0, tau_keep=0.5, tau_accept=0.6, max_walk_time=600.0,
                     versioned_splits=True)
_STREAM = None


def _stream():
    global _STREAM
    if _STREAM is None:
        _STREAM = generate(GenConfig(n_buildings=3, cams_per_building=5, n_people=120,
                                     duration=900, p_cross=0.4, p_revise=0.3,
                                     lookalike_frac=0.3, sigma=0.7, seed=11))
    return _STREAM


# ------------------------------------------------------------------ sequence layer
def test_receiver_drops_duplicates_and_restores_order():
    receiver = SeqReceiver()
    assert receiver.receive(2, "b") == []           # early: held
    assert receiver.receive(1, "a") == ["a", "b"]
    assert receiver.receive(1, "a") == [] and receiver.receive(2, "b") == []
    assert receiver.n_duplicates == 2 and receiver.applied == 2


def test_sender_log_is_trimmed_by_cumulative_ack_and_resends_the_rest():
    sender = SeqSender()
    for frame in "abcde":
        sender.stamp(frame)
    sender.on_ack(3)
    assert sender.resend(3) == [(4, "d"), (5, "e")] and len(sender.log) == 2


# ------------------------------------------------------------------ versioned split race
def test_stale_split_is_acknowledged_and_not_applied():
    """Site has re-scored the match (new version) before the hub's split arrives."""
    stream = _stream()
    sites = [Site(stream.topology, k, ENGINE_CONFIG) for k in range(stream.topology.n_sites)]
    site = sites[0]
    # find a tree match at site 0 after replaying its first events
    for i in range(len(stream.event_times)):
        tracklet_id = int(stream.event_tracklet_ids[i])
        camera_id = int(stream.camera_ids[tracklet_id])
        if stream.topology.site_of_camera[camera_id] != 0 or stream.event_types[i] != 0:
            continue
        site.on_tracklet(tracklet_id, camera_id, float(stream.start_times[tracklet_id]),
                         float(stream.end_times[tracklet_id]), stream.event_vectors[i])
        if site.tree_matches():
            break
    (key, version), = list(site.tree_matches().items())[:1]
    site.edge_version[key] += 1                       # a newer EdgeAdd is in flight
    replies = site.on_split_request(key[0], key[1], version)
    assert replies == [[protocol.MSG_SPLIT_ACK, key[0], key[1], version, protocol.SPLIT_STALE]]
    assert site.is_tree_match(*key) and key not in site.node.engine.blocked_pairs
    # the current version is applied, blocked and acknowledged
    replies = site.on_split_request(key[0], key[1], version + 1)
    assert replies[-1] == [protocol.MSG_SPLIT_ACK, key[0], key[1], version + 1, protocol.SPLIT_DONE]
    assert not site.is_tree_match(*key)


def test_hub_rejudges_a_newer_version_after_a_pending_split():
    stream = _stream()
    hub = Hub(stream.topology, ENGINE_CONFIG)
    site_zero = [t for t in range(stream.n_tracklets)
                 if stream.topology.site_of_camera[stream.camera_ids[t]] == 0]
    tracklet_a, tracklet_b = sorted(site_zero, key=lambda t: stream.end_times[t])[:2]
    for tracklet_id in (tracklet_a, tracklet_b):
        hub.handle([protocol.MSG_TRACKLET_RECORD, tracklet_id, int(stream.camera_ids[tracklet_id]),
                    float(stream.start_times[tracklet_id]), float(stream.end_times[tracklet_id])])
    key = (tracklet_a, tracklet_b)
    hub.pending_splits[key] = 3                       # hub split version 3 and blocked it
    hub.engine.blocked_pairs.add(key)
    # an EdgeAdd at the same version is still blocked; a newer version is judged afresh
    hub.handle([protocol.MSG_EDGE_ADD, tracklet_a, tracklet_b, 0.9, 3])
    assert tracklet_b not in hub.engine.match_scores[tracklet_a]
    hub.handle([protocol.MSG_EDGE_ADD, tracklet_a, tracklet_b, 0.9, 4])
    assert key not in hub.pending_splits and key not in hub.engine.blocked_pairs
    assert hub.engine.match_scores[tracklet_a].get(tracklet_b) == 0.9
    # the stale ack of the old split must not touch the newer state
    hub.handle([protocol.MSG_SPLIT_ACK, tracklet_a, tracklet_b, 3, protocol.SPLIT_STALE])
    assert hub.engine.match_scores[tracklet_a].get(tracklet_b) == 0.9


def test_versioning_does_not_change_the_deterministic_result():
    stream = _stream()
    base = run_two_level(stream, dict(ENGINE_CONFIG, versioned_splits=False))
    versioned = run_two_level(stream, ENGINE_CONFIG)
    assert base["hub"].engine.partition() == versioned["hub"].engine.partition()
    assert check_invariants(versioned["hub"], versioned["sites"])["I3"]


# ------------------------------------------------------------------ randomized delivery
@pytest.mark.parametrize("delay", ["none", "uniform", "heavy"])
def test_no_delay_simulator_matches_and_delays_keep_invariants(delay):
    stream = _stream()
    deterministic = run_two_level(stream, ENGINE_CONFIG)["hub"].engine.partition()
    result = AsyncTwoLevel(stream, ENGINE_CONFIG, delivery_seed=1, delay=delay).run().result()
    assert all(check_invariants(result["hub"], result["sites"]).values())
    assert agreement(result["hub"].engine.partition(), deterministic) > 0.95


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(0, 10_000), delay=st.sampled_from(["uniform", "heavy"]),
       speed=st.sampled_from([50.0, 2000.0, 20000.0]), dup=st.sampled_from([0.0, 0.01, 0.05]),
       reorder=st.booleans(), versioned=st.booleans())
def test_invariants_hold_at_quiescence_under_random_delivery(seed, delay, speed, dup, reorder,
                                                             versioned):
    config = dict(ENGINE_CONFIG, versioned_splits=versioned)
    result = AsyncTwoLevel(_stream(), config, delivery_seed=seed, delay=delay, speed=speed,
                           dup_prob=dup, reorder=reorder).run().result()
    invariants = check_invariants(result["hub"], result["sites"], versioned)
    assert all(invariants.values()), invariants


@pytest.mark.parametrize("crash_at,outage", [(0.2, 1.0), (0.4, 5.0), (0.9, 0.5)])
def test_hub_restart_from_snapshot_converges(crash_at, outage):
    stream = _stream()
    reference = AsyncTwoLevel(stream, ENGINE_CONFIG, delivery_seed=2).run().result()
    result = AsyncTwoLevel(stream, ENGINE_CONFIG, delivery_seed=2, crash_at=crash_at,
                           outage=outage, snapshot_every=60.0, dup_prob=0.01).run().result()
    assert result["crashes"] == 1 and result["resent_frames"] > 0
    assert all(check_invariants(result["hub"], result["sites"]).values())
    # every tracklet is known to the restarted hub
    assert len(result["hub"].engine.vertices) == stream.n_tracklets
    assert agreement(result["hub"].engine.partition(),
                     reference["hub"].engine.partition()) > 0.95
    assert result["catch_up_s"] is not None and np.isfinite(result["catch_up_s"])


# ------------------------------------------------------------------ multi-process runtime
def _mp_stream_path():
    from argus.gen.campus import cache_path, load_or_generate
    config = GenConfig(n_buildings=3, cams_per_building=5, n_people=120, duration=900,
                       p_cross=0.4, p_revise=0.3, lookalike_frac=0.3, sigma=0.7, seed=11)
    return load_or_generate(config), cache_path(config)


def test_multiprocess_with_delays_keeps_invariants():
    from argus.sync.mp import run_mp
    stream, path = _mp_stream_path()
    run = run_mp(path, stream.topology, ENGINE_CONFIG, delay="heavy", delivery_seed=4,
                 return_state=True, timeout=300)
    hub, sites = run["hub"]["hub"], [result["site"] for result in run["sites"]]
    assert all(check_invariants(hub, sites).values())
    assert run["quiescence_s"] >= 0


def test_multiprocess_hub_crash_and_restart_converges():
    from argus.sync.mp import run_mp
    stream, path = _mp_stream_path()
    run = run_mp(path, stream.topology, ENGINE_CONFIG, speed=200.0, reliable=True,
                 snapshot_every=0.5, crash_at=0.5, outage=1.0, return_state=True, timeout=300)
    hub, sites = run["hub"]["hub"], [result["site"] for result in run["sites"]]
    assert run["hub"]["restored"] and sum(result["n_resent"] for result in run["sites"]) > 0
    assert len(hub.engine.vertices) == stream.n_tracklets
    assert all(check_invariants(hub, sites).values())
