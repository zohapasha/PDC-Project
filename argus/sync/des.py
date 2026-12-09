"""Randomized concurrent-delivery simulator for the two-level system (revision plan 4, 5,
8.5). A seeded discrete-event simulation of the same Site/Hub logic as sim.py and mp.py,
with the message orderings a real deployment can produce:

  * every channel (player->site k, site k->hub, hub->site k) has its own random delay per
    frame and is FIFO (unless `reorder` lets a frame overtake later ones on the wire);
  * frames can be duplicated on the wire (`dup_prob`);
  * frames carry per-channel sequence numbers (reliable.py): the receiver drops
    duplicates and holds early frames until the gap is filled;
  * the hub can crash and restart from its last snapshot (`crash_at`): sites keep their
    unacknowledged frames and resend them; the hub acknowledges only what a snapshot
    holds, so nothing acknowledged can be lost.

Processing is instantaneous; time is wall time of a replay at `speed` x real time, so
delays are in seconds of wall time (e.g. 0-20 ms). Deterministic for a given seed.
`check_invariants` verifies I1-I5 at quiescence.
"""
from __future__ import annotations

import copy
import heapq

import numpy as np

from ..common.types import EVENT_TRACKLET, NO_PARENT
from . import protocol
from .nodes import Hub, Site
from .reliable import SeqReceiver, SeqSender

DELAY_MODELS = ("none", "uniform", "heavy")


def _delay(rng, model):
    if model == "none":
        return 0.0
    if model == "uniform":                      # 0-20 ms
        return float(rng.uniform(0.0, 0.020))
    if model == "heavy":                        # 95% under 2 ms, 5% at 50-200 ms
        if rng.random() < 0.95:
            return float(rng.uniform(0.0, 0.002))
        return float(rng.uniform(0.050, 0.200))
    raise ValueError(model)


class _Channel:
    """One direction of one link: random delay, FIFO unless reordering, duplicates."""

    def __init__(self, rng, model, dup_prob=0.0, reorder=False):
        self.rng, self.model, self.dup_prob, self.reorder = rng, model, dup_prob, reorder
        self.last_delivery = 0.0
        self.n_duplicated = 0

    def deliveries(self, now):
        times = []
        for _ in range(2 if self.dup_prob and self.rng.random() < self.dup_prob else 1):
            time = now + _delay(self.rng, self.model)
            if not self.reorder:
                time = max(time, self.last_delivery)
                self.last_delivery = time
            times.append(time)
        self.n_duplicated += len(times) - 1
        return times


class AsyncTwoLevel:
    def __init__(self, stream, engine_config: dict, delivery_seed: int = 0, delay: str = "uniform",
                 speed: float = 50.0, dup_prob: float = 0.0, reorder: bool = False,
                 crash_at: float | None = None, outage: float = 5.0, snapshot_every: float = 60.0,
                 topology=None):
        """crash_at: fraction of the stream after which the hub crashes (None = never);
        outage: wall seconds the hub stays down; snapshot_every: stream seconds."""
        self.stream = stream
        self.topology = topology or stream.topology
        self.config = engine_config
        self.rng = np.random.default_rng(delivery_seed)
        self.speed = speed
        n_sites = self.topology.n_sites
        self.sites = [Site(self.topology, site_id, engine_config) for site_id in range(n_sites)]
        self.hub = Hub(self.topology, engine_config)
        make = lambda: _Channel(self.rng, delay, dup_prob, reorder)  # noqa: E731
        self.player_channels = [_Channel(self.rng, delay) for _ in range(n_sites)]  # player is local
        self.up_channels = [make() for _ in range(n_sites)]       # site -> hub
        self.down_channels = [make() for _ in range(n_sites)]     # hub -> site
        self.up_senders = [SeqSender() for _ in range(n_sites)]
        self.up_receivers = [SeqReceiver() for _ in range(n_sites)]
        self.down_senders = [SeqSender() for _ in range(n_sites)]
        self.down_receivers = [SeqReceiver() for _ in range(n_sites)]
        self.hub_epoch = 0                       # bumps on hub restart (down channels restart)
        self.site_epoch = [0] * n_sites
        self.heap = []
        self._counter = 0
        self.crash_at, self.outage, self.snapshot_every = crash_at, outage, snapshot_every
        self.hub_up = True
        self.snapshot = None
        self.stats = {"frames_up": 0, "frames_down": 0, "dropped_while_down": 0,
                      "resent_frames": 0, "n_snapshots": 0, "crashes": 0}
        self.last_injection = 0.0
        self.last_delivery = 0.0
        self.restart_time = None
        self.catch_up_time = None
        self._catch_up_target = None
        self.record_staleness = []               # (apply time, staleness s) per TrackletRecord

    # ------------------------------------------------------------------ plumbing
    def _push(self, time, kind, *payload):
        self._counter += 1
        heapq.heappush(self.heap, (time, self._counter, kind, payload))

    def _site_send(self, site_id, now, messages, sent_at):
        if not messages:
            return
        frame = (sent_at, messages)
        seq = self.up_senders[site_id].stamp(frame)
        self.stats["frames_up"] += 1
        for time in self.up_channels[site_id].deliveries(now):
            self._push(time, "up", site_id, seq, frame)

    def _hub_send(self, site_id, now, split_request):
        seq = self.down_senders[site_id].stamp(split_request)
        self.stats["frames_down"] += 1
        for time in self.down_channels[site_id].deliveries(now):
            self._push(time, "down", site_id, self.hub_epoch, seq, split_request)

    # ------------------------------------------------------------------ handlers
    def _on_event(self, now, site_id, event):
        event_type, tracklet_id, camera_id, start_time, end_time, vector = event
        site = self.sites[site_id]
        if event_type == EVENT_TRACKLET:
            messages = site.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
        else:
            messages = site.on_revise(tracklet_id, camera_id, vector)
        self._site_send(site_id, now, messages, now)

    def _on_up(self, now, site_id, seq, frame):
        if not self.hub_up:
            self.stats["dropped_while_down"] += 1
            return
        for sent_at, messages in self.up_receivers[site_id].receive(seq, frame):
            for message in messages:
                if message[0] in (protocol.MSG_TRACKLET_RECORD, protocol.MSG_BORDER_TRACKLET):
                    self.record_staleness.append((now, now - sent_at))
                for target_site, split_request in self.hub.handle(message):
                    self._hub_send(target_site, now, split_request)
        self.last_delivery = max(self.last_delivery, now)
        if (self._catch_up_target is not None and self.catch_up_time is None
                and all(receiver.applied >= target for receiver, target
                        in zip(self.up_receivers, self._catch_up_target))):
            self.catch_up_time = now - self.restart_time

    def _on_down(self, now, site_id, epoch, seq, split_request):
        if epoch < self.site_epoch[site_id]:
            return                                       # from a hub that has since restarted
        if epoch > self.site_epoch[site_id]:
            self.site_epoch[site_id] = epoch
            self.down_receivers[site_id] = SeqReceiver()
        for request in self.down_receivers[site_id].receive(seq, split_request):
            replies = self.sites[site_id].on_split_request(*request[1:])
            self._site_send(site_id, now, replies, now)
        self.last_delivery = max(self.last_delivery, now)

    def _take_snapshot(self, now):
        if not self.hub_up:
            return
        self.snapshot = (copy.deepcopy(self.hub),
                         [receiver.applied for receiver in self.up_receivers],
                         copy.deepcopy(self.down_senders))
        self.stats["n_snapshots"] += 1
        for site_id, applied in enumerate(self.snapshot[1]):   # ack only what is durable
            self.up_senders[site_id].on_ack(applied)

    def _crash(self, now):
        self.hub_up = False
        self.stats["crashes"] += 1
        self._push(now + self.outage, "restart")

    def _restart(self, now):
        if self.snapshot is None:                       # no snapshot yet: start empty
            self.hub = Hub(self.topology, self.config)
            applied = [0] * len(self.sites)
        else:
            hub, applied, _ = self.snapshot
            self.hub = copy.deepcopy(hub)
        self.hub_up = True
        self.hub_epoch += 1
        self.restart_time = now
        self.down_senders = [SeqSender() for _ in self.sites]
        self.up_receivers = [SeqReceiver() for _ in self.sites]
        for receiver, value in zip(self.up_receivers, applied):
            receiver.reset_to(value)
        self._catch_up_target = [sender.next_seq - 1 for sender in self.up_senders]
        for site_id, sender in enumerate(self.up_senders):  # sites resend unacknowledged frames
            for seq, frame in sender.resend(applied[site_id]):
                self.stats["resent_frames"] += 1
                for time in self.up_channels[site_id].deliveries(now):
                    self._push(time, "up", site_id, seq, frame)

    # ------------------------------------------------------------------ run
    def run(self):
        stream = self.stream
        site_of_camera = self.topology.site_of_camera
        start = float(stream.event_times[0]) if len(stream.event_times) else 0.0
        for i in range(len(stream.event_times)):
            tracklet_id = int(stream.event_tracklet_ids[i])
            camera_id = int(stream.camera_ids[tracklet_id])
            site_id = int(site_of_camera[camera_id])
            injection = (float(stream.event_times[i]) - start) / self.speed
            self.last_injection = injection
            event = (int(stream.event_types[i]), tracklet_id, camera_id,
                     float(stream.start_times[tracklet_id]), float(stream.end_times[tracklet_id]),
                     stream.event_vectors[i])
            for time in self.player_channels[site_id].deliveries(injection):
                self._push(time, "event", site_id, event)
        duration = self.last_injection
        if self.snapshot_every:
            step = self.snapshot_every / self.speed
            for k in range(1, int(duration / step) + 1):
                self._push(k * step, "snapshot")
        if self.crash_at is not None:
            self._push(self.crash_at * duration, "crash")
        handlers = {"event": self._on_event, "up": self._on_up, "down": self._on_down,
                    "snapshot": self._take_snapshot, "crash": self._crash,
                    "restart": self._restart}
        while self.heap:
            time, _, kind, payload = heapq.heappop(self.heap)
            handlers[kind](time, *payload)
        return self

    # ------------------------------------------------------------------ results
    def result(self):
        hub = self.hub
        staleness = np.array([value for _, value in self.record_staleness]) if self.record_staleness else np.zeros(1)
        return {"hub": hub, "sites": self.sites,
                "stale_acks": hub.n_stale_acks, "split_requests": hub.n_split_requests,
                "site_stale_splits": sum(site.n_stale_splits for site in self.sites),
                "duplicates_dropped": sum(r.n_duplicates for r in self.up_receivers + self.down_receivers),
                "frames_held": sum(r.n_held for r in self.up_receivers + self.down_receivers),
                "quiescence_s": max(0.0, self.last_delivery - self.last_injection),
                "catch_up_s": self.catch_up_time, "staleness_p99_s": float(np.percentile(staleness, 99)),
                "staleness_max_s": float(staleness.max()),
                "peak_site_log": max(sender.peak_log for sender in self.up_senders),
                **self.stats}


def check_invariants(hub, sites, versioned: bool = True):
    """Returns a dict of invariant name -> True/False at quiescence.
    I1/I2: every engine's trees, labels and constraints (IdentityEngine.check_invariants).
    I3: hub's copy of each site's tree matches equals the site's (with versions if any),
        and no split is pending.
    I4: no blocked pair is an accepted match at its site.
    I5: every site person lies inside one hub person."""
    results = {}
    try:
        hub.engine.check_invariants()
        for site in sites:
            site.node.engine.check_invariants()
        results["I1_I2"] = True
    except AssertionError:
        results["I1_I2"] = False
    i3 = not hub.pending_splits
    for site in sites:
        site_matches = site.tree_matches()
        hub_matches = {key: hub.site_match_version.get(key, 0) if versioned else 0
                       for key, owner in hub.site_owned_matches.items() if owner == site.site_id}
        if not versioned:
            site_matches = {key: 0 for key in site_matches}
        i3 = i3 and site_matches == hub_matches
    results["I3"] = i3
    i4 = True
    for site in sites:
        vertices = site.node.engine.vertices
        for tracklet_a, tracklet_b in site.node.engine.blocked_pairs:
            vertex_a, vertex_b = vertices.get(tracklet_a), vertices.get(tracklet_b)
            if vertex_a is None or vertex_b is None:
                continue
            if (vertex_a.parent_id == tracklet_b or vertex_b.parent_id == tracklet_a
                    or (vertex_a.backup_links and tracklet_b in vertex_a.backup_links)):
                i4 = False
    results["I4"] = i4
    hub_partition = hub.engine.partition()
    i5 = True
    for site in sites:
        hub_persons = {}
        for tracklet_id, site_person in site.node.engine.partition().items():
            hub_persons.setdefault(site_person, set()).add(hub_partition[tracklet_id])
        i5 = i5 and all(len(persons) == 1 for persons in hub_persons.values())
    results["I5"] = i5
    return results


def run_async(stream, engine_config: dict, **kwargs):
    return AsyncTwoLevel(stream, engine_config, **kwargs).run().result()


__all__ = ["AsyncTwoLevel", "DELAY_MODELS", "check_invariants", "run_async", "NO_PARENT"]
