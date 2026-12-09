"""On-demand cross-site identity recovery (optional; recovery mode "on-demand").

Problem. The hub only receives vectors of border-camera tracklets, so it can only
discover cross-site matches between border tracklets. When a correction detaches a
tracklet X (a hub cut, a SplitRequest, or a site's own deletion), X's true remote
partner U may be an *interior* tracklet at another site, which the hub cannot score.

Mechanism (transport independent; sim.py drives it in-process).
  1. Trigger. After a committed hub operation, every removed tree match (and every site
     match the hub refused) whose endpoints end up in different hub persons queues its
     endpoints (optionally: recent members of both resulting persons) as sources.
     Ground truth is never used to decide what to recover.
  2. Round. After the ordinary deltas of an event have been delivered, the hub takes at
     most `queries_per_round` sources from its queue (FIFO, deduplicated), skips sources
     whose hub person is unchanged since their last query, and caps queries per tracklet.
  3. RecoveryRequest -> X's owning site returns X's retained vector (RecoveryQuery), or an
     "expired" status if X fell out of its recovery cache.
  4. RecoveryForward -> every other site with a camera within max_walk_time of X's camera.
     Each site scans its own recovery cache (deterministic full scan, no ANN index),
     applies the pairwise travel-time window in both time orders, scores eligible rows
     with the normal cosine, and returns at most top_k (tracklet_id, score, version) with
     score >= threshold (RecoveryReply). Vectors of U never leave the site.
  5. The hub validates ownership, deduplicates, and submits each candidate through the
     normal IdentityEngine.add_match: physical constraints, conflict resolution, rollback
     and blocked pairs all apply unchanged. Resulting SplitRequests flow back as usual.

Why no endpoint registration / remapping is needed here (unlike the handoff plan's
checkout): this hub already holds every tracklet as a vertex (TrackletRecord) and every
site tree match, keyed by stable tracklet ids. A recovery match is an ordinary hub-owned
cross-site match; later site deltas never drop it, and splits relabel it automatically.

Retention. A site's recovery cache keeps (camera, start, end, vector, version) for its own
tracklets with end_time >= watermark - horizon, optionally capped by `capacity` (oldest
evicted first). It is separate from the matcher's short candidate window. Evicting a
vector never touches the site or hub graphs. The site engine's vertices (metadata) are
retained as before; this module does not bound them.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..common.topology import Topology
from ..core.matcher import _SiteBuffer
from . import protocol

RECOVERY_DEFAULTS = dict(
    mode="off",                    # "off" | "on-demand"
    horizon=1200.0,                # s of event time a site retains vectors for recovery
    capacity=0,                    # max cached vectors per site (0 = horizon only)
    top_k=3,                       # candidates per reply
    threshold=None,                # min score returned (None -> tau_accept)
    queries_per_round=8,           # sources queried per event round
    max_queries_per_tracklet=2,    # lifetime cap per source tracklet
    sources="endpoints",           # "endpoints" | "person" (also recent person members)
    max_sources_per_split=4,       # cap per side when sources == "person"
)

# RecoveryReply status codes
STATUS_OK = 0                      # searched; candidates (maybe empty after threshold)
STATUS_NO_MATCH = 1                # searched; nothing eligible scored >= threshold
STATUS_EXPIRED = 2                 # source vector no longer retained
STATUS_BAD_VECTOR = 3              # empty / non-finite / zero-norm / wrong dimension
STATUS_NAMES = {STATUS_OK: "ok", STATUS_NO_MATCH: "no_match", STATUS_EXPIRED: "expired",
                STATUS_BAD_VECTOR: "bad_vector"}


def recovery_settings(engine_config: dict) -> dict:
    settings = dict(RECOVERY_DEFAULTS)
    settings.update(engine_config.get("recovery") or {})
    assert settings["mode"] in ("off", "on-demand"), settings["mode"]
    assert settings["sources"] in ("endpoints", "person"), settings["sources"]
    if settings["threshold"] is None:
        settings["threshold"] = engine_config["tau_accept"]
    return settings


def recovery_enabled(engine_config: dict) -> bool:
    return (engine_config.get("recovery") or {}).get("mode", "off") == "on-demand"


def valid_vector(vector, dim=None) -> bool:
    vector = np.asarray(vector)
    if vector.ndim != 1 or vector.size == 0 or (dim is not None and vector.size != dim):
        return False
    if not np.all(np.isfinite(vector)):
        return False
    return float(np.linalg.norm(vector)) > 0.0


def window_compatible(topology: Topology, window_slack: float, max_walk_time: float,
                      camera_x, start_x, end_x, cameras, starts, ends) -> np.ndarray:
    """Pairwise candidate window between X and rows (vectorised), in either time order.
    Same rule as the matcher (matcher.py) so recovery considers exactly the pairs a
    centralized instance would score:
      overlapping views : each one ends no earlier than the other's start - W
      otherwise         : the gap between the earlier end and the later start lies in
                          [D, D + W], D = walking time (same camera: D = 0)
    and D <= max_walk_time. Passing it is candidate generation only, not a merge."""
    cameras = np.asarray(cameras, dtype=np.int64)
    walk = topology.walk_time[cameras, camera_x]
    reachable = walk <= max_walk_time
    groups = topology.overlap_group_of_camera
    overlapping = (groups[cameras] == groups[camera_x]) & (cameras != camera_x)
    overlap_ok = (end_x >= starts - window_slack) & (ends >= start_x - window_slack)
    gap_after = start_x - ends            # row before X
    gap_before = starts - end_x           # X before row
    in_gap = (((gap_after >= walk) & (gap_after <= walk + window_slack))
              | ((gap_before >= walk) & (gap_before <= walk + window_slack)))
    return reachable & np.where(overlapping, overlap_ok, in_gap)


class RecoveryCache:
    """Site-owned retained vectors (one ring buffer, end-time order)."""

    def __init__(self, horizon: float, capacity: int = 0):
        self.horizon = horizon
        self.capacity = capacity
        self.buffer: _SiteBuffer | None = None
        self.location: dict[int, int] = {}       # tracklet_id -> absolute slot
        self.version: dict[int, int] = {}        # tracklet_id -> vector revision count
        self.dim = None
        self.n_evicted = 0
        self.peak_entries = 0

    def __len__(self):
        return 0 if self.buffer is None else self.buffer.tail - self.buffer.head

    def add(self, tracklet_id, camera_id, start_time, end_time, vector):
        if self.buffer is None:
            self.dim = len(vector)
            self.buffer = _SiteBuffer(self.dim)
        self.location[tracklet_id] = self.buffer.append(tracklet_id, camera_id, start_time,
                                                        end_time, vector)
        self.version[tracklet_id] = 0
        self.evict(end_time)
        self.peak_entries = max(self.peak_entries, len(self))

    def revise(self, tracklet_id, vector) -> bool:
        slot = self._slot(tracklet_id)
        if slot is None:
            return False
        self.buffer.vectors[slot] = vector
        self.version[tracklet_id] = self.version.get(tracklet_id, 0) + 1
        return True

    def _slot(self, tracklet_id):
        absolute = self.location.get(tracklet_id)
        if absolute is None:
            return None
        slot = absolute - self.buffer.base_index
        return slot if slot >= self.buffer.head else None

    def get(self, tracklet_id):
        """(camera_id, start, end, vector, version) or None if not retained."""
        slot = self._slot(tracklet_id)
        if slot is None:
            return None
        buffer = self.buffer
        return (int(buffer.camera_ids[slot]), float(buffer.start_times[slot]),
                float(buffer.end_times[slot]), buffer.vectors[slot],
                self.version.get(tracklet_id, 0))

    def evict(self, watermark: float):
        """Drop vectors older than the horizon (and beyond capacity). Graph untouched."""
        buffer = self.buffer
        if buffer is None or buffer.tail == buffer.head:
            return
        n_live = buffer.tail - buffer.head
        n_expired = int(np.searchsorted(buffer.end_times[buffer.head:buffer.tail],
                                        watermark - self.horizon, "left"))
        if self.capacity and n_live - n_expired > self.capacity:
            n_expired = n_live - self.capacity
        if n_expired:
            for tracklet_id in buffer.tracklet_ids[buffer.head:buffer.head + n_expired].tolist():
                self.location.pop(tracklet_id, None)
                self.version.pop(tracklet_id, None)
            buffer.head += n_expired
            self.n_evicted += n_expired

    def search(self, topology, window_slack, max_walk_time, camera_x, start_x, end_x, vector,
               threshold, top_k, watermark):
        """Deterministic full scan. Returns (status, candidates, n_examined, n_eligible,
        n_scored, truncated); candidates = [[tracklet_id, score, version], ...] sorted by
        (-score, tracklet_id)."""
        if not valid_vector(vector, self.dim):
            return STATUS_BAD_VECTOR, [], 0, 0, 0, False
        self.evict(watermark)
        buffer = self.buffer
        if buffer is None or buffer.tail == buffer.head:
            return STATUS_NO_MATCH, [], 0, 0, 0, False
        rows = slice(buffer.head, buffer.tail)
        n_examined = buffer.tail - buffer.head
        eligible = window_compatible(topology, window_slack, max_walk_time, camera_x, start_x,
                                     end_x, buffer.camera_ids[rows], buffer.start_times[rows],
                                     buffer.end_times[rows])
        eligible_rows = np.nonzero(eligible)[0] + buffer.head
        n_eligible = len(eligible_rows)
        if n_eligible == 0:
            return STATUS_NO_MATCH, [], n_examined, 0, 0, False
        scores = buffer.vectors[eligible_rows] @ np.asarray(vector, dtype=np.float32)
        keep = scores >= threshold
        if not keep.any():
            return STATUS_NO_MATCH, [], n_examined, n_eligible, n_eligible, False
        kept_ids = buffer.tracklet_ids[eligible_rows[keep]].tolist()
        kept_scores = scores[keep].tolist()
        ranked = sorted(zip(kept_scores, kept_ids), key=lambda pair: (-pair[0], pair[1]))
        candidates = [[tracklet_id, float(score), self.version.get(tracklet_id, 0)]
                      for score, tracklet_id in ranked[:top_k]]
        return (STATUS_OK, candidates, n_examined, n_eligible, n_eligible,
                len(ranked) > top_k)


@dataclass
class RecoveryStats:
    """Counters (result columns are "rec_<name>")."""
    triggers: int = 0              # corrections that separated two hub persons
    enqueued: int = 0
    suppressed_unchanged: int = 0  # source's hub person unchanged since its last query
    tracklet_cap: int = 0          # source hit max_queries_per_tracklet
    too_old: int = 0               # source older than the horizon: not queried
    requests: int = 0              # RecoveryRequests sent
    expired: int = 0               # source site no longer retained X's vector
    bad_vector: int = 0
    forwards: int = 0              # RecoveryForwards sent (one per target site)
    replies: int = 0
    examined: int = 0              # cached rows looked at by target sites
    eligible: int = 0              # rows passing the travel-time window
    scored: int = 0
    returned: int = 0              # candidates returned to the hub
    truncated: int = 0             # replies with more than top_k candidates above threshold
    invalid_owner: int = 0
    pair_unchanged: int = 0        # (X, U) already tried with identical hub persons
    accepted: int = 0              # X and U in one hub person after add_match (new link)
    already_together: int = 0      # X and U were already in one hub person
    rejected_conflict: int = 0     # constraints / conflict resolution refused the merge
    below_accept: int = 0          # stored but below tau_accept
    blocked: int = 0               # explicitly blocked pair (never resurrected)
    deferred_at_end: int = 0       # queue length when the stream ended (then flushed)
    rounds: int = 0
    latency_ns: int = 0
    accepted_pairs: list = field(default_factory=list)   # (X, U, score) for evaluation

    def as_row(self) -> dict:
        return {f"rec_{name}": value for name, value in self.__dict__.items()
                if name != "accepted_pairs"}


class RecoveryScheduler:
    """Hub-side queue, ledger and budgets. The hub's engine stays the only place where
    matches are accepted; this class only decides what to ask and records outcomes."""

    def __init__(self, hub, topology: Topology, settings: dict):
        self.hub = hub
        self.topology = topology
        self.settings = settings
        self.queue: deque = deque()
        self.queued: set = set()
        self.last_signature: dict[int, tuple] = {}    # X -> hub person signature at last query
        self.n_queries: dict[int, int] = {}
        self.pair_signature: dict[tuple, tuple] = {}  # (X, U) -> signatures at last attempt
        self.next_request_id = 0
        self.stats = RecoveryStats()
        self.watermark = 0.0
        walk_time = topology.walk_time
        max_walk = hub.max_walk_time
        site_of_camera = topology.site_of_camera
        self.target_sites = {}                         # camera -> other sites in reach
        for camera in range(topology.n_cameras):
            reachable = np.nonzero(walk_time[camera] <= max_walk)[0]
            self.target_sites[camera] = sorted(
                {int(site_of_camera[other]) for other in reachable} - {int(site_of_camera[camera])})

    # ------------------------------------------------------------------ triggers
    def _signature(self, tracklet_id):
        engine = self.hub.engine
        person_id = engine.vertices[tracklet_id].person_id
        return (person_id, engine.persons[person_id].size)

    def _enqueue(self, tracklet_id):
        vertex = self.hub.engine.vertices.get(tracklet_id)
        if vertex is None or tracklet_id in self.queued:
            return
        if vertex.end_time < self.watermark - self.settings["horizon"]:
            self.stats.too_old += 1
            return
        self.queue.append(tracklet_id)
        self.queued.add(tracklet_id)
        self.stats.enqueued += 1

    def on_separated(self, tracklet_a, tracklet_b):
        """A committed correction left a and b in different hub persons."""
        self.stats.triggers += 1
        engine = self.hub.engine
        for tracklet_id in (tracklet_a, tracklet_b):
            self._enqueue(tracklet_id)
            if self.settings["sources"] == "person":
                person = engine.persons[engine.vertices[tracklet_id].person_id]
                recent = sorted(person.visits, key=lambda visit: (-visit[1], visit[3]))
                for visit in recent[:self.settings["max_sources_per_split"]]:
                    self._enqueue(visit[3])

    # ------------------------------------------------------------------ rounds
    def next_jobs(self, watermark, budget=None):
        """Up to `budget` sources to query this round (after ledger checks)."""
        self.watermark = max(self.watermark, watermark)
        budget = self.settings["queries_per_round"] if budget is None else budget
        jobs = []
        while self.queue and len(jobs) < budget:
            tracklet_id = self.queue.popleft()
            self.queued.discard(tracklet_id)
            signature = self._signature(tracklet_id)
            if self.last_signature.get(tracklet_id) == signature:
                self.stats.suppressed_unchanged += 1
                continue
            if self.n_queries.get(tracklet_id, 0) >= self.settings["max_queries_per_tracklet"]:
                self.stats.tracklet_cap += 1
                continue
            self.last_signature[tracklet_id] = signature
            self.n_queries[tracklet_id] = self.n_queries.get(tracklet_id, 0) + 1
            request_id = self.next_request_id
            self.next_request_id += 1
            jobs.append((request_id, tracklet_id))
        if jobs:
            self.stats.rounds += 1
        return jobs

    def request_message(self, request_id, tracklet_id):
        self.stats.requests += 1
        owner = int(self.topology.site_of_camera[self.hub.engine.vertices[tracklet_id].camera_id])
        return owner, [protocol.MSG_RECOVERY_REQUEST, request_id, tracklet_id]

    def forward_messages(self, query):
        """query = RecoveryQuery from the owning site -> [(site_id, RecoveryForward)]."""
        _, request_id, tracklet_id, camera_id, start, end, version, vector_bytes = query
        forward = [protocol.MSG_RECOVERY_FORWARD, request_id, tracklet_id, camera_id, start, end,
                   version, vector_bytes, self.watermark]
        targets = self.target_sites[camera_id]
        self.stats.forwards += len(targets)
        return [(site_id, forward) for site_id in targets]

    def note_source_status(self, status):
        if status == STATUS_EXPIRED:
            self.stats.expired += 1
        elif status == STATUS_BAD_VECTOR:
            self.stats.bad_vector += 1

    def apply_replies(self, tracklet_x, replies):
        """Validate replies and submit candidates through the normal engine path.
        Returns the hub's SplitRequests [(site_id, message)]."""
        hub, engine, stats = self.hub, self.hub.engine, self.stats
        site_of_camera = self.topology.site_of_camera
        candidates = {}
        for reply in replies:
            _, _, responder, status, rows, n_examined, n_eligible, n_scored, truncated = reply
            stats.replies += 1
            stats.examined += n_examined
            stats.eligible += n_eligible
            stats.scored += n_scored
            stats.truncated += int(bool(truncated))
            if status == STATUS_BAD_VECTOR:
                stats.bad_vector += 1
            for tracklet_u, score, _version in rows:
                stats.returned += 1
                vertex_u = engine.vertices.get(tracklet_u)
                if vertex_u is None or int(site_of_camera[vertex_u.camera_id]) != responder:
                    stats.invalid_owner += 1
                    continue
                if score > candidates.get(tracklet_u, -np.inf):
                    candidates[tracklet_u] = score
        split_requests = []
        vertices = engine.vertices
        for tracklet_u, score in sorted(candidates.items(), key=lambda item: (-item[1], item[0])):
            pair = (tracklet_x, tracklet_u)
            signature = (self._signature(tracklet_x), self._signature(tracklet_u))
            if self.pair_signature.get(pair) == signature:
                stats.pair_unchanged += 1
                continue
            self.pair_signature[pair] = signature
            if vertices[tracklet_x].person_id == vertices[tracklet_u].person_id:
                stats.already_together += 1
                continue
            if pair in engine.blocked_pairs or (tracklet_u, tracklet_x) in engine.blocked_pairs:
                stats.blocked += 1
                continue
            engine.add_match(tracklet_x, tracklet_u, score)
            if vertices[tracklet_x].person_id == vertices[tracklet_u].person_id:
                stats.accepted += 1
                stats.accepted_pairs.append((tracklet_x, tracklet_u, score))
            elif score < engine.tau_accept:
                stats.below_accept += 1
            else:
                stats.rejected_conflict += 1
            split_requests.extend(hub._collect_split_requests())
        return split_requests


class SiteRecovery:
    """Site side: retains vectors and answers RecoveryRequest / RecoveryForward."""

    def __init__(self, site, topology: Topology, engine_config: dict, settings: dict):
        self.site = site
        self.topology = topology
        self.settings = settings
        self.window_slack = engine_config["window_slack"]
        self.max_walk_time = engine_config.get("max_walk_time", 600.0)
        self.cache = RecoveryCache(settings["horizon"], settings["capacity"])

    def on_tracklet(self, tracklet_id, camera_id, start_time, end_time, vector):
        if vector is not None:
            self.cache.add(tracklet_id, camera_id, start_time, end_time, vector)

    def on_revise(self, tracklet_id, vector):
        self.cache.revise(tracklet_id, vector)

    def on_request(self, message):
        """RecoveryRequest -> RecoveryQuery, or a RecoveryReply with an error status."""
        _, request_id, tracklet_id = message
        entry = self.cache.get(tracklet_id)
        if entry is None:
            return [protocol.MSG_RECOVERY_REPLY, request_id, self.site.site_id, STATUS_EXPIRED,
                    [], 0, 0, 0, False]
        camera_id, start, end, vector, version = entry
        if not valid_vector(vector):
            return [protocol.MSG_RECOVERY_REPLY, request_id, self.site.site_id,
                    STATUS_BAD_VECTOR, [], 0, 0, 0, False]
        return [protocol.MSG_RECOVERY_QUERY, request_id, tracklet_id, camera_id, start, end,
                version, protocol.vector_to_bytes(vector)]

    def on_forward(self, message):
        """RecoveryForward -> RecoveryReply (local scan; U's vector stays here)."""
        (_, request_id, _tracklet_id, camera_id, start, end, _version, vector_bytes,
         watermark) = message
        vector = protocol.bytes_to_vector(vector_bytes)
        status, candidates, n_examined, n_eligible, n_scored, truncated = self.cache.search(
            self.topology, self.window_slack, self.max_walk_time, camera_id, start, end, vector,
            self.settings["threshold"], self.settings["top_k"], watermark)
        return [protocol.MSG_RECOVERY_REPLY, request_id, self.site.site_id, status, candidates,
                n_examined, n_eligible, n_scored, bool(truncated)]


def run_recovery_round(hub, sites, watermark, account, deliver_split_requests, budget=None):
    """One recovery subphase (after the ordinary deltas of a round were delivered).
    `account(message)` records bytes; `deliver_split_requests(list)` routes the hub's
    SplitRequests to sites exactly like the ordinary path. Returns #jobs run."""
    scheduler = hub.recovery
    jobs = scheduler.next_jobs(watermark, budget)
    for request_id, tracklet_x in jobs:
        start_ns = time.perf_counter_ns()
        owner, request = scheduler.request_message(request_id, tracklet_x)
        account(request)
        answer = sites[owner].recovery.on_request(request)
        account(answer)
        if answer[0] == protocol.MSG_RECOVERY_REPLY:          # source could not provide X
            scheduler.note_source_status(answer[3])
            scheduler.stats.latency_ns += time.perf_counter_ns() - start_ns
            continue
        replies = []
        for site_id, forward in scheduler.forward_messages(answer):
            account(forward)
            reply = sites[site_id].recovery.on_forward(forward)
            account(reply)
            replies.append(reply)
        split_requests = scheduler.apply_replies(tracklet_x, replies)
        scheduler.stats.latency_ns += time.perf_counter_ns() - start_ns
        deliver_split_requests(split_requests)
        # the query's own outcome is not "new evidence" for re-querying X
        scheduler.last_signature[tracklet_x] = scheduler._signature(tracklet_x)
    return len(jobs)
