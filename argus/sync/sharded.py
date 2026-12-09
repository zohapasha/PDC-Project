"""CEN-MT (revision plan 6.2): centralized identity with candidate matching sharded over
N matcher processes.

The hub keeps the one identity graph (the same engine as B5) and every vector. It hands
the candidate search, the expensive part, to N matcher shards. Shard k stores the
tracklets with tracklet_id % N == k, but searches every incoming tracklet against its
share, so the union of the N replies is B5's candidate set. The hub applies a tracklet's
candidates once all N shards have replied, strongest first, rescored with its current
vectors (a revision may have arrived meanwhile).

Messages (hub -> shard, msgpack lists):
    [SHARD_TRACKLET, tracklet_id, camera_id, start, end, vector_bytes]
    [SHARD_REVISE,   tracklet_id, camera_id, start, end, vector_bytes]
Reply (shard -> hub): [shard_id, tracklet_id, kind, [[other_id, score], ...]]
"""
from __future__ import annotations

import numpy as np

from ..common.topology import Topology
from ..common.types import INF
from ..core.engine import IdentityEngine
from ..core.matcher import Matcher
from . import protocol

SHARD_TRACKLET = 0
SHARD_REVISE = 1
_PRUNE_EVERY = 256


class MatcherShard:
    def __init__(self, topology: Topology, engine_config: dict, shard_id: int, n_shards: int):
        self.shard_id, self.n_shards = shard_id, n_shards
        self.matcher = Matcher(topology, engine_config["window_slack"], engine_config["tau_keep"],
                               max_walk_time=engine_config.get("max_walk_time", 600.0))
        self.max_tracklet_duration = 1.0
        self._n_added = 0

    def handle(self, message):
        """Returns the reply [shard_id, tracklet_id, kind, candidates]."""
        kind, tracklet_id, camera_id, start_time, end_time, vector_bytes = message
        vector = protocol.bytes_to_vector(vector_bytes)
        matcher = self.matcher
        owned = tracklet_id % self.n_shards == self.shard_id
        if kind == SHARD_TRACKLET:
            candidates = matcher.candidates(camera_id, start_time, vector)
            if owned:
                matcher.add(tracklet_id, camera_id, start_time, end_time, vector)
                self.max_tracklet_duration = max(self.max_tracklet_duration, end_time - start_time)
                self._n_added += 1
                if self._n_added % _PRUNE_EVERY == 0:
                    matcher.prune(end_time, self.max_tracklet_duration)
        else:
            if owned:
                matcher.update_vector(tracklet_id, vector)
            candidates = (matcher.candidates(camera_id, start_time, vector)
                          + matcher.forward_candidates(tracklet_id, vector, camera_id=camera_id,
                                                       end_time=end_time))
        return [self.shard_id, tracklet_id, kind,
                [[other_id, float(score)] for other_id, score in candidates]]


class ShardedHub:
    def __init__(self, topology: Topology, engine_config: dict, n_shards: int, mode: str = "full"):
        self.engine = IdentityEngine(topology, engine_config["tau_accept"],
                                     engine_config["tau_keep"], mode=mode)
        self.tau_keep = engine_config["tau_keep"]
        self.n_shards = n_shards
        self.vectors: dict[int, np.ndarray] = {}
        self.pending: dict[tuple, list] = {}    # (tracklet_id, kind) -> [replies left, candidates, tag]

    def handle(self, message, tag=None):
        """A site's FullTracklet / FullRevise. Returns the message for every shard, or None."""
        message_type = message[0]
        engine = self.engine
        if message_type == protocol.MSG_FULL_TRACKLET:
            _, tracklet_id, camera_id, start_time, end_time, vector_bytes = message
            engine.add_vertex(tracklet_id, camera_id, start_time, end_time, -1)
            self.vectors[tracklet_id] = protocol.bytes_to_vector(vector_bytes)
            kind = SHARD_TRACKLET
        elif message_type == protocol.MSG_FULL_REVISE:
            tracklet_id, vector_bytes = message[1], message[2]
            vertex = engine.vertices.get(tracklet_id)
            if vertex is None:
                return None
            vector = protocol.bytes_to_vector(vector_bytes)
            self.vectors[tracklet_id] = vector
            for other_id, old_score in list(engine.match_scores.get(tracklet_id, {}).items()):
                if old_score != INF and other_id in self.vectors:
                    engine.update_match(tracklet_id, other_id, float(self.vectors[other_id] @ vector))
            camera_id, start_time, end_time = vertex.camera_id, vertex.start_time, vertex.end_time
            kind = SHARD_REVISE
        else:
            return None
        key = (tracklet_id, kind)
        if key in self.pending:                    # a second revision before the first came back
            self.pending[key][0] += self.n_shards
        else:
            self.pending[key] = [self.n_shards, [], tag]
        return [kind, tracklet_id, camera_id, start_time, end_time, message[-1]]

    def on_reply(self, reply):
        """One shard's reply. Returns the tag of the event it completes, or None."""
        _, tracklet_id, kind, candidates = reply
        entry = self.pending[(tracklet_id, kind)]
        entry[0] -= 1
        entry[1].extend(candidates)
        if entry[0] > 0:
            return None
        del self.pending[(tracklet_id, kind)]
        self._apply(tracklet_id, entry[1])
        return entry[2]

    def _apply(self, tracklet_id, candidates):
        engine, vectors = self.engine, self.vectors
        vector = vectors[tracklet_id]
        stored = engine.match_scores.get(tracklet_id, {})
        rescored = {}
        for other_id, _ in candidates:
            if other_id != tracklet_id and other_id not in stored and other_id in vectors:
                score = float(vectors[other_id] @ vector)   # current vectors
                if score >= self.tau_keep:
                    rescored[other_id] = score
        for other_id, score in sorted(rescored.items(), key=lambda item: -item[1]):
            engine.add_match(tracklet_id, other_id, score)

    def busy(self) -> bool:
        return bool(self.pending)


def run_sharded_central(stream, engine_config: dict, n_shards: int):
    """In-process, in-order reference: every shard answers at once. Returns the hub."""
    from .sim import _iterate_events
    from .nodes import forward_messages
    hub = ShardedHub(stream.topology, engine_config, n_shards)
    shards = [MatcherShard(stream.topology, engine_config, k, n_shards) for k in range(n_shards)]
    for event_type, tracklet_id, camera_id, start_time, end_time, vector, _ in _iterate_events(stream):
        for message in forward_messages(event_type, tracklet_id, camera_id, start_time,
                                        end_time, vector):
            shard_message = hub.handle(message)
            if shard_message is not None:
                for shard in shards:
                    hub.on_reply(shard.handle(shard_message))
    return hub, shards
