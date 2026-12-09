"""NC (revision plan 6.3): online matching with no constraints and no corrections.

The same matcher and thresholds as ours. Every candidate with score >= tau_accept joins
the two tracklets' persons in a union-find; nothing is ever checked or undone (a revision
can only add joins). This is the cheapest possible online update: matcher + near-O(1)
union-find. Its per-update latency is the floor ours is compared against.
"""
from __future__ import annotations

from ..core.matcher import Matcher

_PRUNE_EVERY = 256


class NCNode:
    def __init__(self, topology, engine_config: dict):
        self.tau_accept = engine_config["tau_accept"]
        self.matcher = Matcher(topology, engine_config["window_slack"], engine_config["tau_keep"],
                               max_walk_time=engine_config.get("max_walk_time", 600.0))
        self.parent: dict[int, int] = {}
        self.max_tracklet_duration = 1.0
        self._n_added = 0

    def _find(self, tracklet_id):
        parent = self.parent
        root = tracklet_id
        while parent[root] != root:
            root = parent[root]
        while parent[tracklet_id] != root:          # path compression
            parent[tracklet_id], tracklet_id = root, parent[tracklet_id]
        return root

    def _join(self, candidates, tracklet_id):
        tau_accept = self.tau_accept
        for other_id, score in candidates:
            if score >= tau_accept:
                root_a, root_b = self._find(tracklet_id), self._find(other_id)
                if root_a != root_b:
                    self.parent[root_a] = root_b

    def on_tracklet(self, tracklet_id, camera_id, start_time, end_time, vector):
        self.parent[tracklet_id] = tracklet_id
        matcher = self.matcher
        candidates = matcher.candidates(camera_id, start_time, vector)
        matcher.add(tracklet_id, camera_id, start_time, end_time, vector)
        self._join(candidates, tracklet_id)
        self.max_tracklet_duration = max(self.max_tracklet_duration, end_time - start_time)
        self._n_added += 1
        if self._n_added % _PRUNE_EVERY == 0:
            matcher.prune(end_time, self.max_tracklet_duration)

    def on_revise(self, tracklet_id, vector):
        matcher = self.matcher
        if not matcher.update_vector(tracklet_id, vector):
            return
        camera_id, start_time, _ = matcher.metadata(tracklet_id)
        self._join(matcher.candidates(camera_id, start_time, vector)
                   + matcher.forward_candidates(tracklet_id, vector), tracklet_id)

    def partition(self):
        return {tracklet_id: self._find(tracklet_id) for tracklet_id in self.parent}
