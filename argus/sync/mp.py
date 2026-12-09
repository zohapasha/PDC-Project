"""Multi-process runtime: player -> N site processes -> hub process (pyzmq PUSH/PULL).

One OS process per site and one for the hub (spawn start method; no GIL sharing).
Per event the site sends one multipart message: [instrumentation, msg1, msg2, ...].
The instrumentation frame is excluded from byte counts.
Timestamps use time.perf_counter_ns(), which is one system-wide clock on one machine.

Measurement definitions (revision plan 9.6)
  event      : one stream event (a finished tracklet or a vector revision) arriving at a
               site, together with all the work it triggers at the site and the hub.
  e2e latency: from the site receiving the event to the hub having applied the frame of
               messages the site produced for it (record, vectors, match changes).
  settled    : for frames whose application made the hub send SplitRequests, from the site
               receiving the event to the hub receiving the last SplitAck those requests
               caused (versioned splits only). Reported separately.
  throughput : events / (hub done - first event sent). With warmup > 0 also over the
               events after the first `warmup` share of the stream (excludes start-up).

Optional features (all off by default; the defaults reproduce the earlier runtime):
  delay=("uniform"|"heavy"), delivery_seed : random per-frame delay on every outbound
      socket, FIFO per channel (an injector thread owns each socket); process start
      order shuffled by the seed.
  versioned_splits (engine config)        : SplitRequest/SplitAck with versions.
  reliable=True                            : per-site sequence numbers on site->hub frames,
      outbound logs at the sites, duplicate drop / in-order apply at the hub, hub
      snapshots to disk every snapshot_every wall seconds (acknowledged back to the
      sites, which then trim their logs).
  crash_at=f, outage=s (needs reliable)    : the driver kills the hub process after a
      share f of the replay and starts a new one after s seconds; it restores the last
      snapshot and asks every site to resend what the snapshot does not hold.
  pin_cores=True                           : each process pinned to its own core.
  return_state=True                        : hub and site objects are returned (pickled)
      for invariant checks at quiescence.
  mode="central_mt", n_shards=N            : CEN-MT (plan 6.2). Sites forward everything as
      in B5; the hub dispatches each tracklet / revision to N matcher-shard processes and
      applies the candidates when all N have replied (argus/sync/sharded.py). The e2e
      latency of an event ends when its candidates are applied.
"""
from __future__ import annotations

import heapq
import multiprocessing as mp
import os
import pickle
import queue as queue_module
import threading
import time

import msgpack
import numpy as np

from ..common.types import EVENT_TRACKLET
from . import protocol

_HUB_PORT_OFFSET = 1          # hub PULL socket: base_port + 1
_SITE_PORT_OFFSET = 2         # site k PULL socket: base_port + 2 + k

# Control messages on the player/hub -> site sockets and the site -> hub socket
_PLAYER_END = -1              # player -> site: no more events; site -> hub: [-1, site_id]
_HUB_SPLIT_REQUEST = -2       # hub -> site: [-2, tracklet_a, tracklet_b(, version)]
_HUB_FINISH = -3              # hub -> site: hub has everything; exit
_HUB_ACK = -4                 # hub -> site: [-4, seq] frames up to seq are durable at the hub
_HUB_RESYNC = -5              # hub -> site: [-5, seq] restarted hub; resend frames after seq
_SHARD_REPLY = -6             # shard -> hub header: [-6]; frame 1 = msgpack reply
_SPLIT_REPLY_EVENT = 2        # event type in the instrumentation frame of a SplitRequest reply

_BLAS_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# hub CPU categories (revision plan 9.4)
HUB_CATEGORIES = ("decode", "record", "border_matching", "site_match_add", "site_match_del",
                  "split_ack", "split_send", "snapshot", "shard_dispatch", "shard_apply", "other")


def _address(port):
    return f"tcp://127.0.0.1:{port}"


def _delay_seconds(rng, model):
    if model == "uniform":
        return float(rng.uniform(0.0, 0.020))
    if model == "heavy":
        if rng.random() < 0.95:
            return float(rng.uniform(0.0, 0.002))
        return float(rng.uniform(0.050, 0.200))
    return 0.0


class _Outbound:
    """Sends on one zmq PUSH socket, optionally after a random FIFO delay. With a delay
    model an injector thread owns the socket (zmq sockets are not thread-safe)."""

    def __init__(self, socket, model=None, seed=0):
        self.socket, self.model = socket, model
        if model in (None, "none"):
            self.model = None
            return
        self.rng = np.random.default_rng(seed)
        self.queue = queue_module.Queue()
        self.last_due = 0.0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def send(self, payload, multipart=False):
        if self.model is None:
            (self.socket.send_multipart if multipart else self.socket.send)(payload)
            return
        due = max(time.perf_counter() + _delay_seconds(self.rng, self.model), self.last_due)
        self.last_due = due
        self.queue.put((due, payload, multipart))

    def _loop(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            due, payload, multipart = item
            remaining = due - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            (self.socket.send_multipart if multipart else self.socket.send)(payload)

    def close(self):
        if self.model is not None:
            self.queue.put(None)
            self.thread.join(timeout=30)


class _PeakRssSampler:
    """Samples this process's RSS every 0.5 s; keeps the peak."""

    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.peak_bytes = self.process.memory_info().rss
        self._stopped = False
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.thread.start()

    def _sample_loop(self):
        while not self._stopped:
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            time.sleep(0.5)

    def stop(self):
        self._stopped = True
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        return self.peak_bytes


def _cpu_seconds(process):
    cpu_times = process.cpu_times()
    return cpu_times.user + cpu_times.system


def _pin(core):
    if core is None:
        return
    try:
        import psutil
        psutil.Process().cpu_affinity([core])
    except (AttributeError, ValueError, OSError):
        pass


# ======================================================================== site
def _site_main(site_id, topology_json, engine_config, mode, base_port, ready_event,
               start_event, result_queue, options):
    import psutil
    import zmq
    from ..common.topology import Topology
    from .nodes import Site
    from .reliable import SeqSender
    _pin(options.get("cores", {}).get(f"site{site_id}"))
    topology = Topology.from_json(topology_json)
    zmq_context = zmq.Context()
    pull_socket = zmq_context.socket(zmq.PULL)
    pull_socket.bind(_address(base_port + _SITE_PORT_OFFSET + site_id))
    push_socket = zmq_context.socket(zmq.PUSH)
    push_socket.setsockopt(zmq.SNDHWM, 0)          # never block on a down hub: keep queueing
    push_socket.connect(_address(base_port + _HUB_PORT_OFFSET))
    outbound = _Outbound(push_socket, options.get("delay"),
                         options.get("delivery_seed", 0) * 1000 + 101 + site_id)
    site = Site(topology, site_id, engine_config) if mode == "two_level" else None
    reliable = options.get("reliable", False)
    sender = SeqSender() if reliable else None
    rss_sampler = _PeakRssSampler()
    process = psutil.Process()
    ready_event.set()
    start_event.wait()
    latencies_ns = []
    arrivals_ns = []                                # per event, for windowed stats (outage)
    bytes_by_type = {}
    cpu_start, wall_start = _cpu_seconds(process), time.perf_counter()
    unpack, clock_ns = msgpack.unpackb, time.perf_counter_ns
    n_resent = 0

    def send_frames(header, packed_messages):
        if reliable:                               # header + [site_id, seq]
            header = header + [site_id, 0]
            header[-1] = sender.stamp((header, packed_messages))
        outbound.send([msgpack.packb(header)] + packed_messages, multipart=True)

    def send_to_hub(arrival_ns, event_type, messages):
        packed_messages = []
        for message in messages:
            packed = protocol.pack(message)
            bytes_by_type[message[0]] = bytes_by_type.get(message[0], 0) + len(packed)
            packed_messages.append(packed)
        send_frames([arrival_ns, event_type], packed_messages)

    # Player events: [event_type, tracklet_id, camera_id, start, end, vector_bytes].
    while True:
        raw = pull_socket.recv()
        arrival_ns = clock_ns()
        event = unpack(raw)
        kind = event[0]
        if kind == _PLAYER_END:
            send_frames([_PLAYER_END, site_id], [])
            continue
        if kind == _HUB_FINISH:
            break
        if kind == _HUB_SPLIT_REQUEST:
            send_to_hub(arrival_ns, _SPLIT_REPLY_EVENT, site.on_split_request(*event[1:]))
            continue
        if kind == _HUB_ACK:
            sender.on_ack(event[1])
            continue
        if kind == _HUB_RESYNC:                    # restarted hub: resend what it lacks
            for _, (header, packed_messages) in sender.resend(event[1]):
                outbound.send([msgpack.packb(header)] + packed_messages, multipart=True)
                n_resent += 1
            continue
        event_type, tracklet_id, camera_id, start_time, end_time, vector_bytes = event
        if site is not None:
            vector = np.frombuffer(vector_bytes, np.float32)
            if event_type == EVENT_TRACKLET:
                messages = site.on_tracklet(tracklet_id, camera_id, start_time, end_time, vector)
            else:
                messages = site.on_revise(tracklet_id, camera_id, vector)
        elif event_type == EVENT_TRACKLET:           # centralized: forward everything
            messages = [[protocol.MSG_FULL_TRACKLET, tracklet_id, camera_id, start_time,
                         end_time, vector_bytes]]
        else:
            messages = [[protocol.MSG_FULL_REVISE, tracklet_id, vector_bytes]]
        latencies_ns.append(clock_ns() - arrival_ns)
        arrivals_ns.append(arrival_ns)
        send_to_hub(arrival_ns, event_type, messages)
    wall_seconds = time.perf_counter() - wall_start
    result = {"site_id": site_id, "site_latency_ns": np.array(latencies_ns, np.int64),
              "site_arrival_ns": np.array(arrivals_ns, np.int64),
              "bytes": bytes_by_type, "peak_rss_bytes": rss_sampler.stop(),
              "cpu_seconds": _cpu_seconds(process) - cpu_start, "wall_seconds": wall_seconds,
              "n_resent": n_resent, "peak_log": sender.peak_log if sender else 0}
    if site is not None:
        result["op_log"] = site.node.engine.op_log
        result["partition"] = site.node.engine.partition()
        result["n_stale_splits"] = site.n_stale_splits
        if options.get("return_state"):
            result["state"] = pickle.dumps(site)
    result_queue.put(("site", result))
    outbound.close()
    time.sleep(0.2)
    push_socket.close(linger=-1)                    # never drop the END marker
    pull_socket.close()
    zmq_context.term()


# ======================================================================== hub
def _hub_main(n_sites, topology_json, engine_config, mode, base_port, ready_event,
              start_event, result_queue, options):
    import psutil
    import zmq
    from ..common.topology import Topology
    from .nodes import CentralHub, Hub
    from .reliable import SeqReceiver
    _pin(options.get("cores", {}).get("hub"))
    topology = Topology.from_json(topology_json)
    zmq_context = zmq.Context()
    pull_socket = zmq_context.socket(zmq.PULL)
    pull_socket.bind(_address(base_port + _HUB_PORT_OFFSET))
    reliable = options.get("reliable", False)
    snapshot_path = options.get("snapshot_path")
    restored = options.get("restore") and snapshot_path and os.path.exists(snapshot_path)
    receivers = [SeqReceiver() for _ in range(n_sites)] if reliable else None
    sites_ended = set()
    if restored:
        with open(snapshot_path, "rb") as file:
            hub, applied, sites_ended = pickle.load(file)
        for receiver, value in zip(receivers, applied):
            receiver.reset_to(value)
    elif mode == "central_mt":
        from .sharded import ShardedHub
        hub = ShardedHub(topology, engine_config, options["n_shards"])
    else:
        hub = (Hub(topology, engine_config) if mode == "two_level"
               else CentralHub(topology, engine_config))
    shard_sockets = []
    for shard_id in range(options.get("n_shards", 0) if mode == "central_mt" else 0):
        shard_socket = zmq_context.socket(zmq.PUSH)
        shard_socket.setsockopt(zmq.SNDHWM, 0)
        shard_socket.connect(_address(base_port + _SITE_PORT_OFFSET + n_sites + shard_id))
        shard_sockets.append(shard_socket)
    site_sockets = []
    for site_id in range(n_sites):
        site_socket = zmq_context.socket(zmq.PUSH)
        site_socket.setsockopt(zmq.SNDHWM, 0)
        site_socket.connect(_address(base_port + _SITE_PORT_OFFSET + site_id))
        site_sockets.append(_Outbound(site_socket, options.get("delay"),
                                      options.get("delivery_seed", 0) * 1000 + 7 + site_id
                                      + (500 if restored else 0)))
    rss_sampler = _PeakRssSampler()
    process = psutil.Process()
    ready_event.set()
    start_event.wait()
    if restored:
        time.sleep(0.3)                             # let the site sockets reconnect
        for site_id, outbound in enumerate(site_sockets):
            outbound.send(msgpack.packb([_HUB_RESYNC, receivers[site_id].applied]))
    latencies = []                                  # (end-to-end ns, event_type, applied at ns)
    settled_ns = []                                 # versioned: event -> last SplitAck
    split_origin = {}                               # split key -> arrival_ns of its cause
    n_messages = 0
    outstanding_split_requests = 0                  # SplitRequests not yet answered
    split_request_bytes = 0
    cpu_start, wall_start = _cpu_seconds(process), time.perf_counter()
    first_message_ns = None
    unpack, clock_ns = protocol.unpack, time.perf_counter_ns
    sends_split_requests = mode == "two_level"
    versioned = bool(engine_config.get("versioned_splits", False))
    category_ns = dict.fromkeys(HUB_CATEGORIES, 0)
    category_of = {protocol.MSG_TRACKLET_RECORD: "record", protocol.MSG_BORDER_TRACKLET: "border_matching",
                   protocol.MSG_BORDER_REVISE: "border_matching", protocol.MSG_EDGE_ADD: "site_match_add",
                   protocol.MSG_EDGE_DELETE: "site_match_del", protocol.MSG_SPLIT_ACK: "split_ack",
                   protocol.MSG_FULL_TRACKLET: "border_matching", protocol.MSG_FULL_REVISE: "border_matching"}
    snapshot_every = options.get("snapshot_every") if reliable else None
    next_snapshot = time.perf_counter() + snapshot_every if snapshot_every else None
    snapshot_seconds = []
    n_duplicates_dropped = 0

    def take_snapshot():
        start = time.perf_counter_ns()
        applied = [receiver.applied for receiver in receivers]
        tmp_path = snapshot_path + ".tmp"
        with open(tmp_path, "wb") as file:
            pickle.dump((hub, applied, sites_ended), file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, snapshot_path)          # atomic: a crash never leaves half a file
        for site_id, outbound in enumerate(site_sockets):   # ack only what is durable
            outbound.send(msgpack.packb([_HUB_ACK, applied[site_id]]))
        elapsed = time.perf_counter_ns() - start
        category_ns["snapshot"] += elapsed
        snapshot_seconds.append(elapsed / 1e9)

    def apply_frame(header, packed_messages):
        nonlocal first_message_ns, outstanding_split_requests, split_request_bytes, n_messages
        arrival_ns, event_type = header[0], header[1]
        if arrival_ns == _PLAYER_END:
            sites_ended.add(event_type)               # header = [END, site_id(, seq)]
            return
        if first_message_ns is None:
            first_message_ns = clock_ns()
        if event_type == _SPLIT_REPLY_EVENT and not versioned:
            outstanding_split_requests -= 1
        if shard_sockets:                           # CEN-MT: dispatch, apply on replies
            for packed in packed_messages:
                start = clock_ns()
                message = unpack(packed)
                decoded = clock_ns()
                category_ns["decode"] += decoded - start
                shard_message = hub.handle(message, tag=(arrival_ns, event_type))
                if shard_message is not None:
                    packed_shard_message = msgpack.packb(shard_message)
                    for shard_socket in shard_sockets:
                        shard_socket.send(packed_shard_message)
                category_ns["shard_dispatch"] += clock_ns() - decoded
            n_messages += len(packed_messages)
            return
        for packed in packed_messages:
            start = clock_ns()
            message = unpack(packed)
            decoded = clock_ns()
            category_ns["decode"] += decoded - start
            split_requests = hub.handle(message)
            handled = clock_ns()
            category_ns[category_of.get(message[0], "other")] += handled - decoded
            if versioned and message[0] == protocol.MSG_SPLIT_ACK:
                key = (min(message[1], message[2]), max(message[1], message[2]))
                origin = split_origin.pop(key, None)
                if origin is not None and key not in hub.pending_splits:
                    settled_ns.append(handled - origin)
            if sends_split_requests and split_requests:
                for site_id, split_request in split_requests:
                    split_request_bytes += len(protocol.pack(split_request))
                    site_sockets[site_id].send(msgpack.packb([_HUB_SPLIT_REQUEST, *split_request[1:]]))
                    outstanding_split_requests += 1
                    if versioned:
                        split_origin[(split_request[1], split_request[2])] = arrival_ns
                category_ns["split_send"] += clock_ns() - handled
        n_messages += len(packed_messages)
        if event_type != _SPLIT_REPLY_EVENT:
            applied_ns = clock_ns()
            latencies.append((applied_ns - arrival_ns, event_type, applied_ns))

    def apply_shard_reply(raw_reply):
        start = clock_ns()
        tag = hub.on_reply(msgpack.unpackb(raw_reply))
        applied_ns = clock_ns()
        category_ns["shard_apply"] += applied_ns - start
        if tag is not None:
            latencies.append((applied_ns - tag[0], tag[1], applied_ns))

    def busy():
        if len(sites_ended) < n_sites:
            return True
        if shard_sockets:
            return hub.busy()
        if versioned and mode == "two_level":
            return bool(hub.pending_splits)
        return outstanding_split_requests > 0

    while busy():
        if next_snapshot is not None and time.perf_counter() >= next_snapshot:
            take_snapshot()
            next_snapshot = time.perf_counter() + snapshot_every
        if next_snapshot is not None and not pull_socket.poll(50):
            continue
        frames = pull_socket.recv_multipart()
        header = msgpack.unpackb(frames[0])
        if header[0] == _SHARD_REPLY:
            apply_shard_reply(frames[1])
        elif reliable:                                # header = [..., site_id, seq]
            site_id, seq = header[-2], header[-1]
            duplicates_before = receivers[site_id].n_duplicates
            ready = receivers[site_id].receive(seq, (header[:-2], frames[1:]))
            n_duplicates_dropped += receivers[site_id].n_duplicates - duplicates_before
            for ready_header, packed_messages in ready:
                apply_frame(ready_header, packed_messages)
        else:
            apply_frame(header, frames[1:])
    for outbound in site_sockets:
        outbound.send(msgpack.packb([_HUB_FINISH]))
    for shard_socket in shard_sockets:
        shard_socket.send(msgpack.packb([_HUB_FINISH]))
    end_ns = clock_ns()
    wall_seconds = time.perf_counter() - wall_start
    engine = hub.engine
    result = {"e2e_latency_ns": np.array([entry[0] for entry in latencies], np.int64),
              "e2e_event_type": np.array([entry[1] for entry in latencies], np.int8),
              "e2e_applied_ns": np.array([entry[2] for entry in latencies], np.int64),
              "settled_ns": np.array(settled_ns, np.int64),
              "end_ns": end_ns, "first_message_ns": first_message_ns, "n_messages": n_messages,
              "peak_rss_bytes": rss_sampler.stop(), "cpu_seconds": _cpu_seconds(process) - cpu_start,
              "wall_seconds": wall_seconds, "partition": engine.partition(), "op_log": engine.op_log,
              "n_split_requests": getattr(hub, "n_split_requests", 0),
              "n_stale_acks": getattr(hub, "n_stale_acks", 0),
              "split_request_bytes": split_request_bytes, "category_ns": category_ns,
              "snapshot_seconds": snapshot_seconds, "restored": bool(restored),
              "n_duplicates_dropped": n_duplicates_dropped}
    if options.get("return_state"):
        result["state"] = pickle.dumps(hub)
    result_queue.put(("hub", result))
    for outbound in site_sockets:
        outbound.close()
        outbound.socket.close(linger=-1)
    for shard_socket in shard_sockets:
        shard_socket.close(linger=-1)
    pull_socket.close()
    zmq_context.term()


# ======================================================================== shard
def _shard_main(shard_id, n_shards, n_sites, topology_json, engine_config, base_port,
                ready_event, start_event, result_queue, options):
    """CEN-MT matcher shard: answers every tracklet against its share of stored tracklets."""
    import psutil
    import zmq
    from ..common.topology import Topology
    from .sharded import MatcherShard
    _pin(options.get("cores", {}).get(f"shard{shard_id}"))
    topology = Topology.from_json(topology_json)
    shard = MatcherShard(topology, engine_config, shard_id, n_shards)
    zmq_context = zmq.Context()
    pull_socket = zmq_context.socket(zmq.PULL)
    pull_socket.bind(_address(base_port + _SITE_PORT_OFFSET + n_sites + shard_id))
    push_socket = zmq_context.socket(zmq.PUSH)
    push_socket.setsockopt(zmq.SNDHWM, 0)
    push_socket.connect(_address(base_port + _HUB_PORT_OFFSET))
    rss_sampler = _PeakRssSampler()
    process = psutil.Process()
    ready_event.set()
    start_event.wait()
    cpu_start, wall_start = _cpu_seconds(process), time.perf_counter()
    reply_header = msgpack.packb([_SHARD_REPLY])
    n_requests = 0
    while True:
        message = msgpack.unpackb(pull_socket.recv())
        if message[0] == _HUB_FINISH:
            break
        push_socket.send_multipart([reply_header, msgpack.packb(shard.handle(message))])
        n_requests += 1
    result_queue.put(("shard", {"shard_id": shard_id, "n_requests": n_requests,
                                "n_scored": shard.matcher.n_scored,
                                "cpu_seconds": _cpu_seconds(process) - cpu_start,
                                "wall_seconds": time.perf_counter() - wall_start,
                                "peak_rss_bytes": rss_sampler.stop()}))
    push_socket.close(linger=-1)
    pull_socket.close()
    zmq_context.term()


# ======================================================================== player
def _player_main(stream_path, topology_json, base_port, speed, ready_event, start_event,
                 result_queue, options):
    import zmq
    from ..common.topology import Topology
    from ..gen.campus import Stream
    _pin(options.get("cores", {}).get("player"))
    stream = Stream.load(stream_path)
    topology = Topology.from_json(topology_json)
    zmq_context = zmq.Context()
    site_sockets = []
    for site_id in range(topology.n_sites):
        site_socket = zmq_context.socket(zmq.PUSH)
        site_socket.connect(_address(base_port + _SITE_PORT_OFFSET + site_id))
        site_sockets.append(_Outbound(site_socket, options.get("delay"),
                                      options.get("delivery_seed", 0) * 1000 + 31 + site_id))
    site_of_camera = topology.site_of_camera
    # pre-encode events (excluded from timing)
    encoded_events, destination_sites, event_times = [], [], []
    for i in range(len(stream.event_times)):
        tracklet_id = int(stream.event_tracklet_ids[i])
        camera_id = int(stream.camera_ids[tracklet_id])
        encoded_events.append(msgpack.packb([
            int(stream.event_types[i]), tracklet_id, camera_id,
            float(stream.start_times[tracklet_id]), float(stream.end_times[tracklet_id]),
            stream.event_vectors[i].tobytes()]))
        destination_sites.append(int(site_of_camera[camera_id]))
        event_times.append(float(stream.event_times[i]))
    first_event_time = event_times[0] if event_times else 0.0
    warmup_index = int(options.get("warmup", 0.0) * len(encoded_events))
    ready_event.set()
    start_event.wait()
    start_ns = time.perf_counter_ns()
    warmup_ns = start_ns
    wall_start = time.perf_counter()
    for i in range(len(encoded_events)):
        if speed:
            target = wall_start + (event_times[i] - first_event_time) / speed
            remaining = target - time.perf_counter()
            if remaining > 0.002:
                time.sleep(remaining - 0.001)
            while time.perf_counter() < target:      # spin for the last millisecond
                pass
        if i == warmup_index:
            warmup_ns = time.perf_counter_ns()
        site_sockets[destination_sites[i]].send(encoded_events[i])
    end_ns = time.perf_counter_ns()
    for outbound in site_sockets:
        outbound.send(msgpack.packb([_PLAYER_END]))
    result_queue.put(("player", {"start_ns": start_ns, "end_ns": end_ns, "warmup_ns": warmup_ns,
                                 "warmup_index": warmup_index, "n_events": len(encoded_events),
                                 "send_seconds": time.perf_counter() - wall_start}))
    for outbound in site_sockets:
        outbound.close()
        outbound.socket.close(linger=-1)
    zmq_context.term()


def _report_errors(target, result_queue, *args):
    try:
        target(*args)
    except BaseException:
        import traceback
        result_queue.put(("error", traceback.format_exc()))
        raise


# ======================================================================== driver
def _core_plan(n_sites, n_shards=0):
    """hub, sites, shards, player each on its own core, leaving core 0 to the OS (plan 9.3)."""
    n_cores = os.cpu_count() or 1
    names = (["hub"] + [f"site{k}" for k in range(n_sites)]
             + [f"shard{k}" for k in range(n_shards)] + ["player"])
    if len(names) + 1 > n_cores:
        return {}
    return {name: 1 + i for i, name in enumerate(names)}


def run_mp(stream_path: str, topology, engine_config: dict, mode: str = "two_level", speed=None,
           base_port: int | None = None, timeout: float = 1200.0,
           blas_threads: int | None = None, delay: str | None = None, delivery_seed: int = 0,
           reliable: bool = False, snapshot_every: float = 5.0, crash_at: float | None = None,
           outage: float = 5.0, pin_cores: bool = False, warmup: float = 0.0,
           return_state: bool = False, snapshot_dir: str | None = None,
           n_shards: int = 2) -> dict:
    """mode: 'two_level' (ours), 'central' (B5) or 'central_mt' (CEN-MT, n_shards matchers). speed=None replays as fast as possible
    (max throughput); speed=k replays k x real time (latency at a given load).
    blas_threads=k caps the BLAS/OpenMP threads of every child process (the children are
    spawned, so they read the environment when they import numpy). On a machine with few
    cores, uncapped BLAS pools of the hub, every site and the player oversubscribe the CPU.
    None leaves the library defaults (as in the synthetic runs).
    See the module docstring for delay / reliable / crash_at / pin_cores / warmup."""
    if crash_at is not None and not (reliable and engine_config.get("versioned_splits")):
        raise ValueError("crash_at needs reliable=True and versioned_splits")
    if mode == "central_mt" and reliable:
        raise ValueError("central_mt runs without the reliable channel layer")
    n_shards = n_shards if mode == "central_mt" else 0
    mp_context = mp.get_context("spawn")
    base_port = base_port or (20000 + (os.getpid() * 7 + int(time.time())) % 20000)
    n_sites = topology.n_sites
    topology_json = topology.to_json()
    result_queue = mp_context.Queue()
    start_event = mp_context.Event()
    snapshot_path = None
    if reliable:
        import tempfile
        snapshot_dir = snapshot_dir or tempfile.mkdtemp(prefix="argus_snap_")
        snapshot_path = os.path.join(snapshot_dir, f"hub_{base_port}.pkl")
    options = {"delay": delay, "delivery_seed": delivery_seed, "reliable": reliable,
               "snapshot_every": snapshot_every, "snapshot_path": snapshot_path,
               "return_state": return_state, "warmup": warmup,
               "cores": _core_plan(n_sites, n_shards) if pin_cores else {},
               "n_shards": n_shards}
    ready_events = [mp_context.Event() for _ in range(n_sites + n_shards + 2)]  # hub, sites, shards, player
    hub_args = (n_sites, topology_json, engine_config, mode, base_port)
    processes = [mp_context.Process(target=_report_errors, name="hub", args=(
        _hub_main, result_queue, *hub_args, ready_events[0], start_event, result_queue, options))]
    for site_id in range(n_sites):
        processes.append(mp_context.Process(target=_report_errors, name=f"site{site_id}", args=(
            _site_main, result_queue, site_id, topology_json, engine_config, mode, base_port,
            ready_events[1 + site_id], start_event, result_queue, options)))
    for shard_id in range(n_shards):
        processes.append(mp_context.Process(target=_report_errors, name=f"shard{shard_id}", args=(
            _shard_main, result_queue, shard_id, n_shards, n_sites, topology_json, engine_config,
            base_port, ready_events[1 + n_sites + shard_id], start_event, result_queue, options)))
    processes.append(mp_context.Process(target=_report_errors, name="player", args=(
        _player_main, result_queue, stream_path, topology_json, base_port, speed,
        ready_events[-1], start_event, result_queue, options)))
    start_order = list(range(len(processes)))
    if delay not in (None, "none"):                 # seeded start order (plan 5.1.3)
        np.random.default_rng(delivery_seed).shuffle(start_order)
    saved_env = {name: os.environ.get(name) for name in _BLAS_THREAD_ENV_VARS}
    if blas_threads:
        for name in _BLAS_THREAD_ENV_VARS:
            os.environ[name] = str(int(blas_threads))
    try:
        for index in start_order:
            processes[index].start()
        for ready_event in ready_events:
            if not ready_event.wait(timeout=300):
                for process in processes:
                    process.kill()
                raise RuntimeError("process failed to become ready")
        time.sleep(0.5)                             # let zmq connections settle
        start_event.set()
        results = {"sites": [], "shards": []}
        crash_info = None
        if crash_at is not None:
            crash_info = _crash_and_restart(processes, mp_context, hub_args, start_event,
                                            result_queue, options, stream_path, speed,
                                            crash_at, outage)
    finally:
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    deadline = time.time() + timeout
    try:
        while (len(results["sites"]) < n_sites or len(results["shards"]) < n_shards
               or "hub" not in results or "player" not in results):
            try:
                kind, result = result_queue.get(timeout=max(1.0, deadline - time.time()))
            except queue_module.Empty:
                alive = [process.name for process in processes if process.is_alive()]
                raise TimeoutError(f"run_mp timed out after {timeout}s; got "
                                   f"{sorted(k for k in results if results[k])}, alive={alive}")
            if kind == "error":
                raise RuntimeError("child process failed: " + result)
            if kind in ("site", "shard"):
                results[kind + "s"].append(result)
            else:
                results[kind] = result
        for process in processes:
            process.join(timeout=30)
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
        if snapshot_path and os.path.exists(snapshot_path):
            os.remove(snapshot_path)
    hub_result, player_result = results["hub"], results["player"]
    results["elapsed_s"] = (hub_result["end_ns"] - player_result["start_ns"]) / 1e9
    results["throughput"] = player_result["n_events"] / results["elapsed_s"]
    results["quiescence_s"] = (hub_result["end_ns"] - player_result["end_ns"]) / 1e9
    if warmup:
        n_after = player_result["n_events"] - player_result["warmup_index"]
        results["throughput_warm"] = n_after / ((hub_result["end_ns"] - player_result["warmup_ns"]) / 1e9)
    if return_state:
        hub_result["hub"] = pickle.loads(hub_result.pop("state"))
        for site_result in results["sites"]:
            site_result["site"] = pickle.loads(site_result.pop("state"))
        results["sites"].sort(key=lambda site_result: site_result["site_id"])
    results["crash"] = crash_info
    return results


def _crash_and_restart(processes, mp_context, hub_args, start_event, result_queue, options,
                       stream_path, speed, crash_at, outage):
    """Kill the hub after a share `crash_at` of the replay, restart it `outage` s later."""
    from ..gen.campus import Stream
    stream = Stream.load(stream_path)
    replay_seconds = float(stream.event_times[-1] - stream.event_times[0]) / speed if speed else None
    if replay_seconds is None:
        raise ValueError("crash_at needs a fixed replay speed")
    time.sleep(crash_at * replay_seconds)
    hub_process = processes[0]
    crash_ns = time.perf_counter_ns()
    hub_process.kill()
    hub_process.join(timeout=30)
    time.sleep(outage)
    ready_event = mp_context.Event()
    new_hub = mp_context.Process(target=_report_errors, name="hub", args=(
        _hub_main, result_queue, *hub_args, ready_event, start_event, result_queue,
        dict(options, restore=True)))
    new_hub.start()
    ready_event.wait(timeout=300)
    processes[0] = new_hub
    return {"crash_ns": crash_ns, "restart_ns": time.perf_counter_ns(),
            "crash_at": crash_at, "outage_s": outage}
