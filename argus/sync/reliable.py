"""Per-channel sequence numbers, outbound log and idempotent in-order apply
(revision plan 8.1). Transport independent: used by the randomized delivery simulator
(des.py) and the multi-process runtime (mp.py).

  sender   : numbers every frame 1, 2, 3, ... and keeps it in an outbound log until the
             receiver acknowledges it (cumulative ack); resend(after) replays the log.
  receiver : applies frames strictly in sequence order. A frame at or below the last
             applied number is a duplicate and is dropped; a frame from the future is
             held until the gap is filled (reordering on the wire).
"""
from __future__ import annotations


class SeqSender:
    def __init__(self):
        self.next_seq = 1
        self.log: dict[int, object] = {}        # seq -> frame, not yet acknowledged
        self.acked = 0
        self.peak_log = 0

    def stamp(self, frame):
        seq = self.next_seq
        self.next_seq += 1
        self.log[seq] = frame
        self.peak_log = max(self.peak_log, len(self.log))
        return seq

    def on_ack(self, seq):
        """Cumulative ack: the receiver applied every frame up to seq."""
        for old in range(self.acked + 1, seq + 1):
            self.log.pop(old, None)
        self.acked = max(self.acked, seq)

    def resend(self, after):
        """Frames with seq > after, in order (after a receiver restart)."""
        return [(seq, self.log[seq]) for seq in sorted(self.log) if seq > after]


class SeqReceiver:
    def __init__(self):
        self.applied = 0
        self.held: dict[int, object] = {}
        self.n_duplicates = 0
        self.n_held = 0

    def receive(self, seq, frame):
        """Returns the frames now applicable, in order (possibly none)."""
        if seq <= self.applied or seq in self.held:
            self.n_duplicates += 1
            return []
        if seq != self.applied + 1:
            self.held[seq] = frame
            self.n_held += 1
            return []
        ready = [frame]
        self.applied = seq
        while self.applied + 1 in self.held:
            self.applied += 1
            ready.append(self.held.pop(self.applied))
        return ready

    def reset_to(self, applied):
        """After restoring a snapshot taken when `applied` frames had been applied."""
        self.applied = applied
        self.held = {}
