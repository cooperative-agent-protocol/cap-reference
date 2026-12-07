# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""Time without a common clock (RFC-0004).

The kernel needs every process to read time within `eps` of the others'. A site's clocks cannot be asked for that:
the time of day is set by whoever serves it, and a correction is a jump (or minutes of running fast). So no time
here is read off the time of day (it only numbers an arbiter's epochs: `wall_epoch`). Each process reads a clock of
its own that only runs - it starts at some number when the computer starts and is never set - and names it
(`timeline`): one start of one computer.

Every time on the wire is the arbiter's. A gate measures the difference between the arbiter's clock and its own by
question and answer (`LinkClock`): it sends its reading t1, the arbiter answers with its readings t2 (on arrival) and
t3 (on reply; an arbiter that answers at once gives one reading for both), the gate reads t4 on arrival. Whatever
the two delays were,

    offset = ((t2 - t1) + (t3 - t4)) / 2      is within      ((t4 - t1) - (t3 - t2)) / 2

of the true difference but for the two clocks' drift between t1 and t4 (an answer that was long in the making
measures little), and that bound grows by the drift for as long as the measurement is used, and by the drift
between now and the time that is converted. A time is converted only while the bound stays within the site's `eps`
for every time within `keep` of now, and only if it is one of those; otherwise the message that carried it is
treated as lost. Losing messages can only stop a machine.

A question is told from every other by its number, and the numbers of one measure begin at a number drawn by chance
(62 bits): the answer to a question of another start of this computer - whose clock may have read the same - is
not taken for the answer to this one, short of that chance.
"""
from __future__ import annotations

import math
import secrets
import time
import uuid
from dataclasses import dataclass

_PROCESS = uuid.uuid4().hex[:12]


def _raw_ns() -> int:
    raw = getattr(time, "CLOCK_MONOTONIC_RAW", None)             # the counter itself: no service adjusts its rate
    return time.clock_gettime_ns(raw) if raw is not None else time.monotonic_ns()


def _asleep_us() -> int:
    """How long this computer has been suspended since it started, in microseconds (0 where the system does not
    tell). It is the difference of two clocks that run alike; a look during which this process was held up is
    taken again, so that a look is good to a twentieth of a millisecond."""
    boot, mono = getattr(time, "CLOCK_BOOTTIME", None), getattr(time, "CLOCK_MONOTONIC", None)
    if boot is None or mono is None:
        return 0
    while True:
        before, with_sleep, after = (time.clock_gettime_ns(c) for c in (mono, boot, mono))
        if after - before < 100_000:
            return (with_sleep - (before + after) // 2) // 1000


def _boot_id() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
            return f.read().strip().replace("-", "")[:16] or None
    except OSError:
        return None


class LocalClock:
    """This computer's clock that only runs, in whole milliseconds, and the name of its timeline.

    The timeline is one start of the computer, and ends early when the computer is suspended (the counter stands
    still then, so readings before and after are not on one line). A suspension is seen by the time asleep having
    grown by a millisecond or more between two looks - none is taken to be shorter than two - and every one gives
    the line another name: the whole milliseconds asleep. Two processes of one start of one computer name the line
    alike, unless their looks fall on either side of a whole millisecond: each then takes the other's times for
    another clock's, which is the careful reading. So does a process that starts again where the system does not
    name its start: every process is then a timeline of its own. Where the system neither counts the time it is
    suspended nor tells it, a process of the kernel must not be kept across a suspension: nothing here can see
    that one has happened."""

    def __init__(self) -> None:
        boot = _boot_id()
        self._base = boot if boot is not None else f"p{_PROCESS}"
        self._asleep = _asleep_us()

    def ms(self) -> int:
        return _raw_ns() // 1_000_000

    def timeline(self) -> str:
        asleep = _asleep_us()
        if abs(asleep - self._asleep) >= 1000:                   # suspended since the last look: another line
            self._asleep = asleep
        part = (self._asleep + 500) // 1000
        return self._base if part == 0 else f"{self._base}.{part}"


@dataclass
class _Sample:
    offset: int        # the other clock minus this one (ms), as measured
    bound: int         # ... to within this, when it was measured
    at: int            # this clock then


class LinkClock:
    """A gate's measure of the clocks that arbiter times are read off, one per timeline."""

    def __init__(self, eps_ms: int, keep_ms: int, drift_ppm: float = 200.0, probe_every_ms: int = 1000) -> None:
        # keep: how far from now a time that is converted can lie, and how long after its conversion it can still
        # decide something. For a gate that is the life of a grant: its expiry is at most max_life ahead of its
        # message, and is compared until it has passed.
        self.eps, self.keep = int(eps_ms), int(keep_ms)
        # Each clock's rate is within drift_ppm of true time: per millisecond of this clock, the two drift apart
        # by at most this much (both may drift, in opposite directions; this one may be the slow one).
        rate = float(drift_ppm) * 1e-6
        self.drift = 2.0 * rate / (1.0 - rate)
        self.probe_every = int(probe_every_ms)
        self._samples: dict[str, _Sample] = {}
        self._sent: dict[int, int] = {}                          # probe number -> my reading when it left
        self._number = secrets.randbits(62)                      # (no other measure's numbers begin here)
        self._last_probe: int | None = None

    # ---- measuring ---------------------------------------------------------------------------------------------
    def probe_due(self, now: int, timeline: str | None = None) -> bool:
        """Ask again: every `probe_every`, and five times as often while the line in use has no good measure."""
        if self._last_probe is None:
            return True
        every = self.probe_every if timeline is not None and self.usable(timeline, now) else self.probe_every // 5
        return now - self._last_probe >= every

    def probe(self, now: int) -> tuple[int, int]:
        """(number, my reading): what to send."""
        self._number += 1
        self._sent[self._number] = now
        self._last_probe = now
        for n in [n for n, t in self._sent.items() if now - t > 30_000]:
            del self._sent[n]
        return self._number, now

    def on_reply(self, timeline: str, number: int, sent: int, received: int, replied: int, now: int) -> bool:
        """The arbiter's answer. Kept if it measures its timeline better than what is known. True: it was mine."""
        if self._sent.pop(number, None) != sent or replied < received or now < sent:
            return False
        there = replied - received                               # the arbiter's own time between arrival and reply
        way = (now - sent) - there
        if way < 0:                                              # (drift, or the readings' rounding: not used)
            return False
        offset = ((received - sent) + (replied - now)) // 2
        # half the time on the way; four whole-number readings; and what the clocks drifted apart since the question
        bound = (way + 1) // 2 + 2 + self._drifted(now - sent)
        old = self._samples.get(timeline)
        if old is None or bound <= self._bound(old, now):
            self._samples[timeline] = _Sample(offset, bound, now)
        return True

    def _drifted(self, ms: int) -> int:
        """How far the two clocks can have run apart between two readings of this one that are `ms` apart."""
        return math.ceil(self.drift * (ms + 1))

    def _bound(self, s: _Sample, now: int) -> int:
        return s.bound + self._drifted(max(0, now - s.at))

    def bound(self, timeline: str, now: int) -> int | None:
        """How far the conversion of a time within `keep` of now can be off, or None with no measure of that line."""
        s = self._samples.get(timeline)
        return None if s is None else self._bound(s, now) + self._drifted(self.keep)

    def usable(self, timeline: str, now: int) -> bool:
        b = self.bound(timeline, now)
        return b is not None and b <= self.eps

    # ---- converting --------------------------------------------------------------------------------------------
    def to_local(self, timeline: str, t: int, now: int) -> int | None:
        """A time of that timeline on this clock, or None when it cannot be told within `eps`."""
        if not self.usable(timeline, now):
            return None
        local = t - self._samples[timeline].offset
        return local if abs(local - now) <= self.keep else None

    def to_timeline(self, timeline: str, t: int, now: int) -> int | None:
        """A time of this clock on that timeline, or None when it cannot be told within `eps`."""
        if not self.usable(timeline, now) or abs(t - now) > self.keep:
            return None
        return t + self._samples[timeline].offset


EPOCH_SECONDS, EPOCH_CHANCE = 32, 31          # bits. (The wire has 64: one more than these, for epochs that are
#                                               taken past a time of day that has stopped at its largest.)


def wall_epoch(above: int = 0) -> int:
    """The number of a new epoch: the time of day in seconds, and below it 31 bits of chance. It has to be larger
    than every earlier one, which the time of day makes it, or else `above` (the latest epoch that is known of: the
    arbiter's own, or one that a gate names where the arbiter found no journal and the time of day was set back):
    the number is past that one's second. And it must not be one that was used: where the second is one that was
    used before, chance makes it another number, short of one in 2^31 - never a number counted on from a known
    one, which a later arbiter with no journal would count to again."""
    seconds = max(min(int(time.time()), (1 << EPOCH_SECONDS) - 1), (above >> EPOCH_CHANCE) + 1)
    return (seconds << EPOCH_CHANCE) | secrets.randbits(EPOCH_CHANCE)


__all__ = ["LinkClock", "LocalClock", "wall_epoch"]
