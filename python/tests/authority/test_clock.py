# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""A gate's measure of the arbiter's clock, and the number of an arbiter that finds nothing of its predecessors."""
from __future__ import annotations

import secrets
import time

from cap_sdk.authority import clock
from cap_sdk.authority.clock import LinkClock, wall_epoch

EPS, KEEP = 100, 20_200


def test_every_suspension_gives_the_timeline_another_name(monkeypatch):
    """Also one that leaves the time asleep within the same hundredth of a second."""
    asleep = [6_000]
    monkeypatch.setattr(clock, "_asleep_us", lambda: asleep[0])
    monkeypatch.setattr(clock, "_boot_id", lambda: "boot")
    local = clock.LocalClock()
    first = local.timeline()
    asleep[0] = 6_400                                                # (two looks at one sleep: within a millisecond)
    assert local.timeline() == first
    asleep[0] = 14_000                                               # 8 ms more
    second = local.timeline()
    asleep[0] = 15_900                                               # the shortest there is, as two looks see it
    assert len({first, second, local.timeline()}) == 3
    assert clock.LocalClock().timeline() == local.timeline()         # another process of this start of the computer


def test_an_answer_measures_the_other_clock_to_within_half_its_time_on_the_way():
    link = LinkClock(EPS, KEEP)
    number, sent = link.probe(1000)
    assert link.on_reply("site#1", number, sent, 500_010, 500_011, 1031)     # 31 ms there and back, 1 at the arbiter
    assert link.usable("site#1", 1031)
    left, bound = link.to_local("site#1", 500_011, 1031), link.bound("site#1", 1031)
    assert left - bound <= 1001 and 1031 <= left + bound                     # whenever in between the answer left
    assert link.to_timeline("site#1", left, 1031) == 500_011


def test_an_answer_that_was_long_in_the_making_measures_little():
    """Between the question and the answer the two clocks drift apart. An arbiter that stood for a day between its
    two readings answers with numbers that fit - and its clock may be seconds from where they put it."""
    link = LinkClock(EPS, KEEP)
    number, sent = link.probe(0)
    assert link.on_reply("site#1", number, sent, 0, 80_008_000, 80_008_000)
    assert not link.usable("site#1", 80_008_000) and link.to_local("site#1", 80_008_500, 80_008_000) is None


def test_the_bound_grows_by_what_the_slower_clock_cannot_see():
    """This clock 200 ppm slow, the other 200 ppm fast: after 1 000 000 s they are 400 s apart, and this clock has
    counted less than 1 000 000 s of it."""
    link = LinkClock(EPS, KEEP)
    number, sent = link.probe(0)
    assert link.on_reply("site#1", number, sent, 0, 0, 0)
    assert link.bound("site#1", 999_800_000) >= 400_000


def test_a_time_far_from_now_is_not_converted():
    """The measure is of the two clocks now. This clock 200 ppm slow and the other 200 ppm fast, both begun at 0:
    after 1000 s they read 999 800 and 1 000 200, and what this one read as 0 the other read as 0, not as 400."""
    link = LinkClock(EPS, KEEP)
    number, sent = link.probe(999_800)
    assert link.on_reply("site#1", number, sent, 1_000_200, 1_000_200, 999_800)
    assert link.to_timeline("site#1", 0, 999_800) is None and link.to_local("site#1", 400, 999_800) is None
    ahead = 999_800 + KEEP + 1                                       # (nor one as far ahead)
    assert link.to_timeline("site#1", ahead, 999_800) is None and link.to_local("site#1", ahead + 400, 999_800) is None
    there = link.to_timeline("site#1", 979_800, 999_800)             # 20 s ago: the other clock read 980 192 then
    assert abs(there - 980_192) <= link.bound("site#1", 999_800) <= EPS
    assert abs(link.to_local("site#1", 980_192, 999_800) - 979_800) <= link.bound("site#1", 999_800)


def test_the_answer_to_another_measures_question_is_not_this_ones():
    """A computer that starts again reads its clock from the beginning: its first question can carry the reading
    that the first question of its last start carried. It does not carry that one's number."""
    earlier, link = LinkClock(EPS, KEEP), LinkClock(EPS, KEEP)
    number, sent = earlier.probe(1100)
    mine, _ = link.probe(1100)
    assert mine != number
    assert not link.on_reply("site#1", number, sent, 500_000, 500_001, 1105)
    assert link.bound("site#1", 1105) is None


def test_an_arbiter_that_finds_nothing_takes_the_time_of_day_and_chance_below_it(monkeypatch):
    """Two arbiters that start in one second without a journal are not one epoch."""
    drawn = iter([5, 9])
    monkeypatch.setattr(time, "time", lambda: 1_800_000_000.7)
    monkeypatch.setattr(secrets, "randbits", lambda bits: next(drawn) % (1 << bits))
    assert [wall_epoch(), wall_epoch()] == [(1_800_000_000 << 31) | 5, (1_800_000_000 << 31) | 9]


def test_an_epoch_past_a_known_one_is_past_its_second_and_not_the_next_number(monkeypatch):
    """The time of day was set back, and a later epoch is known of. The number after it is what every arbiter in
    this place would come to: the next is taken past its second, with chance of its own."""
    monkeypatch.setattr(time, "time", lambda: 1_000.0)
    known = (1_800_000_000 << 31) | 77
    later = [wall_epoch(known) for _ in range(8)]
    assert all(e >> 31 == 1_800_000_001 for e in later) and len(set(later)) > 1
    monkeypatch.setattr(time, "time", lambda: 1_900_000_000.0)       # (a time of day that is past it: that one)
    assert wall_epoch(known) >> 31 == 1_900_000_000


def test_an_epoch_fits_the_wire_whatever_the_time_of_day(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1e15)                  # a clock that was never set
    assert wall_epoch() >> 31 == (1 << 32) - 1 and wall_epoch() < 1 << 63
    assert wall_epoch(wall_epoch(wall_epoch())) < 1 << 64            # ... and the epochs that follow it
    monkeypatch.setattr(time, "time", lambda: -5.0)
    assert wall_epoch() >> 31 == 1
