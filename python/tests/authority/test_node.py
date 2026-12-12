# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The nodes' own rules, message by message: what the arbiter grants of a request, what a gate gives back, and what
both do after the arbiter has lost its journal."""
from __future__ import annotations

import itertools
import secrets
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from cap_sdk.authority import kernel
from cap_sdk.authority.cells import Grid
from cap_sdk.authority.clock import wall_epoch
from cap_sdk.authority.journal import Journal
from cap_sdk.authority.node import ARB, ArbiterNode, Bound, GateNode, Lost, Out, Refused, Request, Setup

CFG = kernel.Config(eps=100, brake=3000, max_life=20000, register_wait=5000)
SETUP = Setup(("a", "b", "c"), Grid(0.0, 0.0, 1.0, 10, 1), CFG)      # ten cells in a row
A, B, C = range(3)
SETTLE = CFG.brake + 2 * CFG.eps                                      # after its start a gate takes no word of where
#                                                                      its machine stands for this long


class Clock:
    def __init__(self, t: int, line: str) -> None:
        self.t, self.line = t, line
        self.then: tuple[int, str] | None = None                     # what it is right after its next reading

    def ms(self) -> int:
        t = self.t
        if self.then is not None:
            (self.t, self.line), self.then = self.then, None
        return t

    def timeline(self) -> str:
        return self.line


class Disk(Journal):
    """A journal on a disk that can be made to refuse its next writes."""
    refuse = 0

    def _refused(self) -> None:
        if self.refuse > 0:
            self.refuse -= 1
            raise OSError("the disk takes nothing")

    def save(self, timeline, state) -> None:
        self._refused()
        super().save(timeline, state)

    def append(self, record) -> None:
        self._refused()
        super().append(record)


class Site:
    """An arbiter and three gates with clocks that are moved by hand, and a network that delivers at once - or,
    for the kinds of message named in `lose`, not at all. `disk`: where each keeps its journal (None: nothing is
    kept)."""

    def __init__(self, disk: Path | None = None) -> None:
        self.disk = disk
        self.clocks = [Clock(5_000_000, "site#1")] + [Clock(1000 * (k + 1), f"{n}#1") for k, n in enumerate("abc")]
        self.arbiter = self.new_arbiter()
        self.gates = [self.new_gate(k) for k in range(3)]
        self.lose: set = set()
        self.sent: list = []

    def journal(self, name: str) -> Disk | None:
        return None if self.disk is None else Disk(self.disk / f"{name}.json")

    def new_arbiter(self, epoch: int | Callable[[int], int] | None = None) -> ArbiterNode:
        """An arbiter that starts with what is on its disk. Without that, its epoch is read off the time of day,
        as a site's is (here: its clock; `epoch`: a time of day that was set back to this number), and past the
        one that a gate knows of. Or `epoch` is where a site's arbiter takes it from."""
        if not callable(epoch):
            day = epoch
            epoch = lambda above: max(above + 1, self.clocks[0].t if day is None else day)      # noqa: E731
        return ArbiterNode(SETUP, self.journal("arbiter"), self.clocks[0], epoch=epoch)

    def new_gate(self, k: int) -> GateNode:
        return GateNode(SETUP, SETUP.machines[k], self.journal(SETUP.machines[k]), self.clocks[k + 1])

    def post(self, sender: int, outs: list) -> None:
        for out in outs:
            self.sent.append(out.msg)
            if type(out.msg) in self.lose:
                continue
            if out.to == ARB:
                self.post(ARB, self.arbiter.on_message(sender, out.line, out.msg))
            else:
                self.post(out.to, self.gates[out.to].on_message(out.line, out.msg))

    def pass_time(self, ms: int, step: int = 100) -> None:
        for _ in range(ms // step):
            for clock in self.clocks:
                clock.t += step
            self.post(ARB, self.arbiter.tick())
            for k, gate in enumerate(self.gates):
                self.post(k, gate.tick())

    def want(self, k: int, envelope, ahead=(), seen: tuple[int, str] | None = None) -> None:
        """The planner of machine k looks (now, unless it looked at `seen`) and tells its gate."""
        self.post(k, self.gates[k].want(envelope, ahead, seen=seen or self.gates[k].reading()))

    def open(self, standing: dict) -> None:
        """Every machine has come to rest and says where it stands, and the site's wait after its start passes."""
        self.pass_time(SETTLE)
        for k, cells in standing.items():
            self.want(k, cells)
        self.pass_time(CFG.max_life + 3 * CFG.eps + 1000)
        assert self.arbiter.status()["guard"] == "open"

    def bound(self, k: int) -> list:
        return self.arbiter.bound()[SETUP.machines[k]]


def test_the_way_ahead_is_granted_in_its_order_as_far_as_it_is_free():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.sent.clear()
    site.want(A, [0], [1, 2, 3, 4, 5, 6, 7])
    assert site.bound(A) == [0, 1, 2, 3, 4]                          # no cell beyond the one that b stands in
    refusal = next(m for m in site.sent if isinstance(m, Refused))
    assert refusal.blockers == {5: (B,)}
    assert not site.gates[A].missing([0, 1, 2, 3, 4]) and site.gates[A].missing([6, 7]) == {6, 7}
    why = site.gates[A].why([0, 1, 2, 3, 4, 5, 6, 7])
    assert why["lacking"] == 3 and why["in_the_way"] == {"b": 1}
    site.want(C, [9], [8, 7, 6, 5, 4])                               # (in the order of the way, not of the numbers)
    assert site.bound(C) == [6, 7, 8, 9]


def test_a_refusal_names_every_machine_on_the_way():
    site = Site()
    site.open({A: [0], B: [3], C: [5]})
    site.sent.clear()
    site.want(A, [0], [1, 2, 3, 4, 5, 6])
    refusal = next(m for m in site.sent if isinstance(m, Refused))
    assert refusal.blockers == {3: (B,), 5: (C,)} and site.bound(A) == [0, 1, 2]


def test_the_cells_of_the_envelope_are_granted_one_by_one():
    """Two machines whose envelopes overlap can each still be given the cells that are free: they can move apart."""
    site = Site()
    site.open({A: [2, 3], B: [0, 1], C: [9]})
    site.want(A, [1, 2, 3, 4])                                       # one cell of it is b's
    assert site.bound(A) == [2, 3, 4] and not site.gates[A].missing([2, 3, 4])


def test_what_lies_behind_is_given_back():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    site.want(A, [1, 2])                                             # it has moved on
    site.pass_time(GateNode.HOLD - 100)
    site.want(A, [1, 2])
    assert site.bound(A) == [0, 1, 2]                                # (not at once: it may turn back)
    site.pass_time(100)
    site.want(A, [1, 2])
    assert site.bound(A) == [1, 2]


def test_a_release_that_was_lost_is_made_again():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    site.lose = {kernel.Attest}
    site.want(A, [0])                                                # it needs the way no more
    site.pass_time(GateNode.HOLD)
    site.want(A, [0])
    assert site.bound(A) == [0, 1, 2]                                # the release did not arrive
    site.lose = set()
    site.pass_time(CFG.max_life)                                     # its grants end; the arbiter says what it keeps
    assert site.bound(A) == [0]


def test_after_a_lost_journal_no_number_of_the_earlier_epoch_is_said_again():
    """A machine that has left a cell and come back holds a number for it. A later arbiter that did not hear where
    the machine stands must not take that number for an attestation: the machine is in the cell."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1])
    site.want(A, [1])                                                # a leaves cell 0 ...
    site.pass_time(GateNode.HOLD)
    site.want(A, [1])
    assert site.gates[A].gate.said == {0: 1} and site.bound(A) == [1]
    site.want(A, [1], [0])
    site.want(A, [0])                                                # ... and stands in it again
    assert site.bound(A) == [0, 1] and not site.gates[A].missing([0])
    site.arbiter = site.new_arbiter()                                # the journal is lost
    site.lose = {kernel.Register, Bound}                             # and nobody's answer arrives
    site.pass_time(CFG.max_life + 3 * CFG.eps + CFG.register_wait + 1000)
    assert site.arbiter.status()["guard"] == "open" and site.bound(A) == list(range(10))     # presumed everywhere
    assert site.gates[A].gate.epoch == site.arbiter.status()["epoch"] and site.gates[A].gate.said == {}
    site.sent.clear()
    site.want(A, [0], [1])
    request = next(m for m in site.sent if isinstance(m, Request))
    assert request.said == {} and 0 in site.bound(A)                 # refused (b and c are presumed there), and bound


def test_a_machine_that_was_presumed_everywhere_says_where_it_is_not():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.arbiter = site.new_arbiter()
    site.lose = {kernel.Register}
    site.pass_time(CFG.max_life + 3 * CFG.eps + CFG.register_wait + 1000)
    site.lose = set()
    for k, cells in ((A, [0]), (B, [5]), (C, [9])):
        site.want(k, cells)
    site.pass_time(ArbiterNode.BOUND_EVERY + 1000)
    for k, cells in ((A, [0]), (B, [5]), (C, [9])):
        site.want(k, cells)
    assert [site.bound(k) for k in (A, B, C)] == [[0], [5], [9]]
    assert not site.gates[A].missing([0])


def test_a_gate_that_has_lost_what_it_kept_acts_on_nothing_until_a_new_epoch():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    epoch = site.arbiter.status()["epoch"]
    site.sent.clear()
    site.want(A, [0], [1])
    grant = next(m for m in site.sent if isinstance(m, kernel.Grant))
    site.gates[A] = site.new_gate(A)                                 # no journal: it starts without what it kept
    assert site.gates[A].missing([0]) == {0}
    site.lose = {Lost}
    site.pass_time(500)                                              # (it has measured the site's clock)
    site.post(A, site.gates[A].on_message("site#1", grant))          # what its predecessor was given, once more
    assert site.gates[A].gate.held == {} and site.gates[A].missing([0, 1]) == {0, 1}
    site.lose = set()
    site.pass_time(SETTLE)
    site.want(A, [0])
    assert site.arbiter.status()["epoch"] > epoch and site.arbiter.status()["guard"] != "open"
    site.pass_time(CFG.max_life + 3 * CFG.eps + 1000)
    site.want(A, [0])
    assert site.arbiter.status()["guard"] == "open" and not site.gates[A].missing([0])


def test_an_arbiter_whose_epoch_is_not_new_learns_it_from_a_gate_and_begins_a_later_one():
    """The epochs of a site must rise. An arbiter that starts with one that the gates have passed (its time of day
    was set back) would name grants as an earlier arbiter did: it takes a later one from the first gate it hears."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    before = site.arbiter.status()["epoch"]
    site.arbiter = site.new_arbiter(epoch=1)
    assert site.arbiter.status()["epoch"] == 1
    site.pass_time(1000)
    site.want(A, [0])
    assert site.arbiter.status()["epoch"] > before and site.arbiter.status()["guard"] != "open"
    site.pass_time(CFG.max_life + 3 * CFG.eps + 1000)
    site.want(A, [0])
    assert site.arbiter.status()["guard"] == "open" and not site.gates[A].missing([0])
    assert [site.bound(k) for k in (A, B, C)] == [[0], [5], [9]]


def test_what_the_drive_was_let_into_is_not_given_back():
    """The planner's word of where the machine is can be older than the drive's last command: the cells of that
    command are where the machine stands until the drive is let into something else."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    assert not site.gates[A].admit([0, 1, 2], 1000)                  # the drive moves on, into cells 1 and 2
    site.want(A, [0])                                                # the planner: as it was before that
    site.pass_time(GateNode.HOLD)
    site.want(A, [0])
    assert site.bound(A) == [0, 1, 2]
    assert not site.gates[A].admit([0])                              # at rest, in cell 0 after all
    site.want(A, [0])
    site.pass_time(GateNode.HOLD)
    site.want(A, [0])
    assert site.bound(A) == [0]


def test_the_door_is_closed_on_a_cell_before_it_is_given_back():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    node, asked = site.gates[A], []
    attest = node.gate.attest

    def at_that_moment(cells, occ):                                  # the drive asks while the gate gives back
        if cells:
            asked.append(node.admit([0, 1, 2]))
        return attest(cells, occ)

    node.gate.attest = at_that_moment
    site.want(A, [0])
    site.pass_time(GateNode.HOLD)
    site.want(A, [0])
    assert asked == [{1, 2}] and site.bound(A) == [0]


def test_a_register_names_what_the_drive_was_let_into():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    assert not site.gates[A].admit([0, 1], 1000)
    site.want(A, [0])                                                # the planner's word, older than the command
    site.arbiter = site.new_arbiter()
    site.sent.clear()
    site.pass_time(CFG.max_life + 3 * CFG.eps + 1000)
    registers = [m for m in site.sent if isinstance(m, kernel.Register) and m.machine == A]
    assert registers and all(m.cells == (0, 1) for m in registers)
    assert site.arbiter.status()["guard"] == "open" and site.bound(A) == [0, 1]
    assert site.gates[A].admit([0, 1]) == {0, 1}                     # (nothing of the earlier epoch is acted on)


def test_a_gate_renewed_before_its_planner_has_spoken_takes_the_epoch():
    site = Site()
    assert site.gates[A].born is not None and site.gates[A].gate.epoch == 0
    site.pass_time(2000)                                             # "I have lost what I kept" - and the answer
    assert site.gates[A].born is None and 0 < site.gates[A].gate.epoch <= site.arbiter.status()["epoch"]


def test_a_gate_that_starts_again_takes_no_word_of_where_its_machine_stands_before_it_has_come_to_rest(tmp_path):
    """What the drive was last let into is not on the disk. A gate that starts again finds its machine braking
    inside it: until the brake time has passed it says nothing of where the machine is, whatever its planner says."""
    site = Site(tmp_path)
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    assert not site.gates[A].admit([0, 1, 2], 1000)                  # the drive moves on, into cells 1 and 2
    site.gates[A] = site.new_gate(A)                                 # the gate's process stops, and starts
    assert site.gates[A].started == "with what it kept" and site.gates[A].born is None
    told = Bound(A, site.arbiter.status()["epoch"], (0, 1, 2))
    early = site.gates[A].reading()
    site.pass_time(SETTLE - 100)
    site.sent = [m for m in site.sent if not isinstance(m, Bound)][:0]
    site.want(A, [0], [3])                                           # the planner: as before the drive moved
    site.post(A, site.gates[A].on_message("site#1", told))
    assert not site.sent and site.bound(A) == [0, 1, 2] and site.gates[A].why([0])["settling"]
    site.pass_time(100)
    site.sent.clear()
    site.want(A, [0], [3], seen=early)                               # what it saw before the wait, told after it
    site.post(A, site.gates[A].on_message("site#1", told))
    assert not site.sent and site.bound(A) == [0, 1, 2] and not site.gates[A].why([0])["settling"]
    site.want(A, [0], [3], seen=(early[0] + 10 * SETTLE, early[1]))  # (nor a reading that its clock has not come to)
    site.post(A, site.gates[A].on_message("site#1", told))
    assert not site.sent and site.bound(A) == [0, 1, 2]
    site.want(A, [1, 2])                                             # at rest: where the machine is
    site.post(A, site.gates[A].on_message("site#1", told))
    assert site.bound(A) == [1, 2]


def test_a_machine_that_stands_in_no_cell_is_kept_as_heard(tmp_path):
    """A machine off the site's cells registers none. That it was heard is in the journal all the same: the site
    opened on it, and what was then granted must be found bound again."""
    site = Site(tmp_path)
    site.open({A: [0], B: [5], C: []})
    site.want(A, [0], [1, 2])
    assert site.bound(A) == [0, 1, 2] and site.bound(C) == []
    site.arbiter = site.new_arbiter()                                # its process stops, and starts
    assert site.arbiter.started == "with its journal"
    assert site.arbiter.status()["guard"] == "open" and site.bound(A) == [0, 1, 2]


def test_what_the_arbiter_could_not_write_it_has_not_done(tmp_path):
    site = Site(tmp_path)
    site.open({A: [0], B: [5], C: [9]})
    issued = site.arbiter.arb.issued
    site.arbiter.journal.refuse = 2
    with pytest.raises(OSError):
        site.want(A, [0], [1])                                       # bound in memory; no grant has left
    with pytest.raises(OSError):
        site.bound(A)                                                # (it cannot write yet: it says nothing)
    assert not site.arbiter.status()["kept"]
    assert site.bound(A) == [0]                                      # the next thing it does or says: from its journal
    assert site.arbiter.status()["kept"]
    assert site.arbiter.started == "with its journal" and site.arbiter.arb.issued == issued
    site.pass_time(GateNode.ASK_EVERY)
    site.want(A, [0], [1])
    assert site.bound(A) == [0, 1] and not site.gates[A].missing([0, 1])


def test_an_arbiter_that_cannot_take_up_its_journal_begins_an_epoch_past_the_one_it_was_in(tmp_path):
    """After a write that failed the journal is gone as well, and the time of day was set back: the epoch that
    this process was in is known to it all the same."""
    site = Site(tmp_path)
    day = [site.clocks[0].t]
    site.arbiter = site.new_arbiter(lambda above: max(above + 1, day[0]))
    site.open({A: [0], B: [5], C: [9]})
    epoch = site.arbiter.status()["epoch"]
    site.arbiter.journal.refuse = 1
    with pytest.raises(OSError):
        site.want(A, [0], [1])
    (tmp_path / "arbiter.json").unlink()
    day[0] = 1
    site.pass_time(100)
    assert site.arbiter.started == "without a journal" and site.arbiter.status()["epoch"] > epoch


def test_what_the_arbiter_heard_and_told_is_timed_anew_when_it_takes_up_its_journal_on_another_clock(tmp_path):
    site = Site(tmp_path)
    site.open({A: [0], B: [5], C: [9]})
    site.pass_time(ArbiterNode.BOUND_EVERY)
    site.arbiter.journal.refuse = 1
    with pytest.raises(OSError):
        site.want(A, [0], [1])
    site.clocks[0].line, site.clocks[0].t = "site#2", 7              # ... and the site's computer was suspended
    site.arbiter.tick()
    assert site.arbiter.started == "with its journal, on another clock"
    assert all(v["silent"] for v in site.arbiter.status()["machines"].values())      # (nobody, on this clock)
    site.sent.clear()
    site.pass_time(ArbiterNode.BOUND_EVERY + 1000)
    assert any(isinstance(m, Bound) for m in site.sent)
    assert not any(v["silent"] for v in site.arbiter.status()["machines"].values())


def test_a_gate_says_no_number_that_is_not_on_its_disk(tmp_path):
    """An attestation's number is the attestation, in whatever message it is said. One that the gate could not
    write is said in none: after a stop the gate would count from the number before it, and take what the arbiter
    issued before it acted on this one."""
    site = Site(tmp_path)
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    site.want(A, [0])                                                # it needs the way no more
    site.pass_time(GateNode.HOLD)
    site.sent.clear()
    gate = site.gates[A]
    gate.journal.refuse = 2
    with pytest.raises(OSError):
        site.want(A, [0])                                            # cells 1 and 2 given back: not written
    assert gate.gate.said == {1: 1, 2: 1} and not gate.status()["kept"]
    with pytest.raises(OSError):
        site.want(A, [0], [1, 2])                                    # ... nor now: nothing is asked with them
    assert not site.sent and site.bound(A) == [0, 1, 2]
    site.pass_time(GateNode.ASK_EVERY)
    site.want(A, [0], [1, 2])
    request = next(m for m in site.sent if isinstance(m, Request))
    assert request.said == {1: 1, 2: 1}
    assert Journal(tmp_path / "a.json").load()["state"]["gate"]["said"] == [[1, 1], [2, 1]]
    assert not gate.missing([0, 1, 2]) and gate.status()["kept"]


def test_a_start_of_a_gate_that_was_answered_is_not_answered_with_another_epoch(tmp_path):
    site = Site(tmp_path)
    site.open({A: [0], B: [5], C: [9]})
    (tmp_path / "a.json").unlink()
    site.gates[A] = site.new_gate(A)                                 # it starts without what it kept ...
    first = site.gates[A].born
    site.pass_time(1000)
    (tmp_path / "a.json").unlink()
    site.gates[A] = site.new_gate(A)                                 # ... and once more
    site.pass_time(1000)
    epoch = site.arbiter.status()["epoch"]
    assert first is not None and site.gates[A].born is None and site.gates[A].gate.epoch == epoch
    for _ in range(2):                                               # (found again in its lines, then in its state)
        site.arbiter = site.new_arbiter()                            # its process stops, and starts
        assert site.arbiter.started == "with its journal"
        site.post(A, [Out(ARB, "", Lost(A, first))])                 # a copy of the first start's word, late
        assert site.arbiter.status()["epoch"] == epoch


def test_the_door_is_asked_for_no_time_before_now():
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0])
    assert not site.gates[A].missing([0])
    site.clocks[1].t += CFG.max_life                                 # its authority has ended, by its own clock
    assert site.gates[A].missing([0]) == {0} and site.gates[A].admit([0], -CFG.max_life) == {0}


def test_no_command_is_let_through_that_takes_longer_than_the_brake_time_to_come_to_rest_from():
    """A gate that stops leaves a command in force until the drive's next question. Whoever takes up after it counts
    on the machine being at rest within the brake time of that."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1])
    assert not site.gates[A].admit([0, 1], CFG.brake)
    assert site.gates[A].admit([0, 1], CFG.brake + 1) == {0, 1}


def test_on_another_clock_every_wait_begins_again():
    """A wait is a difference of two readings of one clock. On a clock that reads less than the one before it,
    neither the gate nor the arbiter may wait for the old reading to come again."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0])
    site.clocks[1].line, site.clocks[1].t = "a#2", 7                 # the machine's computer was suspended
    site.pass_time(100 + SETTLE)                                     # (seen at the gate's next beat)
    site.sent.clear()
    site.want(A, [0])
    assert any(isinstance(m, Request) for m in site.sent) and not site.gates[A].missing([0])
    site.clocks[0].line, site.clocks[0].t = "site#2", 7              # ... and the site's
    site.sent.clear()
    late = 7 + CFG.max_life + 2 * CFG.eps                            # what was issued before: bound for as long as
    assert site.arbiter.horizon("a", 0) == late + CFG.brake + CFG.eps    # it can have been valid, as this clock reads
    site.pass_time(ArbiterNode.BOUND_EVERY + 1000)
    assert any(isinstance(m, Bound) for m in site.sent)
    site.pass_time(CFG.max_life)
    site.want(A, [0])
    site.pass_time(GateNode.ASK_EVERY)
    site.want(A, [0])
    assert not site.gates[A].missing([0])


def test_on_another_clock_a_gate_says_nothing_of_where_its_machine_stands_before_it_is_told_again():
    """What the planner saw before the computer was suspended is not where the machine stands after it."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2])
    assert site.bound(A) == [0, 1, 2]

    def told() -> None:
        site.post(A, site.gates[A].on_message("site#1", Bound(A, site.arbiter.status()["epoch"], (0, 1, 2))))

    early = site.gates[A].reading()
    site.clocks[1].line, site.clocks[1].t = "a#2", 7
    site.sent.clear()
    told()
    assert not site.sent and site.bound(A) == [0, 1, 2]
    site.pass_time(SETTLE - 100)
    site.sent.clear()
    site.want(A, [0])                                                # (nor what it sees before the wait is over)
    told()
    assert not site.sent and site.bound(A) == [0, 1, 2]
    site.pass_time(early[0])                                         # this clock comes to read what the other did
    site.sent.clear()
    site.want(A, [0], seen=early)                                    # (nor what it saw on the other clock)
    told()
    assert not site.sent and site.bound(A) == [0, 1, 2]
    site.want(A, [0])                                                # the planner looks again: there
    told()
    assert site.bound(A) == [0]


def test_a_reading_is_on_the_timeline_that_it_is_named_with():
    """The computer is suspended between a reading of its clock and the name of the timeline: the reading is not one
    of the timeline that is then named, and no wait is counted from it."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    gate = site.gates[A]
    seen = gate.reading()
    site.clocks[1].then = (9_000_000, "a#2")
    site.post(A, gate.want([0], seen=seen))
    assert gate.why([0])["settling"]
    site.clocks[1].t += SETTLE
    assert not gate.why([0])["settling"]
    site.clocks[1].then = (5, "a#3")
    assert gate.reading() == (5, "a#3")


def test_a_recorder_is_no_caller_of_the_node():
    """It is told of a step in the middle of it. What it would do to the node then, it is refused."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    refused = []

    def recorder(node, call):
        def told(record):
            with pytest.raises(RuntimeError):
                call()
            refused.append(node)
        return told

    arbiter, gate = site.arbiter, site.gates[A]
    arbiter.record = recorder(arbiter, arbiter.tick)
    gate.record = recorder(gate, lambda: gate.want([0], seen=gate.reading()))
    site.want(A, [0], [1])
    assert arbiter in refused and gate in refused
    assert site.bound(A) == [0, 1] and not gate.missing([0, 1])


def test_every_epoch_is_taken_from_the_time_of_day_and_chance_past_the_one_before(monkeypatch):
    """Also the one that is begun for a gate that lost what it kept: no epoch is the number after another."""
    monkeypatch.setattr(time, "time", lambda: 1_800_000_000)
    site = Site()
    site.arbiter = site.new_arbiter(wall_epoch)
    site.open({A: [0], B: [5], C: [9]})
    first = site.arbiter.status()["epoch"]
    site.gates[C] = site.new_gate(C)
    site.pass_time(1000)
    epoch = site.arbiter.status()["epoch"]
    assert epoch >> 31 == (first >> 31) + 1 and site.gates[C].gate.epoch == epoch


def test_two_arbiters_that_find_nothing_do_not_come_to_one_epoch_by_one_message(monkeypatch):
    """An arbiter that finds no journal, with a time of day that was set back, hears of an earlier epoch from a
    message that was long on its way, and takes one past it. So does the next arbiter that finds no journal, from
    the same message. If both took the number after it, what a gate said to the first would be taken by the
    second for said to it."""
    day, drawn, chance = [1_800_000_000], itertools.count(1), secrets.randbits
    monkeypatch.setattr(time, "time", lambda: day[0])
    monkeypatch.setattr(secrets, "randbits", lambda bits: next(drawn) if bits == 31 else chance(bits))
    site = Site()
    site.arbiter = site.new_arbiter(wall_epoch)
    site.open({A: [0], B: [5], C: [9]})
    first = site.arbiter.status()["epoch"]
    site.sent.clear()
    site.want(A, [0], [1])
    early = next(m for m in site.sent if isinstance(m, Request))
    assert (early.machine, early.epoch) == (A, first)
    day[0] -= 100_000_000                                            # no journal, and the time of day set back
    site.arbiter = site.new_arbiter(wall_epoch)
    assert site.arbiter.status()["epoch"] < first
    site.arbiter.on_message(A, "", early)                            # the message that was long on its way
    second = site.arbiter.status()["epoch"]
    assert second > first + 1
    site.sent.clear()
    site.pass_time(CFG.max_life + 3 * CFG.eps + 1000)
    said = [m for m in site.sent if isinstance(m, kernel.Register) and m.epoch == second]
    assert site.arbiter.status()["guard"] == "open" and {m.machine: m.cells for m in said} == {A: (0,), B: (5,), C: (9,)}
    site.want(A, [0], [1])
    site.want(A, [1])                                                # a moves on, into cell 1
    site.pass_time(GateNode.HOLD)
    site.want(A, [1])
    assert site.bound(A) == [1]
    site.arbiter = site.new_arbiter(wall_epoch)                      # once more no journal
    site.arbiter.on_message(A, "", early)                            # ... and the same message, once more
    assert site.arbiter.status()["epoch"] not in (first + 1, second)
    site.lose = {kernel.Register}
    site.pass_time(CFG.max_life + 3 * CFG.eps + 1000)                # every gate is asked where its machine stands
    assert site.arbiter.status()["guard"] == "waitRegister"
    for m in said:                                                   # ... and what they said to the earlier one arrives
        site.arbiter.on_message(m.machine, "", m)
    site.pass_time(CFG.register_wait)
    assert site.arbiter.status()["guard"] == "open" and 1 in site.bound(A)


def test_a_sight_is_told_with_the_reading_it_was_taken_after():
    """A sight from before the computer was suspended is not one of this clock, whatever number it carries; nor
    is one from longer ago than a time can be told for."""
    site = Site()
    site.open({A: [0], B: [5], C: [9]})
    site.want(A, [0], [1, 2, 3, 4, 5])                               # refused for b's sake in cell 5
    gate = site.gates[A]
    seen = gate.reading()
    site.pass_time(2000)
    (out,) = gate.sight("b", [5], seen)
    then = site.clocks[0].t - 2000                                   # what the site's clock read at that reading
    assert isinstance(out.msg, kernel.Witness) and abs(out.msg.since - then) <= CFG.eps
    site.pass_time(CFG.max_life + 2 * CFG.eps - 2000 + 100)
    site.want(A, [0], [1, 2, 3, 4, 5])
    assert gate.sight("b", [5], seen) == []                          # too long ago
    seen = gate.reading()
    site.clocks[1].line = "a#2"
    site.pass_time(SETTLE + 2000)
    site.want(A, [0], [1, 2, 3, 4, 5])
    assert gate.sight("b", [5], seen) == [] and gate.sight("b", [5], gate.reading()) != []
    early = site.arbiter.reading()                                   # the site's own sensor, the same
    site.clocks[0].line, site.clocks[0].t = "site#2", 7
    site.arbiter.tick()
    site.clocks[0].t = early[0] + 60_000                             # (this clock comes to read what the other did)
    assert site.arbiter.sight("b", [5], early) == []
    assert site.arbiter.sight("b", [5], (early[0], "site#2")) == [5]
