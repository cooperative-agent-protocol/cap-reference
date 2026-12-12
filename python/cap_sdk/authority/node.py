# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The arbiter and the gate as running processes (RFC-0004): the kernel with a clock, a journal and a policy.

`kernel` decides; nothing here can widen what it allows. This module gives it what a process has:

  a clock      each process reads a clock of its own that only runs (`clock.LocalClock`). Times on the wire are the
               arbiter's; a gate converts each one with its own measure of the difference (`clock.LinkClock`) and
               drops the message when it cannot within `eps`.
  a journal    the arbiter writes what it was given before anything it then sends leaves (`journal.Journal`); a
               gate writes what it keeps before the attestation it records does. A node that could not write
               says nothing more until it has: the arbiter is then what its journal says, the gate writes again.
  a policy     who asks for what, and when. A gate asks for the cells that its machine's stopping envelope touches
               and for its way ahead, asks again before they end, and gives back what lies behind. The arbiter
               grants the cells of the envelope that nobody is in the way of, and the way ahead in its order as
               far as it is free - so that a machine that waits holds no more than it can drive into - and says
               who is in the way of the rest.

  a door      the drive asks its gate before every command (`GateNode.admit`) and is never kept waiting by the
               journal or by a message. Where the machine stands is what the planner last said of its stopping
               envelope together with what the drive was last let into. Before the gate says where its machine is
               not (an attestation) or where it is (a register), it closes the door on what it gives up and reads
               where the machine stands, as one step for the drive: a command let through before that step is in
               what the gate says, and one asked for after it is refused.

`ArbiterNode` and `GateNode` do no I/O besides the journal: they are given messages and return the messages to send
(`Out`). `codec` puts those on the wire. Both may be called from several threads; `admit` is the drive's alone.
A gate's planner calls `want` and `tick` at every beat for as long as the machine is on the site: what was lost on
the way is asked for again by the next call, not by a timer of the gate's own. A recorder (`record`) is told of
each step in the middle of it, and is no caller of the node: a call from it that would begin another step is
refused.

Whoever observes for a node - a planner its machine's pose, a sensor another machine's absence - reads the node's
clock before it looks (`reading`) and hands that reading back with what it saw. The node cannot know otherwise how
old an observation is by the time it is told of it, nor whether its computer was suspended in between.

A gate that starts with what it kept. The numbers of its attestations are on its disk; where its machine stands is
not. A gate that stops leaves its drive without an answer, and a drive without an answer brakes; no command is let
through that takes longer than the brake time to come to rest from (`missing`). So within the brake time of the
gate's start (on a clock that nothing was timed by, the same) the machine is at rest unless this gate has let its
drive into something since, and only what the planner has seen after that is taken for where it stands. Until then
the gate asks for nothing and says nothing of it.

A gate that starts without what it kept. Its predecessor's attestations may still be on their way, and the grants
it was given may still be valid; the new gate knows neither. So it acts on nothing and says so (`Lost`), the arbiter
begins a new epoch for it exactly as after losing its own journal (the site is closed until every earlier grant has
ended, then every gate is asked where its machine stands), and the gate enters that epoch: it takes nothing of an
earlier one. The first start of a site is this case for every gate at once.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from cap_sdk.authority import kernel
from cap_sdk.authority.cells import Grid
from cap_sdk.authority.clock import LinkClock, LocalClock, wall_epoch
from cap_sdk.authority.journal import NoJournal

ARB = kernel.ARB
NEVER = -(1 << 62)


# ---- the site's configuration: what every process must have alike ----------------------------------------------
@dataclass(frozen=True)
class Setup:
    machines: tuple[str, ...]          # the roster: every machine that can be on the site, and no other
    grid: Grid
    cfg: kernel.Config                 # in milliseconds

    def __post_init__(self) -> None:
        if not self.machines or len(set(self.machines)) != len(self.machines) or "" in self.machines:
            raise ValueError(f"not a roster: {self.machines}")
        object.__setattr__(self, "machines", tuple(sorted(self.machines)))
        c = self.cfg
        if not (c.eps > 0 and c.brake > 0 and c.max_life > 4 * c.eps and c.register_wait > 0):
            raise ValueError(f"not the kernel's times: {c}")

    def fingerprint(self) -> str:
        text = json.dumps([list(self.machines), self.grid.spec(), dataclasses.astuple(self.cfg)], separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def index(self, machine_id: str) -> int | None:
        try:
            return self.machines.index(machine_id)
        except ValueError:
            return None

    def name(self, index: int) -> str:
        """A machine's id; the arbiter's is the empty string."""
        return "" if index == ARB else self.machines[index]


# ---- what travels besides the kernel's messages ----------------------------------------------------------------
@dataclass
class Request:
    """A planner's wish, through its gate: the `cells` its machine's stopping envelope touches, and `ahead`, the
    cells of the way it means to go, nearest first. `said`: for the cells asked for, the numbers of the gate's
    attestations in `epoch` - the attestations themselves, said again: one that was lost would otherwise leave
    every later grant for its cell stale."""
    machine: int
    number: int
    cells: tuple
    life: int
    ahead: tuple = ()
    to: int = ARB
    epoch: int = 0
    said: dict = dataclasses.field(default_factory=dict)


@dataclass
class Refused:
    """Why the arbiter did not grant: per cell, the machines in the way. It takes nothing away and gives nothing;
    it is for the planner, and for a sensor that may show one of those machines gone."""
    to: int
    number: int
    why: str
    blockers: dict


@dataclass
class Bound:
    """The cells the arbiter has this machine bound in. What the gate holds no grant for and its machine does not
    stand in, it gives back: a release that was lost is thereby made again, and a machine that the arbiter had to
    presume everywhere says where it is not."""
    to: int
    epoch: int
    cells: tuple


@dataclass
class Probe:
    machine: int
    number: int
    sent: int                 # the gate's clock
    to: int = ARB


@dataclass
class Reply:
    to: int
    number: int
    sent: int
    received: int             # the arbiter's clock
    replied: int


@dataclass
class Lost:
    machine: int
    nonce: int
    to: int = ARB


@dataclass
class Renewed:
    to: int
    nonce: int
    epoch: int


@dataclass
class Out:
    """One message to send: to a machine of the roster (its index) or to the arbiter, with the timeline that its
    times are read off."""
    to: int
    line: str
    msg: Any


Record = Callable[[dict], None]


def _pairs(d: dict) -> list:
    return sorted([k, v] for k, v in d.items())


def _reading(clock: Any) -> tuple[int, str]:
    """A reading of the clock, and the timeline it is on for certain: the one named before it and after it."""
    line = clock.timeline()
    while True:
        now, after = clock.ms(), clock.timeline()
        if after == line:
            return now, line
        line = after


class _Node:
    """What the arbiter and the gate are alike in: how a step begins, and who is told of it."""
    name = ""                  # in what the recorder is told: a machine's id; the arbiter's is the empty string
    record: Record | None
    clock: Any
    _line: str
    _at = 0                    # the reading that the step now taken began with
    _telling = False

    def reading(self) -> tuple[int, str]:
        """The node's clock now, and the timeline that the reading is on: what an observer reads before it looks."""
        return _reading(self.clock)

    def _mend(self) -> None:
        pass

    def _on_line(self, line: str, now: int) -> None:
        pass

    def _now(self) -> int:
        """This clock's reading, at the start of every step of the node (what it is given, what it is asked to
        do, and what it is asked of its table). What it could not write is seen to first (`_mend`). A clock that is
        no longer the one the node's times were read off (the computer was suspended) is another clock
        (`_on_line`)."""
        if self._telling:
            raise RuntimeError("a node's recorder is told in the middle of a step: it may not begin another")
        self._mend()
        self._at, line = _reading(self.clock)
        if line != self._line:
            self._on_line(line, self._at)
            self._say("another clock", [], line=line)
        return self._at

    def _say(self, what: str, claims: list, **more: Any) -> None:
        if self.record is not None:
            self._telling = True
            try:
                self.record({"who": self.name, "t": self._at, "line": self._line, "what": what,
                             "claims": [[name, list(params)] for name, params, _ in claims], **more})
            finally:
                self._telling = False


# ---- the arbiter -----------------------------------------------------------------------------------------------
class ArbiterNode(_Node):
    BOUND_EVERY = 5000         # ms: each gate is told what the arbiter has it bound in
    BOUND_BATCH = 2048         # at most this many cells in one Bound frame, so an impaired link is never choked
    SILENT = 3000              # ms without a word: the machine may be gone (said in `status`)
    STARTS_KEPT = 8            # of each gate, the starts that are remembered as answered
    COMPACT_LINES, COMPACT_BYTES = 2000, 4_000_000

    def __init__(self, setup: Setup, journal: Any = None, clock: Any = None, record: Record | None = None,
                 epoch: Callable[[int], int] = wall_epoch) -> None:
        self.setup, self.cfg = setup, setup.cfg
        self.journal = journal if journal is not None else NoJournal()
        self.clock = clock if clock is not None else LocalClock()
        self.record = record
        self._epoch = epoch
        self.lock = threading.RLock()
        self.renewed: dict[int, list] = {}        # machine -> the nonces of its gate's starts an epoch was begun for
        self._torn = False                        # a write failed: memory may not be what is kept
        self.refusals = 0
        with self.lock:
            self._start()

    # ---- start: with the journal, with it on another clock, or without it ---------------------------------------
    def _roster(self) -> tuple[range, range]:
        return range(len(self.setup.machines)), range(self.setup.grid.size)

    def _start(self, after: int = 0) -> None:
        """The arbiter as its journal says. `after`: an epoch that this process has already been in."""
        now, line = _reading(self.clock)
        self._at = now
        doc = self.journal.load()
        state = (doc or {}).get("state") or {}
        if doc is None or state.get("setup") != self.setup.fingerprint():
            # nothing of before, or of a site laid out otherwise: every earlier grant may still be valid. An epoch
            # that none was, later than all that is known of
            after = max(after, int(state.get("arbiter", {}).get("epoch", 0)))
            self.arb = kernel.Arbiter.lost(self.cfg, *self._roster(), now, self._epoch(after))
            self.started = "without a journal"
        else:
            snap = state["arbiter"]
            self.arb = kernel.Arbiter.restored(self.cfg, *self._roster(), snap)
            self.renewed = {int(m): list(nonces) for m, nonces in state.get("renewed", [])}
            for rec in doc.get("lines", []):
                self._apply(rec)
            if doc.get("timeline") == line:
                self.started = "with its journal"
            else:                                                # its times mean nothing on this clock
                self.arb = kernel.Arbiter.restored(self.cfg, *self._roster(), self.arb.snapshot(), now)
                self.started = "with its journal, on another clock"
        self._line = line
        self.heard: dict[int, int] = {}           # machine -> when it last said anything
        self._told: dict[int, int] = {}           # machine -> when it was last told what it is bound in
        self._bound_at: dict[int, int] = {}       # machine -> cursor into its bound cells when sent in batches
        self._save()
        self._say("start", [], how=self.started, epoch=self.arb.epoch, guard=self.arb.guard)

    def _save(self) -> None:
        self._torn = True                                        # ... until it is written
        self.journal.save(self._line, {"setup": self.setup.fingerprint(), "arbiter": self.arb.snapshot(),
                                       "renewed": _pairs(self.renewed)})
        self._torn = False

    def _mend(self) -> None:
        """After a write that failed, the arbiter is first what its journal says: what could not be written was
        not done."""
        if self._torn:
            self._start(self.arb.epoch)

    def _on_line(self, line: str, now: int) -> None:
        """On another clock every kept time is replaced by the latest it can have been."""
        self.arb = kernel.Arbiter.restored(self.cfg, *self._roster(), self.arb.snapshot(), now)
        self._line, self.heard, self._told = line, {}, {}
        self._bound_at = {}
        self._save()

    # ---- one thing done to the kernel: done, written, and only then answered -------------------------------------
    def _apply(self, rec: list) -> tuple:
        """Do what a line of the journal says. Returns the kernel's (messages, claims[, more])."""
        arb, what = self.arb, rec[0]
        if what == "request":
            _, m, cells, life, now = rec
            return arb.request(m, cells, life, now)
        if what == "join":
            _, a, b, cells = rec
            return arb.join(a, b, cells)
        if what == "part":
            _, a, b, cells = rec
            return arb.part(a, b, cells)
        if what == "attest":
            _, m, epoch, said = rec
            return arb.on_attest(kernel.Attest(ARB, m, epoch, {c: n for c, n in said}))
        if what == "witness":
            _, k, cells, since, now = rec
            return arb.on_witness(kernel.Witness(ARB, k, tuple(cells), since), now)
        if what == "register":
            _, m, epoch, cells = rec
            return arb.on_register(kernel.Register(ARB, m, epoch, tuple(cells)))
        if what == "tick":
            return arb.tick(rec[1])
        if what == "restart":
            _, now, epoch = rec
            return arb.restart(now, epoch)
        if what == "renewed":
            _, m, nonce = rec
            self.renewed[m] = [*self.renewed.get(m, ())[1 - self.STARTS_KEPT:], nonce]
            return [], [("Renewed", (m,), False)]
        raise ValueError(f"not a line of the arbiter's journal: {rec!r}")

    def _do(self, rec: list) -> tuple:
        heard = len(self.arb.heard)
        res = self._apply(rec)
        # It changed something or says something: kept first. (Whatever the kernel changes it claims or sends,
        # but for a machine that it has heard stands in no cell.)
        if res[0] or res[1] or len(self.arb.heard) != heard:
            self._torn = True
            self.journal.append(rec)
            self._torn = False
            self._say(rec[0], res[1], sent=[type(m).__name__ for m in res[0]])
        return res

    def _outs(self, msgs: list) -> list[Out]:
        return [Out(m.to, self._line, m) for m in msgs]

    # ---- what the gates say ----------------------------------------------------------------------------------------
    def on_message(self, sender: int, line: str, msg: Any) -> list[Out]:
        """A message that machine `sender`'s gate sent (the caller knows the sender from the connection, not from
        the message). Returns what to send; nothing of it may leave before this returns."""
        machines = range(len(self.setup.machines))
        if sender not in machines:
            return []
        with self.lock:
            now = self._now()
            self.heard[sender] = now
            if isinstance(msg, Probe):                           # (answered at once: one reading of this clock)
                return [Out(sender, self._line, Reply(sender, msg.number, msg.sent, now, now))]
            if isinstance(msg, Lost):
                return self._lost(sender, msg, now)
            if isinstance(msg, kernel.Witness):                  # a gate's sight of another machine, on this clock
                if line != self._line or msg.machine == sender or msg.machine not in machines:
                    return []
                return self._outs(self._do(["witness", msg.machine, sorted(set(msg.cells)), msg.since, now])[0])
            if not isinstance(msg, Request | kernel.Attest | kernel.Register) or msg.machine != sender:
                return []                                        # a gate speaks for its own machine only
            if msg.epoch > self.arb.epoch:
                # a gate knows of an arbiter later than this one: this one's number is not new (it found no
                # journal and the time of day was behind). One past that arbiter's, and the wait again.
                return self._outs(self._do(["restart", now, self._epoch(msg.epoch)])[0])
            if isinstance(msg, Request):
                return self._request(sender, msg, now)
            if isinstance(msg, kernel.Attest):
                return self._outs(self._do(["attest", sender, msg.epoch, _pairs(msg.said)])[0])
            return self._outs(self._do(["register", sender, msg.epoch, sorted(set(msg.cells))])[0])

    def _lost(self, m: int, msg: Lost, now: int) -> list[Out]:
        if msg.machine != m:
            return []
        if msg.nonce not in self.renewed.get(m, ()):             # a start of that gate not yet answered: a new epoch
            self._do(["restart", now, self._epoch(self.arb.epoch)])
            self._do(["renewed", m, msg.nonce])
        return [Out(m, self._line, Renewed(m, msg.nonce, self.arb.epoch))]

    def _request(self, m: int, req: Request, now: int) -> list[Out]:
        arb = self.arb
        if req.said and req.epoch == arb.epoch:                  # attestations that may not have arrived: they do now
            self._do(["attest", m, req.epoch, _pairs(req.said)])
        if arb.guard != "open":
            self.refusals += 1
            return [Out(m, self._line, Refused(m, req.number, "the site is closed until every machine has been "
                                                               "accounted for", {}))]
        free, blockers, open_way = [], {}, True
        for c in dict.fromkeys(c for c in req.cells if c in arb.cells):
            in_the_way = tuple(arb.in_the_way(m, c))
            if in_the_way:
                blockers[c] = in_the_way
            else:
                free.append(c)
        for c in dict.fromkeys(c for c in req.ahead if c in arb.cells):
            in_the_way = tuple(arb.in_the_way(m, c))
            if in_the_way:                                       # the way ahead: no further than it is free
                blockers[c] = in_the_way
                open_way = False
            elif open_way:
                free.append(c)
        out: list[Out] = []
        if free:
            out += self._outs(self._do(["request", m, free, req.life, now])[0])
        if blockers:
            self.refusals += 1
            out.append(Out(m, self._line, Refused(m, req.number, "bound to another machine", blockers)))
        return out

    # ---- the site's own part -----------------------------------------------------------------------------------------
    def tick(self) -> list[Out]:
        """Time passes: the waits after a restart, and every few seconds each gate is told what it is bound in."""
        with self.lock:
            now = self._now()
            out = self._outs(self._do(["tick", now])[0])
            if self.arb.guard == "open":
                due = [k for k in self.arb.machines if now - self._told.get(k, NEVER) >= self.BOUND_EVERY]
                if due:
                    cells: dict[int, list] = {k: [] for k in due}
                    for (m, c) in self.arb.bound:
                        if m in cells:
                            cells[m].append(c)
                    for k in due:
                        self._told[k] = now
                        if cells[k]:
                            ordered = sorted(cells[k])
                            if len(ordered) > self.BOUND_BATCH:
                                cur = self._bound_at.get(k, 0) % len(ordered)
                                batch = (ordered[cur:cur + self.BOUND_BATCH]
                                         + ordered[:max(0, cur + self.BOUND_BATCH - len(ordered))])
                                self._bound_at[k] = (cur + self.BOUND_BATCH) % len(ordered)
                                ordered = batch
                            else:
                                self._bound_at.pop(k, None)
                            out.append(Out(k, self._line, Bound(k, self.arb.epoch, tuple(ordered))))
            if self.journal.lines > self.COMPACT_LINES or self.journal.bytes > self.COMPACT_BYTES:
                self._save()
            return out

    def join(self, a: str, b: str, cells: Iterable[int]) -> None:
        """Two machines that work on one another in these cells (a loader and the carrier it loads)."""
        with self.lock:
            self._now()
            ia, ib = self.setup.index(a), self.setup.index(b)
            if ia is not None and ib is not None and ia != ib:
                self._do(["join", ia, ib, sorted(set(cells))])

    def part(self, a: str, b: str, cells: Iterable[int]) -> list[int]:
        """... no longer. Returns the cells in which they stay joined for now (both are still bound there, or the
        site is closed): ask again."""
        with self.lock:
            self._now()
            ia, ib = self.setup.index(a), self.setup.index(b)
            if ia is None or ib is None or ia == ib:
                return []
            return list(self._do(["part", ia, ib, sorted(set(cells))])[2])

    def sight(self, machine: str, cells: Iterable[int], seen: tuple[int, str]) -> list[int]:
        """The site's own sensor, or a person at the site's screen, has seen no body of the machine in these cells,
        by looks all taken after `seen` (a `reading` of this node). Returns the cells that this unbinds."""
        with self.lock:
            now, k = self._now(), self.setup.index(machine)
            since, line = seen
            if k is None or line != self._line:
                return []
            _, claims = self._do(["witness", k, sorted(set(cells)), int(since), now])
            return [params[1] for _, params, _ in claims]

    def horizon(self, machine: str, cell: int) -> int | None:
        """From when (this clock) a sight of the machine's absence from the cell counts; None: it is not bound
        there."""
        with self.lock:
            self._now()
            end = self.arb.bound.get((self.setup.index(machine), cell))
            return None if end is None else end + self.cfg.brake + self.cfg.eps

    def bound(self) -> dict[str, list[int]]:
        with self.lock:
            self._now()
            out: dict[str, list[int]] = {name: [] for name in self.setup.machines}
            for (m, c) in self.arb.bound:
                out[self.setup.machines[m]].append(c)
            return {name: sorted(cs) for name, cs in out.items()}

    def joined(self) -> dict[tuple[str, str], frozenset[int]]:
        """The cells currently joined for each pair of machines (smaller name first)."""
        with self.lock:
            self._now()
            by_pair: dict[tuple[str, str], set[int]] = {}
            for a, b, c in self.arb.joint:
                na, nb = self.setup.machines[a], self.setup.machines[b]
                pair = (na, nb) if na < nb else (nb, na)
                by_pair.setdefault(pair, set()).add(c)
            return {pair: frozenset(cs) for pair, cs in by_pair.items()}

    def status(self) -> dict:
        """For a person to read, as it is in memory. `kept` False: a write is owed (one failed), and the arbiter's
        next step begins from its journal."""
        with self.lock:
            arb, now = self.arb, self.clock.ms()
            count = [0] * len(self.setup.machines)
            for (m, _) in arb.bound:
                count[m] += 1
            per = {name: {"bound": count[k], "silent": now - self.heard.get(k, NEVER) > self.SILENT}
                   for k, name in enumerate(self.setup.machines)}
            return {"epoch": arb.epoch, "guard": arb.guard, "started": self.started, "machines": per,
                    "joined": len(arb.joint), "refusals": self.refusals,
                    "journal": [self.journal.saves, self.journal.lines], "kept": not self._torn}


# ---- the gate --------------------------------------------------------------------------------------------------
class GateNode(_Node):
    ASK_EVERY = 300            # ms: a cell that is still lacking is asked for again
    ASK_GAP = 100              # ms between two requests
    HOLD = 1500                # ms a cell lies behind before it is given back
    LOST_EVERY = 1000          # ms: "I have lost what I kept", until answered
    REFUSAL_KEPT = 5000        # ms a refusal is remembered: one that still holds comes again with the next request
    COMPACT_LINES, COMPACT_BYTES = 2000, 4_000_000

    def __init__(self, setup: Setup, me: str, journal: Any = None, clock: Any = None,
                 record: Record | None = None) -> None:
        index = setup.index(me)
        if index is None:
            raise ValueError(f"{me!r} is not on the roster {setup.machines}")
        self.setup, self.cfg, self.me, self.name = setup, setup.cfg, index, me
        self.journal = journal if journal is not None else NoJournal()
        self.clock = clock if clock is not None else LocalClock()
        self.record = record
        self.lock = threading.RLock()
        self.renew = self.cfg.max_life // 2                      # authority with less left than this is asked for again
        self._door = threading.Lock()          # the drive's: held for a look at two tables, never for I/O
        self._admitted: frozenset = frozenset()    # what the drive was last let into
        self._need: frozenset = frozenset()
        self._saved: Any = None                # what is on the disk (None: the last write failed)
        self._dirty = True                     # durable state changed since _save()
        self.dropped = 0                       # messages dropped for the clock
        self.requests = 0                      # ... made: the number of the last
        with self.lock:
            self._start()

    # ---- start ---------------------------------------------------------------------------------------------------
    def _start(self) -> None:
        doc = self.journal.load() or {}
        state = doc.get("state") or {}
        if state.get("setup") != self.setup.fingerprint() or state.get("me") != self.name:
            self.gate = kernel.Gate(self.cfg, self.me)
            self.born: int | None = random.SystemRandom().getrandbits(62) + 1    # acts on nothing until answered
            self.started = "without what it kept"
        else:
            self.gate = kernel.Gate.restored(self.cfg, self.me, state["gate"])
            for rec in doc.get("lines", ()):
                if isinstance(rec, list) and len(rec) == 2 and rec[0] == "said":
                    for c, n in rec[1]:
                        self.gate.said[int(c)] = int(n)
            self.born = state.get("born")
            self.started = "with what it kept"
        self._dirty = True
        self._at, line = _reading(self.clock)
        self._on_line(line, self._at)
        self._say("start", [], how=self.started)

    def _on_line(self, line: str, now: int) -> None:
        """A clock that nothing in memory was timed by (a start, or the computer was suspended): no grant is in
        use, the arbiter's clock is measured anew, and every wait begins again - the one for the machine to have
        come to rest among them, before which nothing is taken for where it stands."""
        self.gate = kernel.Gate.restored(self.cfg, self.me, self.gate.durable())
        self._line = line
        self._envelope: frozenset | None = None    # where the planner last said the machine's stopping envelope is
        # cell -> the latest expiry of a grant in use, and the clock that it is timed by: what the drive reads
        self._open: tuple[str, dict[int, int]] = (line, {})
        # (a converted time can still decide something for as long as a grant lives)
        self.link = LinkClock(self.cfg.eps, self.cfg.max_life + 2 * self.cfg.eps)
        self._arb_line: str | None = None
        self._settled = now + self.cfg.brake + 2 * self.cfg.eps   # (two readings of a clock: within eps each)
        self._unneeded: dict[int, int] = {}    # cell -> since when it lies behind
        self._asked: dict[int, int] = {}       # cell -> when it was last asked for
        self._refused: dict[int, tuple] = {}   # cell -> (when, the machines in the way)
        self._dirty = True
        self._last_ask = self._lost_sent = NEVER
        self._save()

    def _save(self) -> None:
        if self._saved is not None and not self._dirty:
            return
        state = {"setup": self.setup.fingerprint(), "me": self.name, "gate": self.gate.durable(), "born": self.born}
        self._saved = None
        self.journal.save(self._line, state)
        self._saved = True
        self._dirty = False

    def _append_said(self, cells: Iterable[int]) -> None:
        """Record newly incremented attestation numbers without rewriting an entire large `said` map."""
        if self._saved is None or self._dirty:
            self._save()
            return
        pairs = [[c, self.gate.said[c]] for c in cells if c in self.gate.said]
        if not pairs:
            return
        if self.journal.lines >= self.COMPACT_LINES or self.journal.bytes >= self.COMPACT_BYTES:
            self._dirty = True
            self._save()
            return
        self._saved = None
        self.journal.append(["said", pairs])
        self._saved = True

    def _mend(self) -> None:
        """What the gate keeps and could not write is written first: nothing is said of what is not on the disk."""
        if self._saved is None:
            self._save()

    def _publish(self) -> None:
        """What the drive's cap reads, brought up to the kernel: what was taken away first, then what the gate
        keeps is written, then what was added."""
        new: dict[int, int] = {}
        for (_, c), expiry in self.gate.held.items():
            if expiry > new.get(c, NEVER):
                new[c] = expiry
        line, old = self._open
        self._open = (line, {c: min(e, old[c]) for c, e in new.items() if c in old})
        self._save()
        self._open = (line, new)

    def _did(self, what: str, res: tuple, **more: Any) -> list[Out]:
        """The kernel has done something: the drive's cap and the disk are brought up to it before anything of it
        is said. Returns what to send."""
        msgs, claims = res
        self._publish()
        if msgs or claims:
            self._say(what, claims, **more)
        return [Out(ARB, "", m) for m in msgs]

    # ---- the drive's question: never kept waiting by the journal or by a message ------------------------------------
    def missing(self, cells: Iterable[int], for_ms: int = 0) -> set[int]:
        """Of these cells, those that the machine's stopping envelope may NOT touch from now until `for_ms` from
        now. Reads one table, and the clock that it is timed by: on another clock nothing is the machine's. Nor
        is anything for longer than the site's brake time: a machine is at rest within that of the last command
        it was let through, whatever becomes of its gate."""
        line, until = self._open
        t = self.clock.ms() + max(0, for_ms) + self.cfg.eps
        if self.born is not None or self.clock.timeline() != line or for_ms > self.cfg.brake:
            return set(cells)
        return {c for c in cells if until.get(c, NEVER) <= t}

    def admit(self, cells: Iterable[int], for_ms: int = 0) -> set[int]:
        """The drive's question for the command it is about to let through: `cells` are all that the machine's
        stopping envelope can touch from now until the drive asks again, `for_ms` the time until the machine would
        be at rest. Returns the cells that are not its to touch; when there is none, `cells` are what the drive
        was let into, until it is let into something else. A drive that is refused brakes: its envelope then
        stays inside what it was last let into. A drive at rest asks for the cells it stands in, so that the
        rest of what it was let into can be given back. Never waits for the journal or for a message."""
        cells = frozenset(cells)
        with self._door:
            lacking = self.missing(cells, for_ms)
            if not lacking:
                self._admitted = cells
        return lacking

    def _close(self, cells: Iterable[int] = ()) -> frozenset:
        """The drive is let into `cells` no more, and where the machine stands is read: one step for the drive."""
        with self._door:
            if cells:
                line, until = self._open
                self._open = (line, {c: e for c, e in until.items() if c not in cells})
            return (self._envelope or frozenset()) | self._admitted

    def _enter(self, epoch: int) -> list:
        """A later arbiter's epoch: the drive is let into nothing of before, and the kernel drops it."""
        if epoch <= self.gate.epoch:
            return []
        self._close(self._open[1])
        self._dirty = True
        return self.gate.enter(epoch)

    # ---- messages ------------------------------------------------------------------------------------------------
    def on_message(self, line: str, msg: Any) -> list[Out]:
        """A message for this gate. Returns what to send."""
        with self.lock:
            now = self._now()
            gate = self.gate
            if isinstance(msg, Reply):
                if self.link.on_reply(line, msg.number, msg.sent, msg.received, msg.replied, now):
                    self._arb_line = line
                return []
            if isinstance(msg, Renewed):
                if self.born is not None and msg.nonce == self.born:
                    self.born = None
                    self._dirty = True
                    self._did("renewed", ([], self._enter(msg.epoch)), epoch=msg.epoch)
                return []
            if self.born is not None or msg.to != self.me:
                return []
            if isinstance(msg, Refused):
                for c, in_the_way in msg.blockers.items():
                    self._refused[c] = (now, tuple(in_the_way))
            elif isinstance(msg, kernel.RegisterCall):
                if self._envelope is not None:                   # (else: where the machine stands is not known yet)
                    prev_epoch = gate.epoch
                    entered = self._enter(msg.epoch)
                    msgs, claims = gate.on_register_call(msg, self._close())
                    if gate.epoch != prev_epoch:
                        self._dirty = True
                    return self._did("register", (msgs, entered + claims), epoch=msg.epoch)
            elif isinstance(msg, Bound):
                if msg.epoch >= gate.epoch and self._envelope is not None:
                    entered = self._enter(msg.epoch)
                    idle = set(msg.cells) - {c for (_, c) in gate.held}
                    msgs, claims = gate.attest(idle, self._close(idle))
                    if claims and not self._dirty:
                        self._append_said(c for name, (_, c), _ in claims if name == "Attest")
                    return self._did("release", (msgs, entered + claims))
            elif isinstance(msg, kernel.Grant):
                expiry = self.link.to_local(line, msg.expiry, now)
                if expiry is None:                               # its time cannot be told within eps: as if lost
                    self.dropped += 1
                    return []
                prev_epoch = gate.epoch
                entered = self._enter(msg.gid[0])
                msgs, claims = gate.on_grant(dataclasses.replace(msg, expiry=expiry), now)
                if gate.epoch != prev_epoch:
                    self._dirty = True
                return self._did("grant", (msgs, entered + claims))
            return []

    def tick(self) -> list[Out]:
        """Time passes: what has ended is dropped, the clocks are compared, a lost journal is said again."""
        with self.lock:
            now = self._now()
            self.gate.expire(now)
            self._publish()
            out: list[Out] = []
            if self.born is not None and now - self._lost_sent >= self.LOST_EVERY:
                self._lost_sent = now
                out.append(Out(ARB, "", Lost(self.me, self.born)))
            if self.link.probe_due(now, self._arb_line):
                number, sent = self.link.probe(now)
                out.append(Out(ARB, "", Probe(self.me, number, sent)))
            for c in [c for c, (t, _) in self._refused.items() if now - t > self.REFUSAL_KEPT]:
                del self._refused[c]
            return out

    # ---- the planner's side ------------------------------------------------------------------------------------------
    def want(self, envelope: Iterable[int], ahead: Iterable[int] = (), *, seen: tuple[int, str]) -> list[Out]:
        """The cells that the machine's stopping envelope touched when the planner looked - after `seen`, a
        `reading` of this gate - and those of the way it means to go, nearest first. Asks for what is lacking or
        ending, gives back what has lain behind for a while. Returns what to send. To be called at every beat of
        the planner."""
        with self.lock:
            now = self._now()
            env = frozenset(envelope)
            ahead = tuple(dict.fromkeys(c for c in ahead if c not in env))
            need = env.union(ahead)
            self._need = need
            at, line = seen
            if line != self._line or not self._settled <= at <= now:
                return []                                        # seen on another clock, or while the machine may
            self._envelope = env                                 # still have been coming to rest
            if self.born is not None:
                return []
            gate, out = self.gate, []
            # 1. give back what has lain behind for a while
            for c in [c for c in self._unneeded if c in need]:
                del self._unneeded[c]
            for (_, c) in gate.held:
                if c not in need:
                    self._unneeded.setdefault(c, now)
            back = sorted(c for c, t in self._unneeded.items() if now - t >= self.HOLD)
            if back:
                for c in back:
                    del self._unneeded[c]
                    self._asked.pop(c, None)
                    self._refused.pop(c, None)
                msgs, claims = gate.attest(back, self._close(back))
                if claims and not self._dirty:
                    self._append_said(c for name, (_, c), _ in claims if name == "Attest")
                out += self._did("release", (msgs, claims))
            # 2. ask: what is lacking, or ends soon
            until, t = self._open[1], now + self.cfg.eps + self.renew
            cells = tuple(c for c in sorted(env) if until.get(c, NEVER) <= t)
            ahead = tuple(c for c in ahead if until.get(c, NEVER) <= t)
            if (cells or ahead) and now - self._last_ask >= self.ASK_GAP \
                    and any(now - self._asked.get(c, NEVER) >= self.ASK_EVERY for c in cells + ahead):
                self._last_ask = now
                self.requests += 1
                for c in cells + ahead:
                    self._asked[c] = now
                said = {c: gate.said[c] for c in cells + ahead if gate.said.get(c, 0) > 0}
                out.append(Out(ARB, "", Request(self.me, self.requests, cells, self.cfg.max_life, ahead, ARB,
                                                gate.epoch, said)))
            return out

    def sight(self, machine: str, cells: Iterable[int], seen: tuple[int, str]) -> list[Out]:
        """This machine's own sensor has shown no body of `machine` over these cells, by rays all measured after
        `seen` (a `reading` of this gate). The arbiter is told of those among them that this machine was refused
        for that machine's sake; whether the sight counts is the arbiter's to judge. Returns what to send."""
        with self.lock:
            now = self._now()
            k, line = self.setup.index(machine), self._arb_line
            since, seen_on = seen
            if k is None or k == self.me or self.born is not None or line is None or seen_on != self._line:
                return []
            at = self.link.to_timeline(line, int(since), now)
            seen_cells = tuple(sorted(c for c in set(cells) if k in self._refused.get(c, (0, ()))[1]))
            if at is None or not seen_cells:
                return []
            return [Out(ARB, line, kernel.Witness(ARB, k, seen_cells, at))]

    def why(self, cells: Iterable[int], wait: bool = True) -> dict | None:
        """What stands between this machine and these cells, for a person or a planner to read (nothing is decided
        by it): whether the gate waits for a new epoch, for its machine to have come to rest after its start, or
        for a measure of the arbiter's clock, how many of the cells it may not touch now, and which machines the
        arbiter named as in the way of how many of those. `wait` False: None when the gate is busy."""
        if not self.lock.acquire(blocking=wait):
            return None
        try:
            now, line = self.clock.ms(), self._arb_line
            lacking = self.missing(cells)
            in_the_way: dict[str, int] = {}
            for c in lacking:
                for a in self._refused.get(c, (0, ()))[1]:
                    in_the_way[self.setup.machines[a]] = in_the_way.get(self.setup.machines[a], 0) + 1
            return {"epoch": self.born is not None, "settling": now < self._settled,
                    "clock": line is None or not self.link.usable(line, now),
                    "lacking": len(lacking), "in_the_way": in_the_way}
        finally:
            self.lock.release()

    def blocked_cells(self, cells: Iterable[int] | None = None, wait: bool = True) -> dict[str, frozenset[int]] | None:
        """Per blocking machine name, the cells among `cells` (or `_need` when omitted) that are currently refused
        on its account."""
        if not self.lock.acquire(blocking=wait):
            return None
        try:
            scope = self._need if cells is None else frozenset(cells)
            lacking = self.missing(scope)
            out: dict[str, set[int]] = {}
            for c in lacking:
                for a in self._refused.get(c, (0, ()))[1]:
                    out.setdefault(self.setup.machines[a], set()).add(c)
            return {name: frozenset(cs) for name, cs in out.items()}
        finally:
            self.lock.release()

    def status(self) -> dict:
        with self.lock:
            now, line = self.clock.ms(), self._arb_line
            why = self.why(self._need) or {"lacking": 0, "in_the_way": {}}
            return {"started": self.started, "waiting_for_epoch": self.born is not None,
                    "clock_bound_ms": self.link.bound(line, now) if line else None,
                    "need": len(self._need), "lacking": why["lacking"], "in_the_way": why["in_the_way"],
                    "held": len(self._open[1]), "dropped_for_clock": self.dropped,
                    "requests": self.requests, "journal": self.journal.saves, "kept": self._saved is not None}
