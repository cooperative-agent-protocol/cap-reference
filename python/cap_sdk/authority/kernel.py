# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The authority kernel: an arbiter and a gate, written as plain state machines (RFC-0004).

This is the protocol of cap-spec/formal/smt/authority_inductive.py with what the proof leaves abstract filled in:
grants carry cells and an expiry time, clocks differ from true time by at most `eps`, messages are records that the
network may lose, repeat, delay and reorder, and the arbiter may lose its journal. Nothing here does I/O or reads
a clock: a method that needs the local time is given it, and every method returns the messages to send. (Reading
a clock, converting the times in a message to the reader's own, the journal and the wire are the modules beside
this one.)

The arbiter keeps one table, `bound`: where each machine may be or may still be authorised to go, and the time
after which nothing issued for that is valid. A cell is bound before any authority for it leaves the arbiter, and
only while no incompatible machine is bound in it; it is unbound only on evidence - the gate's own statement that it
is out and holds nothing (an attestation), or anybody's sight of the machine's absence after it has come to rest (a
witness). Three devices make these rules concrete.

  Counted attestations. A gate numbers its attestations per cell. Every grant carries, per cell, the number of the
  last attestation the arbiter had acted on when it issued it; the gate accepts it for a cell only if that is the
  number of its own last attestation. So whatever was issued before the arbiter acted on the gate's latest "I am
  out and hold nothing" is void at the gate, in whatever order it arrives: the proof's "a grant issued while an
  attestation is in flight is not accepted". The arbiter acts on an attestation only if its number is new, so a
  repeated one does nothing - and a number that the arbiter has not acted on IS the attestation: a gate may say
  it again at any time, in any message.

  Timed witnesses. A witness carries the time of its sensor's oldest ray, and the arbiter acts on it for a cell only
  if that time is at least the brake time after the end of everything it has issued the machine for the cell: the
  machine had then come to rest for the cell, so it cannot have come back since without a grant - and a grant would
  have moved that end past the witness. One look, by anyone, used at any later time, is enough; a witness older
  than a later grant is the same as a lost one.

  Epochs. A restart without the journal begins a new epoch, and attestations are numbered within an epoch. A gate
  that hears of a later epoch drops what it holds and starts its numbers again; it takes no grant of an earlier
  one, and the arbiter no attestation of another one. So nothing said to an earlier arbiter is acted on by a later
  one, and nothing an earlier one issued is taken for issued by a later one. (A witness needs no epoch: a later
  arbiter binds nothing before the end of its wait, so every earlier sight is too old for it.)

Time. Times are whole numbers of one unit (milliseconds, say), so every comparison below is exact. Every reading
of every clock is within `eps` of true time; the error may change from one reading to the next and jump at a
restart.

  A grant is used by its gate while the gate's clock reads less than `expiry - eps`: the gate's view never outlasts
  the validity, which ends at true time `expiry`.

  The gate contract brings a machine to rest for a cell within `brake` after its last authority for the cell has
  ended. A witness counts only from that end + `brake` + `eps` on the arbiter's clock: the freeze horizon. The time
  that is compared with the horizon is that of the sight, not the time at which the witness is used.

  The start of the site is read off a clock, so "nothing was authorised before it" is taken `eps` late. After a
  restart without the journal the arbiter waits `max_life + 3 * eps`: a grant issued just before by a clock that
  ran `eps` fast is valid for up to `max_life + eps` of true time, and the wait is measured by a clock that may
  start `eps` slow and end `eps` fast. No earlier grant is then valid after the reading at which the wait ends.

What the kernel relies on and does not check: the roster of machines is closed and messages are authentic (a
message that names machine m as its sender was sent by m's gate, a message that names the arbiter by the arbiter);
grant identifiers and epochs are never used twice; a gate keeps its epoch and its attestation numbers across a stop
of its process (on disk); the drives obey the gate, and the gate knows the cells that its stopping envelope touches;
a sensor's report is true of the machine's body, margins included.

Machines that work on one another. Every two machines are incompatible in every cell unless the site has joined
them there (`Arbiter.join`: a loader and the carrier it loads, in the cells of the loading place). Joined machines
do not block one another in those cells; what they do there is their work's own hand-shake, not the kernel's. They
are parted again (`Arbiter.part`) only while the site is open and at most one of them is bound in the cell.

What survives a stop of a process. `Arbiter.snapshot` is everything the arbiter must find again (written and synced
before any message of the same step leaves: bind before any authority leaves); `Arbiter.restored` takes it up - on
the clock that it was written by, or, when that clock is gone (the computer started again), with every time in it
replaced by the latest it can have been. With no snapshot the arbiter starts as after a lost journal
(`Arbiter.lost`): the site is closed until every earlier grant has ended and every machine's cells are bound again.
`Gate.durable` is what a gate keeps (written before the attestation it records leaves); `Gate.restored` takes it up.

Besides messages, every method returns the actions of the proved model that it claims to be (`Claim`).
tests/authority/check_refinement.py replays them on the model, with the model's own guards, and compares the states.
"""
from __future__ import annotations

from dataclasses import dataclass

ARB = -1                                  # the arbiter's address
Claim = tuple[str, tuple, bool]           # (action of the model, its parameters, "skip it if its guard is false")


@dataclass(frozen=True)
class Config:
    eps: int = 50                         # every reading of every clock is within this of true time
    brake: int = 2000                     # a machine is at rest for a cell this long after its authority for it ended
    max_life: int = 20000                 # no grant lives longer
    register_wait: int = 5000             # after a restart: how long the arbiter waits for a gate to answer


# ---- messages ------------------------------------------------------------------------------------------------
@dataclass
class Grant:
    to: int
    gid: tuple            # (the arbiter's epoch, its count of grants)
    expiry: int
    seen: dict            # cell -> the number of the gate's last attestation that the arbiter had acted on


@dataclass
class Attest:
    to: int
    machine: int
    epoch: int
    said: dict            # cell -> the number of this attestation


@dataclass
class Witness:
    """A sensor has shown no body of `machine` in `cells`, by rays that were all measured at or after `since` on
    the arbiter's clock."""
    to: int
    machine: int
    cells: tuple
    since: int


@dataclass
class RegisterCall:
    to: int
    epoch: int


@dataclass
class Register:
    to: int
    machine: int
    epoch: int
    cells: tuple          # the cells that the machine's stopping envelope touches


# ---- the arbiter ---------------------------------------------------------------------------------------------
class Arbiter:
    """One table, `bound`. Tighten before loosen: bind before any authority leaves, unbind only on evidence."""

    def __init__(self, cfg: Config, machines, cells, standing: dict, now: int = 0):
        # configuration. A site's cells are thousands: a range stays one, so that "is it a cell" is no scan
        self.cfg, self.machines = cfg, tuple(machines)
        self.cells = cells if isinstance(cells, range) else tuple(cells)
        self.epoch, self.issued = 0, 0                           # kept across a lost journal
        self._clear()
        self.guard = "open"
        # nothing was authorised before the site started (read off a clock: taken eps late)
        self.bound = {(m, c): now + cfg.eps for m, cs in standing.items() for c in cs}

    def _clear(self) -> None:
        self.joint: set = set()          # (m, n, c) with m < n: the two are compatible in c (the site's table)
        self.bound: dict = {}            # (m, c): m may be in c, or may still be authorised for it -> nothing
        #                                  issued for (m, c) is valid after this time
        self.seen: dict = {}             # (m, c) -> the number of the last attestation acted on, in this epoch
        self.heard: set = set()          # after a restart: the machines that registered or were presumed
        self.floor = None                # ... and the time after which no earlier grant is valid (the wait's end)
        self.wait_until = self.register_until = None

    def inc(self, a: int, b: int, c: int) -> bool:
        """a and b are incompatible in c: any two different machines that the site has not joined there. (After a
        lost journal the arbiter knows of no joined machines: it then refuses more than the table asks.)"""
        return a != b and (min(a, b), max(a, b), c) not in self.joint

    def in_the_way(self, m: int, c: int) -> list:
        """The machines that keep m out of c: bound there, and incompatible with m there."""
        return [a for a in self.machines if (a, c) in self.bound and self.inc(m, a, c)]

    # ---- widening: the only decision ---------------------------------------------------------------------------
    def request(self, m: int, cells, life: int, now: int):
        """A grant: bind, then send authority. All of the cells or none: returns (messages, claims, None), or why
        nothing was granted - the site is closed, this is no request, or a machine is in the way (`in_the_way`
        says which)."""
        cells = tuple(sorted(set(cells)))
        if self.guard != "open":
            return [], [], "the site is closed until every machine has been accounted for"
        # a lifetime is a whole number, long enough for the grant to be valid when it is born
        if m not in self.machines or not cells or any(c not in self.cells for c in cells) \
                or not isinstance(life, int) or isinstance(life, bool) or life <= 2 * self.cfg.eps:
            return [], [], "not a request"
        if any(self.in_the_way(m, c) for c in cells):
            return [], [], "bound to another machine"
        self.issued += 1
        gid, expiry = (self.epoch, self.issued), now + min(life, self.cfg.max_life)
        for c in cells:
            self.bound[(m, c)] = max(self.bound.get((m, c), expiry), expiry)
        return ([Grant(m, gid, expiry, {c: self.seen.get((m, c), 0) for c in cells})],
                [("Grant", (m, c, gid), False) for c in cells], None)

    # ---- the site's table: who works on whom, where ------------------------------------------------------------
    def join(self, m: int, n: int, cells):
        """m and n are compatible in these cells from now on (their work there is their own hand-shake's)."""
        claims: list[Claim] = []
        if m == n or m not in self.machines or n not in self.machines:
            return [], claims
        for c in sorted(set(cells)):
            if c in self.cells:
                self.joint.add((min(m, n), max(m, n), c))
                claims.append(("Join", (m, n, c), False))
        return [], claims

    def part(self, m: int, n: int, cells):
        """m and n are incompatible again in those of these cells where that takes nothing back: the site is open
        and at most one of the two is bound there. Returns the cells that stay joined as well."""
        claims: list[Claim] = []
        kept = []
        if m == n or m not in self.machines or n not in self.machines:
            return [], claims, kept
        for c in sorted(set(cells)):
            if (min(m, n), max(m, n), c) not in self.joint:
                continue
            if self.guard == "open" and not ((m, c) in self.bound and (n, c) in self.bound):
                self.joint.discard((min(m, n), max(m, n), c))
                claims.append(("Part", (m, n, c), False))
            else:
                kept.append(c)
        return [], claims, kept

    # ---- loosening: only on evidence ---------------------------------------------------------------------------
    def on_attest(self, msg: Attest):
        """The gate's own statement: it is out of these cells and holds nothing for them."""
        claims: list[Claim] = []
        if msg.epoch != self.epoch or msg.machine not in self.machines:
            return [], claims
        for c, number in msg.said.items():
            if c in self.cells and number > self.seen.get((msg.machine, c), 0):
                self.seen[(msg.machine, c)] = number
                self.bound.pop((msg.machine, c), None)
                claims.append(("ArbRelease", (msg.machine, c), False))
        return [], claims

    def cooled(self, k: int, c: int, at: int) -> bool:
        """k is bound in c, and at time `at` the brake time had passed since everything issued for that ended:
        k was at rest for c."""
        end = self.bound.get((k, c))
        return end is not None and at >= end + self.cfg.brake + self.cfg.eps

    def on_witness(self, msg: Witness, now: int):
        """Somebody's sight of the machine's absence - a gate's sensor, the site's own, a person's eyes. Acted on
        for the cells for which the sight is from after the machine had come to rest: the only place where a
        position is read."""
        claims: list[Claim] = []
        if msg.since > now:
            return [], claims                                    # not a sight that this clock can have timed
        for c in sorted(set(msg.cells)):
            if self.cooled(msg.machine, c, msg.since):
                del self.bound[(msg.machine, c)]
                claims.append(("UnbindOnWitness", (msg.machine, c), False))
        return [], claims

    # ---- time, and a restart without the journal ---------------------------------------------------------------
    def restart(self, now: int, epoch: int | None = None):
        """The journal is lost. Only the configuration, the epoch counter and the grant counter survive - or, when
        those are lost as well, `epoch` is one that no earlier arbiter of this site has used (larger than all)."""
        self.epoch = self.epoch + 1 if epoch is None else max(self.epoch + 1, epoch)
        self._clear()
        self.guard, self.wait_until = "waitTime", now + self.cfg.max_life + 3 * self.cfg.eps
        return [], [("Restart", (), False)]

    def tick(self, now: int):
        """The waits after a restart: until every earlier grant has ended, then until every gate has said where
        its machine stands - or has had its time to."""
        msgs, claims = [], []
        if self.guard == "waitTime" and self.wait_until is not None and now >= self.wait_until:
            self.guard, self.floor = "waitRegister", now         # every earlier grant has ended by now
            self.register_until = now + self.cfg.register_wait
        if self.guard == "waitRegister":
            for m in self.machines:
                if m in self.heard:
                    continue
                if self.register_until is not None and now >= self.register_until:  # did not answer: may be anywhere
                    claims += self._bind(m, self.cells)
                else:
                    msgs.append(RegisterCall(m, self.epoch))     # (asked again until it answers: a call may be lost)
            if all(m in self.heard for m in self.machines):
                self.guard = "open"
                claims.append(("Reopen", (), False))
        return msgs, claims

    def on_register(self, msg: Register):
        """A gate's answer to the call: the cells that its machine's stopping envelope touches."""
        if msg.epoch != self.epoch or self.guard != "waitRegister" or msg.machine not in self.machines:
            return [], []
        return [], self._bind(msg.machine, [c for c in sorted(set(msg.cells)) if c in self.cells])

    def _bind(self, m: int, cells) -> list[Claim]:
        """After a restart: m may be in these cells, and nothing issued for them earlier is valid after `floor`."""
        self.heard.add(m)
        for c in cells:
            self.bound[(m, c)] = self.floor
        return [("Bind", (m, c), False) for c in cells]

    @classmethod
    def lost(cls, cfg: Config, machines, cells, now: int, epoch: int):
        """An arbiter that finds no journal: as `restart` leaves one. `epoch`: larger than any used before."""
        arb = cls(cfg, machines, cells, {})
        arb.restart(now, epoch)
        return arb

    # ---- what survives a stop of the process ---------------------------------------------------------------------
    def snapshot(self) -> dict:
        """Everything the arbiter must find again, as plain data (JSON: tuples become lists)."""
        triples = lambda d: [[m, c, v] for (m, c), v in sorted(d.items())]               # noqa: E731
        return {
            "epoch": self.epoch, "issued": self.issued, "guard": self.guard, "floor": self.floor,
            "wait_until": self.wait_until, "register_until": self.register_until,
            "joint": sorted(map(list, self.joint)), "bound": triples(self.bound), "seen": triples(self.seen),
            "heard": sorted(self.heard),
        }

    @classmethod
    def restored(cls, cfg: Config, machines, cells, snap: dict, now: int | None = None):
        """The arbiter as its snapshot left it. `now` None: the clock that the snapshot's times were read off still
        runs. Otherwise the computer started again and `now` is its new clock's reading: the old times mean nothing
        on it, and each is replaced by the latest it can have been - whatever was issued before the stop ends
        within `max_life` of now, a wait that was running starts again. Nothing is forgotten, so nothing has to
        be registered again."""
        arb = cls(cfg, machines, cells, {})
        arb.epoch, arb.issued, arb.guard = snap["epoch"], snap["issued"], snap["guard"]
        arb.floor, arb.wait_until, arb.register_until = snap["floor"], snap["wait_until"], snap["register_until"]
        arb.joint = {tuple(t) for t in snap["joint"]}
        arb.bound = {(m, c): end for m, c, end in snap["bound"]}
        arb.seen = {(m, c): number for m, c, number in snap["seen"]}
        arb.heard = set(snap["heard"])
        if now is not None:
            # No grant of before the stop is valid after `late` as this clock will read it: issued by a clock that
            # ran eps fast, it is valid for up to max_life + eps of true time after the stop, and this clock may
            # read eps slow now.
            late = now + cfg.max_life + 2 * cfg.eps
            arb.bound = dict.fromkeys(arb.bound, late)
            if arb.floor is not None:
                arb.floor = late
            if arb.guard == "waitTime":
                arb.wait_until = now + cfg.max_life + 3 * cfg.eps
            elif arb.guard == "waitRegister":
                arb.register_until = now + cfg.register_wait
        return arb


# ---- the gate ------------------------------------------------------------------------------------------------
class Gate:
    """The trusted part of a machine, between its planner and its drives. `occ` in the calls below is the set of
    cells that the machine's stopping envelope touches, which the gate knows."""

    def __init__(self, cfg: Config, me: int):
        self.cfg, self.me = cfg, me
        # kept for as long as the gate exists (on disk: they survive a stop of its process)
        self.epoch = 0
        self.said: dict = {}       # cell -> the number of my last attestation for it, in this epoch
        # lost when the process stops
        self.held: dict = {}       # (gid, cell) -> expiry: grants in use

    def acts_on(self, expiry: int, now: int) -> bool:
        """The gate's view of a grant ends `eps` before the grant does, so that it never outlasts the validity."""
        return now < expiry - self.cfg.eps

    def expire(self, now: int) -> None:
        """What has ended by this reading is dropped. (The checker claims Forget from the clock.)"""
        for key in [k for k, expiry in self.held.items() if not self.acts_on(expiry, now)]:
            del self.held[key]

    def usable(self, c: int, now: int):
        """A grant under which the envelope may grow into c now, or None."""
        self.expire(now)
        return next((gid for (gid, cell) in self.held if cell == c), None)

    def enter(self, epoch: int) -> list[Claim]:
        """There is a later arbiter: what an earlier one issued is not acted on any more, and the numbers of the
        attestations start again."""
        if epoch <= self.epoch:
            return []
        claims: list[Claim] = [("Forget", (self.me, c, gid), False) for (gid, c) in self.held]
        self.epoch, self.said, self.held = epoch, {}, {}
        return claims

    # ---- messages ----------------------------------------------------------------------------------------------
    def on_grant(self, msg: Grant, now: int):
        if msg.to != self.me or msg.gid[0] < self.epoch:
            return [], []                                        # not mine, or of an arbiter that is no more
        self.expire(now)
        claims = self.enter(msg.gid[0])
        for c, number in msg.seen.items():
            # issued after my last attestation for c was acted on, and not ended as this clock reads
            if number == self.said.get(c, 0) and self.acts_on(msg.expiry, now):
                self.held[(msg.gid, c)] = msg.expiry
                claims.append(("Receive", (self.me, c, msg.gid), False))
        return [], claims

    def on_register_call(self, msg: RegisterCall, occ):
        """The arbiter asks where the machine stands. The answer names this gate's epoch: an arbiter with an
        earlier one learns from it that its number is not new."""
        if msg.to != self.me:
            return [], []
        claims = self.enter(msg.epoch)
        return [Register(ARB, self.me, self.epoch, tuple(sorted(occ)))], claims

    # ---- what the planner may ask of its gate -------------------------------------------------------------------
    def attest(self, cells, occ):
        """"My envelope is outside these cells and I hold nothing for them." Refused for a cell it is in. Whatever
        was issued for them before the arbiter acts on this is void here: its copies are stale by their number."""
        claims: list[Claim] = []
        cells = [c for c in sorted(set(cells)) if c not in occ]
        for c in cells:
            for key in [k for k in self.held if k[1] == c]:
                del self.held[key]
            self.said[c] = self.said.get(c, 0) + 1
            claims.append(("Attest", (self.me, c), False))
        if not cells:
            return [], claims
        return [Attest(ARB, self.me, self.epoch, {c: self.said[c] for c in cells})], claims

    # ---- what survives a stop of the process ---------------------------------------------------------------------
    def durable(self) -> dict:
        """What the gate keeps on disk, as plain data: written before the attestation it records leaves the gate."""
        return {"epoch": self.epoch, "said": sorted(self.said.items())}

    @classmethod
    def restored(cls, cfg: Config, me: int, kept: dict):
        """A gate that starts again with what it kept: the machine has braked, and the grants it held are gone."""
        gate = cls(cfg, me)
        gate.epoch = kept["epoch"]
        gate.said = {c: number for c, number in kept["said"]}
        return gate
