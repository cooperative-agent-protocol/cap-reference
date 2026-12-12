#!/usr/bin/env python3
# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""Does the kernel (cap_sdk/authority/kernel.py) do only what the proved model allows?

A small world is run under a hostile schedule: planners ask for anything at any time, messages are lost, repeated,
delayed and reordered, clocks are off by up to eps (as an error of every reading, or as an error in every time that
a message carries when a gate converts it between its own clock and the arbiter's), gates start again, computers
start again with another clock, radios fall silent, a machine that is not on the roster registers, the arbiter
loses its journal or finds it again, machines are joined and parted, and sensors' reports are used long after they
were made. After every event the concrete state (arbiter, gates, network, world, clocks) is abstracted to the
relations of cap-spec/formal/smt/authority_inductive.py and compared with a model state M that is moved ONLY by
actions of the proved model whose guards hold:

  claims   the actions that the kernel's methods say they performed, in their order;
  sights   a sensor's report becomes a witness of the model (MakeWitness) at the first instant at which the
           arbiter would act on it: the model's own guard then says whether the machine is really out of the cell
           and at rest for it;
  time     what the passing of time does (Forget, RealLapse, Settle), read off the clocks;
  losses   messages that are gone or stale (Lose, LoseAtt, LoseWit), and grants that a gate will never accept
           because it has attested since (RealLapse).

The run fails when a claimed action is not enabled in M, or when the abstraction of the concrete state differs
from M in any relation (`newer` excepted: it is a history variable of the model that the concrete state does not
determine). Every conjunct of the invariant is evaluated on M now and then and at the end of every run.

What a passing run shows, and what it does not. The abstraction is a function of the concrete state alone - a
grant is valid while it has not expired in true time and its gate would still take a copy of it (it is of no epoch
earlier than the gate's, and no attestation of the gate has overtaken it); an attestation is in the network for as
long as its gate holds a number that the arbiter has not acted on, for the gate may say it again at any time - but
for one history: the site's table of joined machines (the arbiter may know of fewer joined machines than there are,
after a lost journal: it must never know of more). A passing run shows that every state the kernel reached is a state of the
proved model reached by the model's own actions, so the model's invariant, S1 among them, holds of the kernel's
states; M's `occ` is the world's `occ`. It is a check of safety by simulation, not a correspondence of events one
to one: a loss is recognised after the fact, and a claim marked optional may stand for no action at all. It is a
search, not a proof: it finds what its schedule reaches.

Time. True time is one line; each process reads its own clock, which is that line shifted by an amount of its own
(another one after its computer has started again) and off by an error within eps. Messages on the network carry
true time, as if each gate converted them exactly; in every second run each time that a gate converts is off by
up to eps instead of its clock (what a gate that measures its offset to the arbiter does). Time is stepped to the
instants at which something can change (an expiry, the end of a brake time, a wait of the arbiter, each as true
time and as read by a clock that is eps fast or slow, and one unit before and after), so a rule that is wrong by
less than eps is met at the instant at which it matters. The world keeps the brake contract to the last instant:
an envelope stays out of its body until the brake time has passed, not earlier.

Then the kernel is broken in one place at a time (MUTATIONS) and the same runs must report it. Schedules that broke
earlier versions of the kernel are kept as direct checks (review_schedules): they must hold of the kernel as written
and fail on the kernel with that rule taken out.

  python3 check_refinement.py --seeds 400 --jobs 8        # needs cap-spec beside cap-reference, or CAP_SPEC_DIR
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import itertools
import json
import os
import random
import statistics
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDK = HERE.parents[1]                                    # cap-reference/python


def spec_dir() -> Path | None:
    """cap-spec's formal/smt: named by CAP_SPEC_DIR, beside cap-reference, or checked out inside it (CI)."""
    named = os.environ.get("CAP_SPEC_DIR")
    for root in ([Path(named)] if named else []) + [SDK.parents[1] / "cap-spec", SDK.parent / "_cap-spec"]:
        if (root / "formal" / "smt" / "authority_inductive.py").is_file():
            return root / "formal" / "smt"
    return None


SPEC = spec_dir()
if SPEC is None:
    raise ImportError("cap-spec/formal/smt/authority_inductive.py is not found (set CAP_SPEC_DIR)")
sys.path.insert(0, str(SPEC))
sys.path.insert(0, str(SDK))

import authority_explore as explore  # noqa: E402
import authority_inductive as model  # noqa: E402

from cap_sdk.authority import kernel as protocol  # noqa: E402

KERNEL = SDK / "cap_sdk" / "authority" / "kernel.py"
ARB = protocol.ARB
LOSS = {"inflight": "Lose", "att": "LoseAtt", "wit": "LoseWit"}
GUARD = {"open": "open", "waitTime": "closed", "waitRegister": "closed"}      # the kernel's -> the model's


class Mismatch(Exception):
    pass


class Model:
    """A state of the proved model on a finite instance, moved only by its own actions."""

    def __init__(self, n_m: int, n_c: int, n_i: int):
        self.inst = explore.Instance(n_m, n_c, n_i)
        self.acts = {name.split("(")[0]: (guard, upd, g2) for name, guard, upd, g2, _ in self.inst.compile_actions("")}
        self.invs = {name: self.inst.fn(f, []) for name, f in model.inv("").items()}
        self.lists = {r: list(itertools.product(*(range(self.inst.n[s]) for s in sorts))) for r, sorts in model.REL.items()}
        self.S, self.G = 0, 0
        self.fired: dict[str, int] = {}

    def pack(self, rels: dict) -> int:
        S = 0
        for r, tuples in rels.items():
            sorts = model.REL[r]
            for t in tuples:
                j = t[0]
                for s, a in zip(sorts[1:], t[1:], strict=True):
                    j = j * self.inst.n[s] + a
                S |= 1 << (self.inst.off[r] + j)
        return S

    def bits(self, S: int, r: str) -> int:
        return (S >> self.inst.off[r]) & ((1 << self.inst.size[r]) - 1)

    def tuples(self, S: int, r: str) -> set:
        b, lst, out = self.bits(S, r), self.lists[r], set()
        while b:
            low = b & -b
            out.add(lst[low.bit_length() - 1])
            b ^= low
        return out

    def enabled(self, name: str, params: tuple) -> bool:
        return bool(self.acts[name][0](self.S, self.G, *params))

    def apply(self, name: str, params: tuple) -> bool:
        guard, upd, g2 = self.acts[name]
        if not guard(self.S, self.G, *params):
            return False
        S2 = self.S
        for f, tuples, off, mask in upd:
            b = 0
            for j, t in enumerate(tuples):
                if f(self.S, self.G, *params, *t):
                    b |= 1 << j
            S2 = (S2 & ~mask) | (b << off)
        self.S, self.G = S2, (self.G if g2 is None else g2)
        self.fired[name] = self.fired.get(name, 0) + 1
        return True


class Sim:
    WEIGHTS = dict(tick=34, deliver=50, purpose=60, lose=2, look=8, witness=3, observe=1, restart=0.06, ambush=0.12,
                   reboot=0.4, mute=0.3, stranger=1.2, register=1, request=6, attest=1, expand=3, move=2,
                   body_leave=2, retreat=2, join=1.5, part=1.5, arb_stop=0.3, arb_boot=0.12, gate_boot=0.2)
    KEPT, SIGHTS, INV_EVERY, SHIFT = 12, 24, 20, 10 ** 6

    def __init__(self, seed: int, proto=protocol, n_m: int = 3, n_c: int = 5, n_i: int = 32):
        self.rng = random.Random(seed)
        self.p = proto
        self.cfg = proto.Config(eps=50, brake=400, max_life=2500, register_wait=600)
        self.n_m, self.n_c, self.n_i = n_m, n_c, n_i
        self.t = 0                                                # true time, in the kernel's unit
        # every second run: a gate's clock is exact and each time it reads in a message is off instead
        self.convert = seed % 2 == 1
        self.shift = {who: self.rng.randrange(self.SHIFT) for who in [ARB, *range(n_m)]}   # each clock's own zero
        self.skew = {who: self.new_skew(who) for who in [ARB, *range(n_m)]}
        cells = self.rng.sample(range(n_c), n_m)                 # every machine stands on a cell of its own
        self.body = {m: {cells[m]} for m in range(n_m)}
        self.occ = {m: {cells[m]} for m in range(n_m)}
        self.arb = proto.Arbiter(self.cfg, range(n_m), range(n_c), self.occ, self.clock(ARB))
        self.gates = {m: proto.Gate(self.cfg, m) for m in range(n_m)}
        self.mute: set = set()
        self.bag: list = []                 # the network: messages that may be delivered
        self.kept: list = []                # ... and those it keeps and delivers again and again, much later too
        self.ids: dict = {}                 # gid -> the grant identifier of the model instance
        self.free = list(range(n_i))        # identifiers of the model instance that are not in use
        self.issued: dict = {}              # gid -> (machine, cells, expiry, the attestation numbers it carries)
        self.ends: dict = {}                # (m, c) -> {gid: when that grant's validity for it ends or ended}: the truth
        self.ended: dict = {}               # ... -> the latest such end among the grants whose identifier is used again
        self.joint: set = set()             # the site's table: (m, n, c), m < n, joined - by the claims Join and Part
        self.sights: list = []              # (observer, machine, cells, since): what a sensor saw, kept for later
        self.left = {m: set() for m in range(n_m)}   # cells that a machine has left and not yet attested for
        self.open_time = 0                  # true time during which the site was open
        self.checks = 0
        self.M = Model(n_m, n_c, n_i)
        A = self.alpha()
        if any(A[r] for r in model.REL if r not in ("occ", "body", "bound", "inc")) or self.arb.joint \
                or not A["body"] <= A["occ"] <= A["bound"] or self.arb.guard != "open":
            raise Mismatch("the kernel does not start in an initial state of the model")
        self.M.S = self.M.pack(A)
        self.log: list[str] = []

    # ---- clocks ---------------------------------------------------------------------------------------------------
    def new_skew(self, who: int = ARB) -> int:
        e = self.cfg.eps
        if self.convert and who != ARB:
            return 0
        return self.rng.choices([-e, e, 0, self.rng.randint(-e, e)], weights=[35, 35, 10, 20])[0]

    def clock(self, who: int) -> int:
        return self.t + self.shift[who] + self.skew[who]

    def off(self) -> int:
        """What a gate's conversion of a time between its clock and the arbiter's is off by (when the run has the
        error there and not in the clock)."""
        e = self.cfg.eps
        return self.rng.choice([-e, e, 0, self.rng.randint(-e, e)]) if self.convert else 0

    def true(self, sender: int, msgs: list) -> list:
        """What a process sends, with its times on the line of true time (the network's). A gate's witness leaves
        with the time of its sight converted to the arbiter's clock."""
        d, out = self.shift[sender], []
        for msg in msgs:
            if isinstance(msg, self.p.Grant):
                msg = dataclasses.replace(msg, expiry=msg.expiry - d)
            elif isinstance(msg, self.p.Witness):
                msg = dataclasses.replace(msg, since=msg.since - d + self.off())
            out.append(msg)
        return out

    def local(self, to: int, msg):
        """A message as its reader sees it: its times on the reader's own clock (a gate's conversion may be off)."""
        if isinstance(msg, self.p.Grant):
            return dataclasses.replace(msg, expiry=msg.expiry + self.shift[to] + self.off())
        if isinstance(msg, self.p.Witness):
            return dataclasses.replace(msg, since=msg.since + self.shift[to])
        return msg

    def next_time(self) -> int:
        """The next instant: mostly one at which something can change, as true time or as a clock reads it."""
        e, b, rng, arb = self.cfg.eps, self.cfg.brake, self.rng, self.arb
        marks = {x[2] for x in self.issued.values()} | {self.t_end(*pair) + b for pair in self.ends} | {b}
        za = self.shift[ARB]
        marks |= {x + b - za for x in arb.bound.values()}
        marks |= {x - za for x in (arb.wait_until, arb.register_until) if x is not None}
        for m, g in self.gates.items():
            marks |= {x - self.shift[m] for x in g.held.values()}
        ahead = sorted({x + d for x in marks for d in (-2 * e - 1, -2 * e, -e - 1, -e, -e + 1, -1, 0, 1, e - 1, e, e + 1,
                                                        2 * e, 2 * e + 1) if x + d > self.t})
        near = [x for x in ahead if x <= self.t + 500]
        r = rng.random()
        if arb.guard == "waitTime":                              # nothing is granted now: from one instant to the next
            if ahead and (r < 0.8 or not near):
                return ahead[0] if rng.random() < 0.7 else rng.choice(ahead[:5])
            return self.t + rng.choice([1, 2, 5, 10, 30])
        if near and r < 0.55:
            return near[0] if rng.random() < 0.7 else rng.choice(near[:5])
        if r < 0.75:
            return self.t + rng.choice([1, 1, 2, 5, 10])
        return self.t + rng.randint(20, 250)

    # ---- the concrete state, in the model's relations -----------------------------------------------------------
    def fresh(self, m: int, gid: tuple, seen: dict, c: int) -> bool:
        """The gate of m would take a copy of this grant for c, were it to arrive in time: it is of no epoch earlier
        than the gate's, and it was issued after the arbiter had acted on the gate's last attestation for c. (A
        grant of a later epoch moves the gate there, and its numbers start again.)"""
        g = self.gates[m]
        return gid[0] >= g.epoch and seen.get(c, 0) == (g.said.get(c, 0) if gid[0] == g.epoch else 0)

    def t_end(self, m: int, c: int) -> int:
        """The true time at which m's last valid authority for c ended, or ends as things stand: a grant is valid
        until it expires, or until its gate would no longer take a copy of it (an attestation or a later epoch has
        overtaken it), whichever is first. The site starts at time 0."""
        return max([self.ended.get((m, c), 0), *self.ends.get((m, c), {}).values()])

    def overtaken(self) -> None:
        """Grants that their gates would no longer take have ended now."""
        for (m, c), ends in self.ends.items():
            for gid, end in ends.items():
                if end > self.t and not self.fresh(m, gid, self.issued[gid][3], c):
                    ends[gid] = self.t

    def acts(self, msg) -> set:
        """The cells for which the arbiter would act on this witness (one on the network: its time is on the line
        of true time)."""
        return {c for c in msg.cells if self.arb.cooled(msg.machine, c, msg.since + self.shift[ARB])}

    def alpha(self) -> dict:
        p, arb = self.p, self.arb
        self.overtaken()
        A: dict = {r: set() for r in model.REL}
        for m in range(self.n_m):
            g = self.gates[m]
            A["occ"] |= {(m, c) for c in self.occ[m]}
            A["body"] |= {(m, c) for c in self.body[m]}
            A["rest"] |= {(m, c) for c in range(self.n_c) if self.t >= self.t_end(m, c) + self.cfg.brake}
            A["usable"] |= {(m, c, self.ids[gid]) for (gid, c) in g.held}       # (each gate has read its clock)
            if g.epoch == arb.epoch:     # a number that the arbiter has not acted on: the gate may say it at any time
                A["att"] |= {(m, c) for c, n in g.said.items() if n > arb.seen.get((m, c), 0)}
        for msg in self.bag + self.kept:
            if isinstance(msg, p.Grant):
                A["inflight"] |= {(msg.to, c, self.ids[msg.gid]) for c in msg.seen
                                  if self.fresh(msg.to, msg.gid, msg.seen, c)}
            elif isinstance(msg, p.Witness):
                A["wit"] |= {(msg.machine, c) for c in self.acts(msg)}
        for gid, (m, cells, expiry, seen) in self.issued.items():
            if self.t < expiry:
                A["valid"] |= {(m, c, self.ids[gid]) for c in cells if self.fresh(m, gid, seen, c)}
        A["bound"] = {(m, c) for (m, c) in arb.bound if m < self.n_m}
        A["inc"] = {(a, b, c) for a in range(self.n_m) for b in range(self.n_m) for c in range(self.n_c)
                    if a != b and (min(a, b), max(a, b), c) not in self.joint}
        return A

    # ---- one event: claims, losses, comparison ------------------------------------------------------------------
    def check(self, what: str, claims: list) -> None:
        M = self.M
        self.log.append(what)
        for name, params, optional in claims:
            params = tuple(self.ids[x] if isinstance(x, tuple) else x for x in params)
            if not M.apply(name, params):
                if not optional:
                    raise Mismatch(f"{what}: {name}{params} is claimed, which the model does not allow here")
            elif name in ("Join", "Part"):
                a, b, c = params
                (self.joint.add if name == "Join" else self.joint.discard)((min(a, b), max(a, b), c))
        if any(m >= self.n_m for (m, _) in self.arb.bound):
            raise Mismatch(f"{what}: the arbiter has bound a machine that is not on the roster")
        if not self.arb.joint <= self.joint:
            raise Mismatch(f"{what}: the arbiter takes {sorted(self.arb.joint - self.joint)} for joined, which the "
                           f"site's table does not say")
        A = self.alpha()
        for t in sorted(M.tuples(M.S, "valid") - A["valid"]):    # overtaken: by an attestation, or by a later epoch
            if not M.apply("RealLapse", t):
                raise Mismatch(f"{what}: grant {t} is in use although it is no longer valid")
        for t in sorted(A["rest"] - M.tuples(M.S, "rest")):      # (a grant that was void from its birth changed nothing)
            if not M.apply("Settle", t):
                raise Mismatch(f"{what}: {t[0]} is at rest for {t[1]} by the clock, and is not by the model")
        for t in sorted(A["wit"] - M.tuples(M.S, "wit")):        # a sight that the arbiter would act on from now on
            if not M.apply("MakeWitness", t):
                raise Mismatch(f"{what}: the arbiter would act on a sight of {t[0]}'s absence from {t[1]}, although "
                               f"the machine is in the cell or not at rest for it")
        for r, lose in LOSS.items():                             # messages that are gone or stale
            for t in M.tuples(M.S, r) - A[r]:
                M.apply(lose, t)
        want = M.pack(A)
        for r in model.REL:
            if r != "newer" and M.bits(M.S, r) != M.bits(want, r):
                more, less = M.tuples(want, r) - M.tuples(M.S, r), M.tuples(M.S, r) - M.tuples(want, r)
                raise Mismatch(f"{what}: `{r}` differs: the kernel has {sorted(more)} beyond the model, "
                               f"the model has {sorted(less)} beyond the kernel")
        if explore.GUARDS[M.G] != GUARD[self.arb.guard]:
            raise Mismatch(f"{what}: guard {self.arb.guard} in the kernel, {explore.GUARDS[M.G]} in the model")
        for c in range(self.n_c):
            inside = [m for m in range(self.n_m) if c in self.occ[m]]
            if any((a, b, c) not in self.joint for a, b in itertools.combinations(inside, 2)):
                raise Mismatch(f"{what}: two incompatible stopping envelopes in cell {c}")
        self.checks += 1
        if self.checks % self.INV_EVERY == 0:
            self.invariant(what)

    def invariant(self, what: str) -> None:
        """The proved invariant, evaluated on the model state. M is moved by the model's own actions only, so this
        can fail only if the proof or its finite reading here is wrong: it is evaluated now and then, and at the
        end of every run. (S1 itself is read off the world after every event, above.)"""
        for name, f in self.M.invs.items():
            if not f(self.M.S, self.M.G):
                raise Mismatch(f"{what}: the invariant's conjunct '{name}' is false on the model state")

    def send(self, sender: int, msgs: list, keep: float | None = None) -> list:
        """Post what a process sends (its times put on the line of true time first) and return it as posted."""
        if sender in self.mute:
            return []
        p = self.p
        msgs = self.true(sender, msgs) if sender in self.shift else msgs
        self.bag += msgs
        for msg in msgs:            # what can do harm late is kept more often: authority, and evidence that takes it away
            k = keep if keep is not None else 0.3 if isinstance(msg, p.Witness | p.Attest) else 0.15
            if self.rng.random() < k:
                self.kept.append(msg)
        return msgs

    def reserve(self):
        """An identifier of the model instance for the next grant, or None. An identifier is used again when its
        grant has ended everywhere and the network has dropped the last copies of it (the oldest first, and only
        when identifiers run short: old copies are part of the schedule)."""
        if len(self.free) <= 1:
            kept = {gid for g in self.gates.values() for (gid, _) in g.held}
            done = sorted((expiry, gid) for gid, (_, _, expiry, _) in self.issued.items()
                          if self.t >= expiry and gid not in kept)
            done = [gid for _, gid in done[:4]]
            if done:
                for store in (self.bag, self.kept):
                    store[:] = [msg for msg in store if getattr(msg, "gid", None) not in done]
                self.check(f"t={self.t} the last copies of grants that have ended are dropped", [])
                for gid in done:
                    m, cells, _, _ = self.issued.pop(gid)
                    for c in cells:
                        end = self.ends.get((m, c), {}).pop(gid, 0)
                        self.ended[(m, c)] = max(self.ended.get((m, c), 0), end)
                    self.free.append(self.ids.pop(gid))
        if not self.free:
            return None
        self.free.remove(mid := self.rng.choice(self.free))
        return mid

    def issue(self, msgs: list, mid) -> bool:
        """Book-keeping of the truth when the arbiter issues something: the identifier, the validity."""
        used = False
        for msg in msgs:
            if isinstance(msg, self.p.Grant):
                used = True
                self.ids[msg.gid] = mid
                self.issued[msg.gid] = (msg.to, tuple(msg.seen), msg.expiry, dict(msg.seen))
                for c in msg.seen:
                    if self.fresh(msg.to, msg.gid, msg.seen, c):     # (else it is void from its birth)
                        self.ends.setdefault((msg.to, c), {})[msg.gid] = msg.expiry
        if not used and mid is not None:
            self.free.append(mid)
        return used

    # ---- time ---------------------------------------------------------------------------------------------------
    def tick(self, to: int | None = None, arb_skew: int | None = None) -> None:
        M, rng = self.M, self.rng
        was = self.t
        # ... never past the instant by which a machine that is still braking must stand (the gate contract: at
        # rest for a cell within the brake time after its last authority for it ended)
        stand = [self.t_end(m, c) + self.cfg.brake for m in range(self.n_m) for c in self.occ[m] - self.body[m]]
        self.t = min([self.next_time() if to is None else to, *[x for x in stand if x > self.t]])
        if self.arb.guard == "open":
            self.open_time += self.t - was
        for who in self.skew:                                    # the error of a clock changes as it likes, within eps
            if rng.random() < 0.5:
                self.skew[who] = self.new_skew(who)
        if arb_skew is not None:
            self.skew[ARB] = arb_skew
        claims: list = []
        for m in range(self.n_m):                                # every gate reads its clock
            self.gates[m].expire(self.clock(m))
        A = self.alpha()
        claims += [("Forget", t, False) for t in sorted(M.tuples(M.S, "usable") - A["usable"])]
        claims += [("RealLapse", t, False) for t in sorted(M.tuples(M.S, "valid") - A["valid"])]
        for m in range(self.n_m):                                # braking: the envelope comes back to the body,
            for c in sorted(self.occ[m] - self.body[m]):         # at the latest when the brake time has passed
                if any(u[0] == m and u[1] == c for u in A["usable"]):
                    continue
                due = self.t >= self.t_end(m, c) + self.cfg.brake
                if due or rng.random() < 0.06:
                    if rng.random() < 0.5:
                        if not due:                              # seen on its way: a true sight from before the horizon
                            self.look(m)
                        self.body[m].add(c)
                        if due:                                  # at the last instant it stands: seen where it stands
                            self.look(m)
                        claims.append(("Move", (m, c), False))
                    else:
                        self.occ[m].discard(c)
                        claims.append(("Retreat", (m, c), False))
        A = self.alpha()
        claims += [("Settle", t, False) for t in sorted(A["rest"] - M.tuples(M.S, "rest"))]
        msgs, own = self.arb.tick(self.clock(ARB))
        self.send(ARB, msgs)
        self.check(f"t={self.t} tick", claims + own)

    # ---- the hostile schedule -----------------------------------------------------------------------------------
    def deliver(self) -> None:
        p, rng = self.p, self.rng
        if self.kept and (not self.bag or rng.random() < 0.2):
            msg = rng.choice(self.kept)                          # an old copy, once more
        elif self.bag:
            k = rng.randrange(len(self.bag))
            msg = self.bag[k]
            if rng.random() >= 0.15:                             # otherwise the copy stays: it will come again
                self.bag.pop(k)
        else:
            return
        msgs, claims = [], []
        if msg.to == ARB:
            now = self.clock(ARB)
            if isinstance(msg, p.Attest):
                msgs, claims = self.arb.on_attest(msg)
            elif isinstance(msg, p.Witness):
                msgs, claims = self.arb.on_witness(self.local(ARB, msg), now)
            elif isinstance(msg, p.Register):
                msgs, claims = self.arb.on_register(msg)
            self.send(ARB, msgs)
        elif msg.to in self.gates and msg.to not in self.mute:
            g, now = self.gates[msg.to], self.clock(msg.to)
            if isinstance(msg, p.Grant):
                msgs, claims = g.on_grant(self.local(msg.to, msg), now)
            elif isinstance(msg, p.RegisterCall):
                msgs, claims = g.on_register_call(msg, self.occ[msg.to])
            self.send(msg.to, msgs)
        self.check(f"t={self.t} deliver {type(msg).__name__} to {msg.to}", claims)

    def sight(self, who: int, k: int) -> tuple:
        """What `who` can report about machine k: a fresh look, or one that it kept from earlier. (cells, the time
        of the look on its own clock)"""
        rng = self.rng
        old = [s for s in self.sights if s[0] == who and s[1] == k]
        if old and rng.random() < 0.5:
            return rng.choice(old)[2:]
        return tuple(x for x in range(self.n_c) if x not in self.body[k] and rng.random() < 0.8), self.clock(who)

    def look(self, k: int) -> None:
        """A sensor's report about machine k, kept for a later use."""
        rng = self.rng
        who = rng.choice([x for x in [ARB, *range(self.n_m)] if x != k])
        self.sights.append((who, k, tuple(x for x in range(self.n_c) if x not in self.body[k] and rng.random() < 0.8),
                            self.clock(who)))
        if len(self.sights) > self.SIGHTS:
            self.sights.pop(rng.randrange(len(self.sights)))

    def witness(self, who: int, k: int) -> None:
        """An observer's sight of machine k, told to the arbiter: a gate's sensor (over the network: `check` makes
        it a witness of the model when the arbiter would act on it), or the site's own (at once: a witness of the
        model now, where the arbiter acts on it)."""
        p = self.p
        cells, since = self.sight(who, k)
        if who != ARB:
            self.send(who, [p.Witness(ARB, k, cells, since)])
            return self.check(f"t={self.t} {who} reports its sight of {k}", [])
        made = [("MakeWitness", (k, c), False) for c in cells if self.arb.cooled(k, c, since)]
        _, claims = self.arb.on_witness(p.Witness(ARB, k, cells, since), self.clock(ARB))
        return self.check(f"t={self.t} the site's own sensor reports on {k}", made + claims)

    def eager(self) -> None:
        """Observers that do not wait: right after the clocks have been read, a gate reports what it sees and the
        site reads its own sensor. A rule that lets a witness count an instant too early is met at that instant."""
        rng = self.rng
        for m in range(self.n_m):
            if rng.random() < 0.15:
                self.witness(m, rng.choice([x for x in range(self.n_m) if x != m]))
        if rng.random() < 0.15:
            self.witness(ARB, rng.randrange(self.n_m))

    def purpose(self):
        """A planner that wants something: of what its gate and the world let it do now, it does one thing, in the
        order in which a job goes (reach in, move in, leave the cell behind, attest for it, ask for more). Returns
        (event, machine, the cell it is about)."""
        rng, arb = self.rng, self.arb
        m = rng.randrange(self.n_m)
        g, occ, body = self.gates[m], self.occ[m], self.body[m]
        usable = {c for (_, c) in g.held}
        mine = {c for c in range(self.n_c) if (m, c) in arb.bound}
        todo = [("expand", c) for c in sorted(usable - occ)] * 4 + [("move", c) for c in sorted(occ - body)] * 4
        if len(body) > 1:
            todo += [("retreat", c) for c in sorted(body)]
        asked = {c for k, cs, expiry, _ in self.issued.values() if k == m and self.t < expiry for c in cs}
        todo += [("attest", c) for c in sorted((mine - asked | self.left[m]) - occ)] * 2       # not what it waits for
        free = [c for c in range(self.n_c) if (m, c) not in arb.bound and not arb.in_the_way(m, c)]
        todo += [("request", c) for c in free] * 2
        if not todo:
            return None
        what, about = rng.choice(todo)
        return what, m, about

    def step(self) -> None:
        p, rng, arb = self.p, self.rng, self.arb
        if len(self.kept) > self.KEPT:                           # the network cannot keep everything for ever
            self.kept.pop(rng.randrange(len(self.kept)))
            self.check(f"t={self.t} an old copy is dropped", [])
        what = rng.choices(list(self.WEIGHTS), weights=list(self.WEIGHTS.values()))[0]
        c = rng.randrange(self.n_c)
        at = f"t={self.t}"
        m = about = None
        if what == "purpose":
            wanted = self.purpose()
            if wanted is None:
                return None
            what, m, about = wanted

        def pick(cells):                                         # a cell for which the event means something
            if about is not None:
                return about
            cells = sorted(cells)
            return rng.choice(cells) if cells and rng.random() < 0.85 else c

        def life() -> int:                                       # the longest, any, a short one, or too short to be granted
            return rng.choice([self.cfg.max_life + 500, rng.randint(120, 3000), rng.randint(400, 2500),
                               rng.randint(120, 900), rng.randint(40, 110)])

        if what == "tick":
            self.tick()
            return self.eager()
        if what == "deliver":
            return self.deliver()
        if what == "lose":
            for store in (self.bag, self.kept):
                if store and rng.random() < 0.7:
                    store.pop(rng.randrange(len(store)))
            return self.check(f"{at} messages are lost", [])
        if what == "look":
            return self.look(rng.randrange(self.n_m))
        if what == "observe":                                    # the site's own sensor
            return self.witness(ARB, rng.randrange(self.n_m))
        if what == "restart":
            _, claims = arb.restart(self.clock(ARB))
            return self.check(f"{at} the arbiter restarts without its journal", claims)
        if what == "arb_stop":    # the arbiter's process stops and starts again: its snapshot, on the same clock
            snap = json.loads(json.dumps(arb.snapshot()))
            self.arb = p.Arbiter.restored(self.cfg, range(self.n_m), range(self.n_c), snap)
            return self.check(f"{at} the arbiter starts again with its journal", [])
        if what == "arb_boot":    # ... or its computer does: the snapshot, and another clock
            snap = json.loads(json.dumps(arb.snapshot()))
            self.shift[ARB], self.skew[ARB] = rng.randrange(self.SHIFT), self.new_skew(ARB)
            self.sights = [x for x in self.sights if x[0] != ARB]      # its sensor's reports were timed by the old clock
            self.arb = p.Arbiter.restored(self.cfg, range(self.n_m), range(self.n_c), snap, self.clock(ARB))
            return self.check(f"{at} the arbiter's computer starts again: its journal, another clock", [])
        if what == "join":        # the site joins two machines somewhere
            a, b = rng.sample(range(self.n_m), 2)
            held = [x for x in range(self.n_c) if (a, x) in arb.bound]
            cells = [rng.choice(held)] if held and rng.random() < 0.7 else rng.sample(range(self.n_c), rng.choice([1, 2]))
            _, claims = arb.join(a, b, cells)
            return self.check(f"{at} {a} and {b} are joined in {cells}", claims)
        if what == "part":        # ... or parts them
            if self.joint and rng.random() < 0.85:
                a, b, cell = rng.choice(sorted(self.joint))
                cells = [cell]
            else:
                a, b = rng.sample(range(self.n_m), 2)
                cells = rng.sample(range(self.n_c), rng.choice([1, 2]))
            _, claims, _ = arb.part(a, b, cells)
            return self.check(f"{at} {a} and {b} are parted in {cells}", claims)
        if what == "ambush":      # the longest grant from a clock that runs fast, then at once a restart on one that runs slow
            mid = self.reserve()
            if mid is None or arb.guard != "open":
                if mid is not None:
                    self.free.append(mid)
                return None
            self.tick(self.t + 1, self.cfg.eps)
            m = rng.randrange(self.n_m)
            cells = [pick({x for x in range(self.n_c) if not any((a, x) in arb.bound for a in range(self.n_m) if a != m)})]
            msgs, claims, _ = arb.request(m, cells, self.cfg.max_life, self.clock(ARB))
            granted = self.issue(self.send(ARB, msgs), mid)
            self.check(f"t={self.t} {m} asks for {cells} for the longest time", claims)
            if not granted:
                return None
            for _ in range(rng.choice([0, 1, 2])):
                self.deliver()
            self.tick(self.t + rng.choice([1, 1, 5, 20]), -self.cfg.eps)
            _, claims = arb.restart(self.clock(ARB))
            return self.check(f"t={self.t} the arbiter restarts without its journal", claims)
        if what == "stranger":                                   # a machine that is not on the roster registers
            if arb.guard != "open":
                self.send(self.n_m + 96, [p.Register(ARB, self.n_m + 96, arb.epoch, ())], keep=0.5)
            return None
        if m is None:
            m = rng.randrange(self.n_m)
        g, now = self.gates[m], self.clock(m)
        if what in ("reboot", "gate_boot"):   # the gate's process starts again with what it kept: on the same clock,
            kept = json.loads(json.dumps(g.durable()))           # or - its computer has started again - on another
            claims = [("Forget", (m, cell, gid), False) for (gid, cell) in g.held]
            if what == "gate_boot":
                self.shift[m], self.skew[m] = rng.randrange(self.SHIFT), self.new_skew(m)
                self.sights = [x for x in self.sights if x[0] != m]
            self.gates[m] = p.Gate.restored(self.cfg, m, kept)
            return self.check(f"{at} the gate of {m} starts again" + (": another clock" if what == "gate_boot" else ""),
                              claims)
        if what == "mute":
            (self.mute.discard if m in self.mute else self.mute.add)(m)
            return None
        if what == "register":                                   # a gate answers a call once more, late
            if g.epoch == arb.epoch and g.epoch > 0:
                self.send(m, [p.Register(ARB, m, g.epoch, tuple(sorted(self.occ[m])))])
            return None
        if what == "request":                                    # a planner asks for cells, any cells
            mid = self.reserve()
            if mid is None:
                return None
            cells = [about] if about is not None else rng.sample(range(self.n_c), rng.choice([1, 1, 2]))
            if m not in self.mute and rng.random() < 0.6:        # ... through its gate, which first says its
                again = {x: g.said[x] for x in cells if g.said.get(x, 0)}       # attestations for these cells again
                self.check(f"{at} {m} says its attestations for {cells} again",
                           arb.on_attest(p.Attest(ARB, m, g.epoch, again))[1])
            msgs, claims, _ = arb.request(m, cells, life(), self.clock(ARB))
            self.issue(self.send(ARB, msgs), mid)
            return self.check(f"{at} {m} asks for {cells}", claims)
        if what == "attest":
            mine = {x for x in range(self.n_c) if (m, x) in arb.bound} - self.occ[m]
            cells = [pick(mine)] if about is not None or rng.random() < 0.7 else rng.sample(range(self.n_c), 2)
            held = sorted((cell, gid) for (gid, cell) in g.held if cell in cells and cell not in self.occ[m])
            msgs, claims = g.attest(cells, self.occ[m])
            if g.epoch != arb.epoch:      # said to an arbiter that is no more: for the present one it was never said,
                claims = [("Forget", (m, cell, gid), False) for cell, gid in held]      # and the gate has dropped grants
            self.left[m] -= set(cells)
            self.send(m, msgs)
            return self.check(f"{at} {m} attests for {cells}", claims)
        if what == "witness":                                    # a gate's sensor
            return self.witness(m, rng.choice([x for x in range(self.n_m) if x != m]))
        # ---- the drives: whatever the planner wants, as far as the gate lets it -----------------------------------
        if what == "expand":
            c = pick({cell for (_, cell) in g.held} - self.occ[m])
            gid = g.usable(c, now)
            if gid is not None and c not in self.occ[m]:
                self.occ[m].add(c)
                return self.check(f"{at} {m} reaches into {c}", [("Expand", (m, c, gid), False)])
        if what == "move":
            c = pick(self.occ[m] - self.body[m])
            if c in self.occ[m] and c not in self.body[m]:
                self.look(m)                                     # whoever looks now sees the cell free
                self.body[m].add(c)
                return self.check(f"{at} {m} moves into {c}", [("Move", (m, c), False)])
        if what == "body_leave":
            c = pick(self.body[m])
            at_rest = self.t >= self.t_end(m, c) + self.cfg.brake
            if c in self.body[m] and len(self.body[m]) > 1 and not at_rest:
                self.body[m].discard(c)
                return self.check(f"{at} the body of {m} leaves {c}", [("BodyLeave", (m, c), False)])
        if what == "retreat":
            c = pick(self.occ[m])
            if c in self.occ[m] and (c not in self.body[m] or len(self.body[m]) > 1):
                self.occ[m].discard(c)
                self.body[m].discard(c)
                self.left[m].add(c)
                return self.check(f"{at} {m} leaves {c}", [("Retreat", (m, c), False)])
        return None


def load(source: str | None):
    """The kernel as written, or the kernel compiled from a changed text."""
    if source is None:
        return protocol
    proto = types.ModuleType("protocol_mutant")
    sys.modules["protocol_mutant"] = proto
    exec(compile(source, "protocol_mutant", "exec"), proto.__dict__)   # noqa: S102 - this file's own mutants
    return proto


def run(job: tuple):
    seed, steps, source = job
    sim = Sim(seed, load(source))
    err = None
    try:
        for _ in range(steps):
            sim.step()
        sim.invariant("the end of the run")
    except Mismatch as e:
        err = str(e)
    except Exception as e:  # noqa: BLE001 - a kernel that falls over has left the model, too
        err = f"t={sim.t} the run fell over: {type(e).__name__}: {e}"
    return seed, err, sim.M.fired, sim.log[-8:] if err else [], sim.t, sim.open_time


# ---- rules that a random schedule meets too seldom, as direct checks ----------------------------------------------
def review_schedules(proto) -> dict[str, tuple[str, bool]]:
    """key -> (what must hold, whether it holds of this kernel). True time is written t; a clock that runs fast
    reads t + eps, one that runs slow t - eps."""
    P = proto
    cfg = P.Config(eps=50, brake=400, max_life=2500, register_wait=600)
    e, out = cfg.eps, {}
    stand = {0: {0}, 1: {1}, 2: {2}}

    def arbiter(now: int = 0):
        return P.Arbiter(cfg, range(3), range(5), stand, now)

    def plain(doc):                                              # as it comes back from a disk
        return json.loads(json.dumps(doc))

    # a grant from a clock that runs fast, a restart read off one that runs slow, the wait read off one that runs fast
    arb = arbiter(0 + e)
    expiry = arb.request(0, [3], cfg.max_life, 0 + e)[0][0].expiry
    arb.restart(1 - e)
    early = False
    for t in range(expiry - 3 * e, expiry):                      # true times at which that grant is still valid
        a = copy.deepcopy(arb)
        a.tick(t + e)
        early = early or a.guard != "waitTime"
    out["wait"] = ("after a lost journal the site stays closed for as long as a grant of the old arbiter is valid", not early)

    # the start of the site read off a clock that runs slow, a sight timed by one that runs fast
    arb = arbiter(0 - e)
    first = next((t for t in range(3 * cfg.brake) if arb.cooled(0, 0, t + e)), None)
    out["start"] = ("a sight of a machine counts only from the brake time after the start of the site",
                    first is not None and first >= cfg.brake)

    # machines that are not on the roster register; an answer to an earlier arbiter's call
    arb = arbiter()
    arb.restart(10)
    arb.tick(arb.wait_until)
    ok = arb.guard == "waitRegister"
    arb.on_register(P.Register(P.ARB, 1, arb.epoch, (1,)))
    arb.on_register(P.Register(P.ARB, 7, arb.epoch, ()))
    arb.on_register(P.Register(P.ARB, 8, arb.epoch, (4,)))
    arb.tick(arb.wait_until + 1)
    out["roster"] = ("the site stays closed until every machine on the roster has answered, whoever else registers",
                     ok and arb.guard == "waitRegister" and all(m in (0, 1, 2) for m, _ in arb.bound))
    arb.on_register(P.Register(P.ARB, 0, arb.epoch - 1, (4,)))
    out["answer"] = ("a gate's answer to an earlier arbiter's call is not taken",
                     (0, 4) not in arb.bound and 0 not in arb.heard)

    # a sight from before the freeze horizon, used after it; one from the future; one from before a later grant
    arb = arbiter()
    h = arb.bound[(0, 0)] + cfg.brake + e
    _, early = arb.on_witness(P.Witness(P.ARB, 0, (0,), h - 1), h + 700)
    ok = not early and (0, 0) in arb.bound
    _, late = arb.on_witness(P.Witness(P.ARB, 0, (0,), h), h + 700)
    out["since"] = ("a sight counts from the time of its oldest ray, not from the time of its use",
                    ok and len(late) == 1 and (0, 0) not in arb.bound)
    _, claims = arb.on_witness(P.Witness(P.ARB, 1, (1,), h + 5), h)
    out["future"] = ("a sight timed later than the arbiter's clock reads is not acted on", not claims and (1, 1) in arb.bound)
    arb.request(2, [2], 500, h)                                  # authority for the cell again, after the sight
    _, claims = arb.on_witness(P.Witness(P.ARB, 2, (2,), h), h + 5000)
    out["newer"] = ("a sight from before a later grant is not acted on", not claims and (2, 2) in arb.bound)
    arb = arbiter()
    long = arb.request(0, [3], 2000, 0)[0][0].expiry
    arb.request(0, [3], 500, 10)                                 # a shorter grant, later
    _, claims = arb.on_witness(P.Witness(P.ARB, 0, (3,), long + cfg.brake + e - 1), long + 5000)
    out["shorter"] = ("the end of a machine's authority for a cell is that of the grant that lives longest",
                      not claims and arb.cooled(0, 3, long + cfg.brake + e))

    # lifetimes that are no lifetimes
    arb = arbiter()
    bad = [arb.request(0, [3], life, 0)[0] for life in (float("nan"), float("inf"), 0, -5, 2 * e, True, 300.0, "300", None)]
    good = arb.request(0, [3], 2 * e + 1, 0)[0]
    long = arb.request(1, [4], 10 ** 9, 0)[0]
    out["life"] = ("a lifetime is a whole number above 2 eps, and no grant lives longer than max_life",
                   not any(bad) and len(good) == 1 and good[0].expiry == 2 * e + 1
                   and len(long) == 1 and long[0].expiry == cfg.max_life)

    # a message for another machine
    g = P.Gate(cfg, 0)
    g.on_grant(P.Grant(1, (0, 1), 2000, {3: 0}), 0)
    out["addressee"] = ("a gate acts only on what is addressed to it", g.usable(3, 0) is None)

    # a gate starts again
    g = P.Gate(cfg, 0)
    g.on_grant(P.Grant(0, (0, 1), 2000, {3: 0, 4: 0}), 0)
    g.attest([3], {4})                                           # out of cell 3: what was issued for it before is void
    ok = g.usable(4, 0) is not None
    h = P.Gate.restored(cfg, 0, plain(g.durable()))
    h.on_grant(P.Grant(0, (0, 1), 2000, {3: 0}), 1)              # issued before that attestation
    out["reboot"] = ("a gate that starts again holds nothing, and still knows what it has attested",
                     ok and h.usable(4, 1) is None and h.usable(3, 1) is None and h.said == {3: 1} and h.epoch == g.epoch)

    # epochs at a gate
    g = P.Gate(cfg, 0)
    g.on_register_call(P.RegisterCall(0, 2), set())              # the gate hears of epoch 2
    g.on_grant(P.Grant(0, (1, 5), 2000, {3: 0}), 0)              # a grant of epoch 1
    out["earlier"] = ("a gate takes no grant of an epoch earlier than the latest it has heard of", g.usable(3, 0) is None)
    g = P.Gate(cfg, 0)
    g.on_grant(P.Grant(0, (0, 1), 2000, {3: 0, 4: 0}), 0)
    g.attest([3], {4})
    g.on_grant(P.Grant(0, (1, 1), 2000, {3: 0}), 1)              # a later arbiter's grant: it has acted on no attestation
    out["later"] = ("a gate that hears of a later epoch drops what it holds and starts its numbers again",
                    g.epoch == 1 and g.said == {} and g.usable(4, 1) is None and g.usable(3, 1) == (1, 1))

    # machines that are joined in a cell
    arb = arbiter()
    refused = arb.request(1, [0], 500, 0)[2] is not None         # machine 0 stands on cell 0
    arb.join(0, 1, [0])
    let_in = len(arb.request(1, [0], 500, 0)[0]) == 1
    _, claims, kept = arb.part(0, 1, [0])                        # both are bound there now
    out["joint"] = ("joined machines do not block one another in their cell, keep every other machine out of it, and "
                    "are not parted while both are bound in it",
                    refused and let_in and not claims and kept == [0] and arb.request(2, [0], 500, 1)[2] is not None)
    arb = arbiter()
    arb.restart(5)
    arb.join(0, 1, [3])
    _, claims, kept = arb.part(0, 1, [3])
    out["closed"] = ("machines are not parted while the site is closed", not claims and kept == [3])

    # the arbiter finds its journal again: on the same clock, and on another one
    arb = arbiter(1000)
    arb.request(0, [3], 2000, 1000)
    arb.join(1, 2, [4])
    arb.on_attest(P.Attest(P.ARB, 1, 0, {4: 1}))
    snap = plain(arb.snapshot())
    same = P.Arbiter.restored(cfg, range(3), range(5), snap)
    ok = vars(same) == vars(arb)
    late = 900_000                                               # the other clock reads far later than the first
    other = P.Arbiter.restored(cfg, range(3), range(5), snap, late)
    # (a grant issued by a clock that ran eps fast, read here by one that runs eps slow)
    h = late + cfg.max_life + 2 * e + cfg.brake + e
    out["restored"] = ("an arbiter that finds its journal again on another clock takes whatever was issued before for "
                       "valid as long as it can be", ok and other.seen == arb.seen and other.joint == arb.joint
                       and set(other.bound) == set(arb.bound) and not other.cooled(0, 3, h - 1) and other.cooled(0, 3, h)
                       and not other.cooled(1, 1, h - 1))
    return out


def keeps(proto, key: str) -> bool:
    """Whether the rule of one direct check holds of this kernel."""
    try:
        return review_schedules(proto)[key][1]
    except Exception:  # noqa: BLE001 - a kernel that falls over on the schedule does not keep its rule
        return False


# the kernel broken in one place: (what is broken, [(the text in kernel.py, its replacement), ...], the direct
# check that must fail on it, if there is one)
ACTS = "return now < expiry - self.cfg.eps"
TAKES = "if msg.to != self.me or msg.gid[0] < self.epoch:"
ENTER = "self.epoch, self.said, self.held = epoch, {}, {}"
END = "self.bound[(m, c)] = max(self.bound.get((m, c), expiry), expiry)"
COOLED = "return end is not None and at >= end + self.cfg.brake + self.cfg.eps"
START = "self.bound = {(m, c): now + cfg.eps for m, cs in standing.items() for c in cs}"
WAIT = 'self.guard, self.wait_until = "waitTime", now + self.cfg.max_life + 3 * self.cfg.eps'
ANSWER = 'if msg.epoch != self.epoch or self.guard != "waitRegister" or msg.machine not in self.machines:'
PART = 'if self.guard == "open" and not ((m, c) in self.bound and (n, c) in self.bound):'
LIFE = " \\\n                or not isinstance(life, int) or isinstance(life, bool) or life <= 2 * self.cfg.eps:"
MUTATIONS = [
    ("a gate acts on a grant until its expiry on its own clock, with no allowance for the clocks",
     [(ACTS, "return now < expiry")], None),
    ("a gate acts on a grant past its validity",
     [(ACTS, "return now < expiry + 4 * self.cfg.eps")], None),
    ("a gate takes what was issued before its attestation was acted on",
     [("if number == self.said.get(c, 0) and self.acts_on(msg.expiry, now):", "if self.acts_on(msg.expiry, now):")], None),
    ("a gate attests for a cell it is in",
     [("cells = [c for c in sorted(set(cells)) if c not in occ]", "cells = sorted(set(cells))")], None),
    ("a gate attests without dropping what it holds",
     [("            for key in [k for k in self.held if k[1] == c]:\n                del self.held[key]\n", "")], None),
    ("a gate that starts again has forgotten the numbers of its attestations",
     [('gate.said = {c: number for c, number in kept["said"]}', "gate.said = {}")], "reboot"),
    ("a gate acts on a grant that is addressed to another machine",
     [(TAKES, "if msg.gid[0] < self.epoch:")], "addressee"),
    ("a gate takes a grant of an earlier epoch",
     [(TAKES, "if msg.to != self.me:")], "earlier"),
    ("a gate keeps its attestation numbers into a later epoch",
     [(ENTER, "self.epoch, self.held = epoch, {}")], "later"),
    ("a gate keeps what an earlier arbiter issued into a later epoch",
     [(ENTER, "self.epoch, self.said = epoch, {}")], "later"),
    ("a grant is issued for a cell that another machine is bound in",
     [("if any(self.in_the_way(m, c) for c in cells):", "if False:")], None),
    ("a lifetime that is no whole number above 2 eps is taken",
     [(LIFE, ":")], "life"),
    ("a grant does not move the end of the machine's authority for the cell",
     [(END, "self.bound.setdefault((m, c), expiry)")], "newer"),
    ("a shorter grant moves the end of the machine's authority for the cell back",
     [(END, "self.bound[(m, c)] = expiry")], "shorter"),
    ("an attestation is acted on in any epoch",
     [("if msg.epoch != self.epoch or msg.machine not in self.machines:\n            return [], claims\n"
       "        for c, number in msg.said.items():",
       "if msg.machine not in self.machines:\n            return [], claims\n        for c, number in msg.said.items():")], None),
    ("a repeated attestation is acted on",
     [("if c in self.cells and number > self.seen.get((msg.machine, c), 0):", "if c in self.cells:")], None),
    ("a witness counts before the machine's authority has ended",
     [(COOLED, "return end is not None and at >= end - 9")], None),
    ("a witness counts from the end of the machine's authority, with no brake time",
     [(COOLED, "return end is not None and at >= end + self.cfg.eps")], None),
    ("a witness's freeze horizon has no allowance for the clocks",
     [(COOLED, "return end is not None and at >= end + self.cfg.brake")], None),
    ("a witness: the time of its use is compared, not the time of the sight",
     [("if self.cooled(msg.machine, c, msg.since):", "if self.cooled(msg.machine, c, now):")], "since"),
    ("a sight timed later than the arbiter's clock reads is acted on",
     [("        if msg.since > now:\n            return [], claims", "        if False:\n            return [], claims")], "future"),
    ("the start of the site is read off the clock with no allowance for it",
     [(START, START.replace("now + cfg.eps", "now"))], "start"),
    ("no wait for the earlier grants after a lost journal",
     [(WAIT, 'self.guard, self.wait_until = "waitTime", now')], "wait"),
    ("after a lost journal the arbiter waits max_life + 2 eps (clocks whose error does not change)",
     [(WAIT, 'self.guard, self.wait_until = "waitTime", now + self.cfg.max_life + 2 * self.cfg.eps')], "wait"),
    ("the site reopens without binding the machines that did not answer",
     [("                    claims += self._bind(m, self.cells)\n", "                    self.heard.add(m)\n")], None),
    ("the site reopens when as many machines have answered as the roster is long, whoever they are",
     [("if all(m in self.heard for m in self.machines):", "if len(self.heard) >= len(self.machines):"),
      (ANSWER, 'if msg.epoch != self.epoch or self.guard != "waitRegister":')], "roster"),
    ("a gate's answer to an earlier arbiter's call is taken",
     [(ANSWER, 'if self.guard != "waitRegister" or msg.machine not in self.machines:')], "answer"),
    ("two machines are parted in a cell that both are bound in",
     [(PART, 'if self.guard == "open":')], "joint"),
    ("two machines are parted while the site is closed",
     [(PART, "if not ((m, c) in self.bound and (n, c) in self.bound):")], "closed"),
    ("an arbiter whose computer has started again takes the clocks' errors once, not twice",
     [("late = now + cfg.max_life + 2 * cfg.eps", "late = now + cfg.max_life + cfg.eps")], "restored"),
    ("an arbiter whose computer has started again reads the old times off its new clock",
     [("            arb.bound = dict.fromkeys(arb.bound, late)\n", "")], "restored"),
]


def mutate(source: str, pairs: list) -> str | None:
    for old, new in pairs:
        if source.count(old) != 1:
            return None
        source = source.replace(old, new)
    return source


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0, help="the first seed")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mutant-seeds", type=int, default=0, help="seeds per broken kernel (default: as --seeds)")
    ap.add_argument("--no-mutations", action="store_true")
    ap.add_argument("--only", default="", help="only the broken kernels whose description contains this")
    args = ap.parse_args()
    t0 = time.time()
    pool = None
    if args.jobs > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(args.jobs)

    def many(jobs):
        return pool.map(run, jobs, chunksize=2) if pool else [run(j) for j in jobs]

    seeds = range(args.seed0, args.seed0 + args.seeds)
    print("the direct checks, on the kernel as written:")
    ok = True
    for what, holds in review_schedules(protocol).values():
        print(f"   {'ok    ' if holds else 'FAILED'} {what}")
        ok = ok and holds

    res = many([(s, args.steps, None) for s in seeds])
    bad = [r for r in res if r[1]]
    fired = set().union(*(r[2] for r in res))
    per_run = {a: statistics.mean(r[2].get(a, 0) for r in res) for a in sorted(fired)}
    every = {name.split(":")[0].split("(")[0] for name in model.actions()}
    span = statistics.median(r[4] for r in res) / 1000
    opened = sum(r[5] for r in res) / max(1, sum(r[4] for r in res))
    print(f"the kernel as written: {args.seeds} runs of {args.steps} events (in the median a run covers {span:.1f} s of "
          f"the site's time; the site is open for {100 * opened:.0f} % of the time); "
          f"runs that left the proved model: {len(bad)}; "
          f"{len(fired)} of {len(every)} actions of the model were performed"
          f"{'' if fired >= every else ' (never: ' + ', '.join(sorted(every - fired)) + ')'}  ({time.time() - t0:.0f} s)",
          flush=True)
    print("   per run, on average: " + ", ".join(f"{a} {n:.0f}" if n >= 10 else f"{a} {n:.1f}" for a, n in per_run.items()))
    for seed, err, _, log, *_ in bad[:5]:
        print(f"   seed {seed}: {err}")
        for line in log:
            print("        ", line)
    ok = ok and not bad and fired >= every

    if not args.no_mutations:
        source = KERNEL.read_text()
        n = args.mutant_seeds or args.seeds
        print("the kernel broken in one place: the runs must leave the proved model, or the schedule written for it must fail")
        for what, pairs, schedule in MUTATIONS:
            if args.only and args.only not in what:
                continue
            broken = mutate(source, pairs)
            if broken is None:
                print(f"   {what:<98} THE TEXT TO REPLACE IS NOT THERE ONCE")
                ok = False
                continue
            res = many([(s, args.steps, broken) for s in seeds[:n]])
            hit = [r for r in res if r[1]]
            # a broken kernel has to be noticed: by the runs, or - where what is broken shows only in a window of
            # one clock error - by the schedule written for it
            line = f"noticed in {len(hit):>4} of {n} runs" if hit else f"in none of {n} runs"
            fails = False
            if schedule is not None:
                fails = not keeps(load(broken), schedule)
                line += "; its direct check fails on it" if fails else "; ITS DIRECT CHECK DOES NOT FAIL ON IT"
                ok = ok and fails
            if not hit and not fails:
                line += "   NOT NOTICED"
            first = hit[0][1].split(": ", 1)[-1] if hit else ""
            print(f"   {what:<98} {line}{'   e.g. ' + first[:120] if hit else ''}", flush=True)
            ok = ok and (bool(hit) or fails)
    print(f"({time.time() - t0:.0f} s)")
    print("RESULT:", "every run of the kernel is a run of the proved model" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
