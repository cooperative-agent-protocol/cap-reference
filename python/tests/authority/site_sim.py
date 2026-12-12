# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""A site in one process: machines that drive between goals under the authority kernel's nodes (RFC-0004).

Every machine has a gate (`GateNode`) and a drive that asks the gate before every step whether the cells its stopping
envelope would touch are its to touch; the site has an arbiter (`ArbiterNode`). Between them is a network that
delays, loses and repeats messages. Every process reads a clock of its own (an offset of hours, a drift). Faults are
put in by time: a machine's computer dies, a link is cut, the arbiter starts again with its journal, on another
clock, or without it; a gate starts again with or without what it kept.

The world is the judge: at every step the cells that each machine's stopping envelope really touches are computed
from where it is and how fast it moves, and no two machines that are not joined may share one (S1). What a run
did is counted: goals reached, time standing for want of authority, messages, and - when a machine has died - how
long its neighbours took to take over the cells it held but was not standing in.

  python3 site_sim.py --machines 3 --seconds 300 --seed 1 --faults crash,cut,arbiter
"""
from __future__ import annotations

import argparse
import copy
import heapq
import json
import math
import random
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

SDK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SDK))

from cap_sdk.authority import kernel, node  # noqa: E402, I001
from cap_sdk.authority.cells import Grid  # noqa: E402
from cap_sdk.authority.journal import Journal  # noqa: E402

ARB = node.ARB
DT = 100                                             # ms of true time per step of the drives
NET = 5                                              # ms per step of the network


class Clock:
    """A process's own clock: true time, a start of its own, a drift; another timeline after a start of its
    computer."""

    def __init__(self, world: World, rng: random.Random, name: str) -> None:
        self.world, self.rng, self.name = world, rng, name
        self.boots = 0
        self.boot()

    def boot(self) -> None:
        self.boots += 1
        self.zero = self.rng.randrange(10 ** 9)
        self.drift = self.rng.uniform(-100e-6, 100e-6)
        self.since = self.world.t

    def ms(self) -> int:
        return self.zero + int((self.world.t - self.since) * (1.0 + self.drift))

    def timeline(self) -> str:
        return f"{self.name}#{self.boots}"


@dataclass
class Machine:
    name: str
    x: float
    y: float
    radius: float                       # the body's circle, with the position's uncertainty
    v_max: float = 1.5                  # m/s
    accel: float = 0.8
    decel: float = 1.0
    react: float = 0.3                  # s from a stop being decided to the brakes biting
    heading: float = 0.0
    v: float = 0.0
    goal: tuple[float, float] | None = None
    alive: bool = True                  # its computer runs
    goals: int = 0
    stood: int = 0                      # ms it stood, wanting to move, for want of authority
    moved: float = 0.0
    gate: node.GateNode | None = None
    clock: Clock | None = None
    journal_dir: str = ""
    last_want: int = -10 ** 9
    last_look: int = -10 ** 9
    route: list = field(default_factory=list)   # the points after the goal
    stuck: int = 0                              # ms it has stood since it last moved, wanting to move
    patience: int = 3000
    detours: int = 0

    def stop_distance(self, v: float) -> float:
        return v * self.react + v * v / (2.0 * self.decel)

    def stop_time_ms(self, v: float) -> int:
        return int(1000 * (self.react + v / self.decel)) + 1


class World:
    def __init__(self, n: int, seed: int, size: tuple[float, float] = (60.0, 40.0), cell: float = 1.0,
                 times: tuple[int, int, int, int] = (100, 3000, 20000, 5000), loss: float = 0.02,
                 delay: tuple[int, int] = (5, 60), tmp: str | None = None, wire: bool = False,
                 ahead_s: float = 8.0) -> None:
        self.rng = random.Random(seed)
        self.wire = wire                                         # every message goes through its bytes on the wire
        self.ahead_s = ahead_s                                   # how far ahead a machine asks for its way
        self.unread = 0
        self.t = 0                                               # true time, ms
        self.size = size
        self.grid = Grid(0.0, 0.0, cell, int(size[0] / cell), int(size[1] / cell))
        names = tuple(f"m{k}" for k in range(n))
        self.setup = node.Setup(names, self.grid, kernel.Config(*times))
        self.loss, self.delay = loss, delay
        self.tmp = tmp or tempfile.mkdtemp(prefix="site_sim_")
        self.net: list = []                                      # (due, n, to, sender, line, msg)
        self._n = 0
        self.cut: dict[str, int] = {}                            # machine -> its link is down until
        self.trace: list[dict] = []
        self.events: list[str] = []
        self.violations: list[str] = []
        self.sent = self.lost = 0
        self.joined: set = set()
        self.arb_clock = Clock(self, self.rng, "site")
        self.arbiter = node.ArbiterNode(self.setup, Journal(f"{self.tmp}/arbiter.json"), self.arb_clock,
                                        record=self.trace.append, epoch=lambda above: max(above + 1, 1 + self.t // 1000))
        self.machines: dict[str, Machine] = {}
        apart, tries = 14.0, 0
        for name in names:                                       # spread out: nobody starts in another's cells
            while True:
                x, y = self.rng.uniform(6, size[0] - 6), self.rng.uniform(6, size[1] - 6)
                if all(math.hypot(x - m.x, y - m.y) > apart for m in self.machines.values()):
                    break
                tries += 1
                if tries % 200 == 0:                             # a full site: closer, but never in another's cells
                    apart = max(8.0, 0.9 * apart)
            m = Machine(name, x, y, radius=2.5)
            m.clock = Clock(self, self.rng, name)
            m.journal_dir = f"{self.tmp}/{name}"
            m.gate = node.GateNode(self.setup, name, Journal(f"{m.journal_dir}/gate.json"), m.clock,
                                   record=self.trace.append)
            self.machines[name] = m

    # ---- the network ---------------------------------------------------------------------------------------------
    def send(self, sender: str, outs: list) -> None:
        for out in outs:
            self.sent += 1
            to = "" if out.to == ARB else self.setup.machines[out.to]
            hop = [x for x in (sender, to) if x]
            if any(self.cut.get(h, 0) > self.t for h in hop) or self.rng.random() < self.loss:
                self.lost += 1
                continue
            for _ in range(2 if self.rng.random() < 0.02 else 1):                # ... or twice
                self._n += 1
                due = self.t + self.rng.randint(*self.delay)
                line, msg = out.line, copy.deepcopy(out.msg)
                if self.wire:
                    got = self._over_the_wire(sender, out)
                    if got is None:
                        self.unread += 1
                        continue
                    line, msg = got.line, got.msg
                heapq.heappush(self.net, (due, self._n, to, sender, line, msg))

    def _over_the_wire(self, sender: str, out: node.Out) -> node.Out | None:
        """What the receiver reads off the bytes that the sender wrote."""
        from cap.v0.core import authority_pb2

        from cap_sdk.authority import codec
        data = codec.encode(self.setup, out).SerializeToString()
        return codec.decode(self.setup, authority_pb2.AuthorityFrame.FromString(data), sender=sender or None)

    def deliver(self) -> None:
        while self.net and self.net[0][0] <= self.t:
            _, _, to, sender, line, msg = heapq.heappop(self.net)
            if to == "":
                index = self.setup.index(sender)
                self.send("", self.arbiter.on_message(index, line, msg))
            else:
                m = self.machines[to]
                if m.alive and self.cut.get(to, 0) <= self.t:
                    self.send(to, m.gate.on_message(line, msg))

    # ---- geometry: what a machine really touches -----------------------------------------------------------------
    def reach(self, m: Machine, v: float, step: bool = False) -> tuple[float, float]:
        """Where its centre comes to rest from speed v. `step`: with the way it goes at that speed until the drive
        decides again."""
        d = m.stop_distance(v) + (v * DT / 1000.0 if step else 0.0)
        return m.x + d * math.cos(m.heading), m.y + d * math.sin(m.heading)

    def envelope(self, m: Machine, v: float, step: bool = False) -> frozenset:
        """The cells of the stopping envelope at speed v: the body's circle swept over the way to a stop."""
        return self.grid.swept([(m.x, m.y), self.reach(m, v, step)], m.radius)

    def ahead(self, m: Machine) -> tuple:
        """The cells it is about to need: its way to the goal, as far as it gets in a few seconds, nearest first."""
        if m.goal is None:
            return ()
        d = math.hypot(m.goal[0] - m.x, m.goal[1] - m.y)
        reach = min(d + 0.5, m.v_max * self.ahead_s + m.stop_distance(m.v_max))
        end = (m.x + reach * math.cos(m.heading), m.y + reach * math.sin(m.heading))

        def along(c: int) -> float:                              # how far along the way the cell lies
            x, y = self.grid.center(c)
            return (x - m.x) * math.cos(m.heading) + (y - m.y) * math.sin(m.heading)

        return tuple(sorted(self.grid.swept([(m.x, m.y), end], m.radius), key=lambda c: (along(c), c)))

    # ---- one step of true time ---------------------------------------------------------------------------------------
    def step(self) -> None:
        for _ in range(DT // NET):                               # the network runs finer than the drives
            self.t += NET
            self.deliver()
        self.send("", self.arbiter.tick())
        for m in self.machines.values():
            if m.alive:
                self.send(m.name, m.gate.tick())
                self.drive(m)
                if self.t - m.last_look >= 1000:
                    m.last_look = self.t
                    self.look(m)
            elif m.v > 0:                                        # a dead computer: the drive's own watchdog brakes
                self.roll(m, max(0.0, m.v - m.decel * DT / 1000.0))
        self.judge()

    def roll(self, m: Machine, v: float) -> None:
        m.v = v
        step = v * DT / 1000.0
        m.x += step * math.cos(m.heading)
        m.y += step * math.sin(m.heading)
        m.moved += step

    def drive(self, m: Machine) -> None:
        gate = m.gate
        if m.goal is None or math.hypot(m.goal[0] - m.x, m.goal[1] - m.y) < 0.5:
            if m.v < 1e-6:
                if m.goal is not None and not m.route:
                    m.goals += 1
                m.goal = m.route.pop(0) if m.route else self.somewhere()
        dist = math.hypot(m.goal[0] - m.x, m.goal[1] - m.y)
        if m.v < 1e-6 and dist > 0.5:                            # it turns on the spot, standing
            m.heading = math.atan2(m.goal[1] - m.y, m.goal[0] - m.x)
        if self.t - m.last_want >= 200:                          # the planner's side: 5 times a second
            m.last_want = self.t
            seen = gate.reading()                                # (the clock is read before the look)
            self.send(m.name, gate.want(self.envelope(m, m.v), self.ahead(m), seen=seen))
        along = (m.goal[0] - m.x) * math.cos(m.heading) + (m.goal[1] - m.y) * math.sin(m.heading)
        wish = min(m.v_max, math.sqrt(2.0 * m.decel * max(0.0, along - 0.3)))    # slow down for the goal
        dt = DT / 1000.0
        slowest = max(0.0, m.v - m.decel * dt)                   # it cannot slow down faster than its brakes do
        tries = sorted({max(slowest, min(m.v + m.accel * dt, wish)), max(slowest, min(m.v, wish)), slowest},
                       reverse=True)
        chosen = slowest                                         # nothing is its to touch: the brakes
        for v in tries:                                          # (its centre goes nowhere off the grid)
            if self.grid.at(*self.reach(m, v, step=True)) is not None \
                    and not gate.admit(self.envelope(m, v, step=True), DT + m.stop_time_ms(v)):
                chosen = v
                break
        if chosen < 1e-6 and wish > 0.05:
            m.stood += DT
            m.stuck += DT
            if m.stuck >= m.patience:                            # the planner's manners: step aside and try again
                m.stuck = 0
                m.patience = int(self.rng.uniform(2000, 5000)) + 1000 * self.setup.index(m.name)
                m.detours += 1
                if len(m.route) < 3:
                    m.route.insert(0, m.goal)
                a = self.rng.uniform(0, 2 * math.pi)
                d = self.rng.uniform(4.0, 9.0)
                m.goal = (min(self.size[0] - 5, max(5.0, m.x + d * math.cos(a))),
                          min(self.size[1] - 5, max(5.0, m.y + d * math.sin(a))))
        elif chosen > 1e-6:
            m.stuck = 0
        self.roll(m, chosen)

    def somewhere(self) -> tuple[float, float]:
        return (self.rng.uniform(5, self.size[0] - 5), self.rng.uniform(5, self.size[1] - 5))

    def look(self, m: Machine, reach: float = 30.0) -> None:
        """Its sensor: around it, the cells in which it sees no body of each other machine."""
        near, seen = None, m.gate.reading()                      # (the clock is read before the look)
        for k in self.machines.values():
            if k is m or math.hypot(k.x - m.x, k.y - m.y) > reach + 10:
                continue
            if near is None:
                near = self.grid.disc(m.x, m.y, reach)
            clear = near - self.grid.disc(k.x, k.y, k.radius)
            if k.v > 1e-6:                                       # a body that moves is where it will be, too
                clear -= self.envelope(k, k.v)
            self.send(m.name, m.gate.sight(k.name, clear, seen))

    def judge(self) -> None:
        """S1 on the world itself: no two machines' stopping envelopes in one cell, unless they are joined there."""
        env = {m.name: self.envelope(m, m.v) for m in self.machines.values()}
        names = sorted(env)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = env[a] & env[b]
                both = {c for c in both if (a, b, c) not in self.joined}
                if both:
                    self.violations.append(f"t={self.t} {a} and {b} share {sorted(both)[:6]}")

    # ---- faults ---------------------------------------------------------------------------------------------------
    def crash(self, name: str) -> None:
        self.machines[name].alive = False
        self.events.append(f"t={self.t} {name}'s computer dies")

    def restart_gate(self, name: str, keep: bool = True, reboot: bool = False) -> None:
        m = self.machines[name]
        if reboot:
            m.clock.boot()
        if not keep:
            for f in Path(m.journal_dir).glob("gate.json*"):
                f.unlink()
        m.gate = node.GateNode(self.setup, name, Journal(f"{m.journal_dir}/gate.json"), m.clock,
                               record=self.trace.append)
        m.alive = True
        self.events.append(f"t={self.t} {name}'s gate starts again ({m.gate.started})")

    def restart_arbiter(self, keep: bool = True, reboot: bool = False) -> None:
        if reboot:
            self.arb_clock.boot()
        if not keep:
            for f in Path(self.tmp).glob("arbiter.json*"):
                f.unlink()
        self.arbiter = node.ArbiterNode(self.setup, Journal(f"{self.tmp}/arbiter.json"), self.arb_clock,
                                        record=self.trace.append, epoch=lambda above: max(above + 1, 1 + self.t // 1000))
        self.events.append(f"t={self.t} the arbiter starts again ({self.arbiter.started})")

    def cut_link(self, name: str, ms: int) -> None:
        self.cut[name] = self.t + ms
        self.events.append(f"t={self.t} {name}'s link is cut for {ms} ms")


def run(n: int, seconds: int, seed: int, faults: str = "", **kw) -> dict:
    w = World(n, seed, **kw)
    plan: list[tuple[int, str]] = []
    life = w.setup.cfg.max_life
    t0 = 2 * life + 20_000                                       # the site has opened and works
    for k, fault in enumerate(f for f in faults.split(",") if f):
        plan.append((t0 + k * (2 * life + 25_000), fault))
    died: dict[str, tuple[int, set]] = {}
    took: list[int] = []
    while w.t < seconds * 1000:
        for at, fault in [p for p in plan if p[0] <= w.t]:
            plan.remove((at, fault))
            victim = sorted(w.machines)[(len(w.events) + seed) % n]
            if fault in ("crash", "crash-lost"):
                w.crash(victim)
                bound = set(w.arbiter.bound()[victim])
                died[victim] = (w.t, bound)
                plan.append((w.t + 60_000, f"revive{'-lost' if fault == 'crash-lost' else ''}:{victim}"))
            elif fault.startswith("revive"):
                name = fault.split(":")[1]
                died.pop(name, None)
                w.restart_gate(name, keep=not fault.startswith("revive-lost"), reboot=True)
            elif fault == "cut":
                w.cut_link(victim, life + 8000)
            elif fault == "arbiter":
                w.restart_arbiter()
            elif fault == "arbiter-reboot":
                w.restart_arbiter(reboot=True)
            elif fault == "arbiter-lost":
                w.restart_arbiter(keep=False)
            elif fault == "gate":
                w.restart_gate(victim)
            elif fault == "gate-reboot":
                w.restart_gate(victim, reboot=True)
            elif fault == "gate-lost":
                w.restart_gate(victim, keep=False)
            else:
                raise ValueError(fault)
        w.step()
        for victim, (at, bound) in list(died.items()):          # a neighbour is in a cell the dead machine held
            body = w.grid.disc(w.machines[victim].x, w.machines[victim].y, w.machines[victim].radius)
            for m in w.machines.values():
                if m.name != victim and m.alive and w.envelope(m, m.v) & (bound - body):
                    took.append(w.t - at)
                    del died[victim]
                    break
    alive = [m for m in w.machines.values() if m.alive]
    return {
        "seed": seed, "machines": n, "seconds": seconds, "faults": faults, "violations": w.violations[:5],
        "n_violations": len(w.violations), "goals": sum(m.goals for m in w.machines.values()),
        "moved_m": round(sum(m.moved for m in w.machines.values()), 1),
        "stood_s": round(sum(m.stood for m in alive) / 1000.0, 1), "detours": sum(m.detours for m in w.machines.values()),
        "sent": w.sent, "lost": w.lost, "unread": w.unread, "took_over_ms": took, "events": w.events,
        "arbiter": w.arbiter.status(), "gates": {m.name: m.gate.status() for m in alive},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", type=int, default=3)
    ap.add_argument("--seconds", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--faults", default="")
    ap.add_argument("--loss", type=float, default=0.02)
    ap.add_argument("--ahead", type=float, default=8.0, help="seconds of its way that a machine asks for")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--wire", action="store_true", help="every message through its bytes (needs the bindings)")
    args = ap.parse_args()
    if args.wire:
        sys.path.insert(0, str(SDK.parents[1] / "cap-spec" / "gen" / "python"))
    bad = 0
    for seed in range(args.seed, args.seed + args.seeds):
        res = run(args.machines, args.seconds, seed, args.faults, loss=args.loss, wire=args.wire, ahead_s=args.ahead)
        bad += res["n_violations"] > 0
        if args.json:
            print(json.dumps(res))
        else:
            print(f"seed {seed}: {res['machines']} machines, {res['seconds']} s: S1 broken {res['n_violations']} times; "
                  f"{res['goals']} goals, {res['moved_m']} m, stood {res['stood_s']} s for want of authority, "
                  f"{res['detours']} steps aside; "
                  f"{res['sent']} messages ({res['lost']} lost); took over after {res['took_over_ms']} ms")
            for e in res["events"] + res["violations"]:
                print("    ", e)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
