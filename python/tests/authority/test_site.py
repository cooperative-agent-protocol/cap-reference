# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The nodes in a simulated site (tests/authority/site_sim.py): machines drive under their gates while messages are
lost, delayed and repeated, clocks differ by hours, and processes stop and start again. Whatever happens, no two
machines' stopping envelopes share a cell."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_sim  # noqa: E402

from cap_sdk.authority.cells import Grid  # noqa: E402

FAULTS = "crash,cut,arbiter,gate,crash-lost,arbiter-reboot,gate-reboot,arbiter-lost,gate-lost"


@pytest.mark.parametrize("seed", range(1, 4))
def test_machines_move_and_never_share_a_cell(seed):
    res = site_sim.run(3, 150, seed)
    assert res["n_violations"] == 0
    assert res["moved_m"] > 50.0 and res["goals"] >= 1


@pytest.mark.parametrize("seed", range(1, 3))
def test_no_fault_lets_two_machines_share_a_cell(seed):
    res = site_sim.run(3, 700, seed, FAULTS)
    assert res["n_violations"] == 0
    assert len(res["events"]) >= 9                          # every fault was put in


def test_a_dead_machines_cells_are_taken_over_by_sight():
    res = site_sim.run(3, 200, 1, "crash")
    life, brake = 20000, 3000
    assert res["n_violations"] == 0
    assert res["took_over_ms"] and all(t <= life + brake + 5000 for t in res["took_over_ms"])


def test_the_runs_are_the_same_through_the_bytes_on_the_wire():
    pytest.importorskip("cap.v0.core.authority_pb2")
    plain, wired = site_sim.run(3, 120, 2, "cut,gate"), site_sim.run(3, 120, 2, "cut,gate", wire=True)
    assert wired["unread"] == 0
    for key in ("n_violations", "goals", "moved_m", "sent", "lost"):
        assert plain[key] == wired[key]


def test_the_swept_cells_are_all_the_cells_and_no_more():
    """Against dense sampling: every cell that a sampled disc of the way touches is in the sweep, and every cell of
    the sweep is within a cell's diagonal of the way."""
    rng = random.Random(5)
    grid = Grid(-20.0, -15.0, 1.0, 40, 30)
    for _ in range(60):
        a = (rng.uniform(-9, 9), rng.uniform(-5, 5))
        b = (a[0] + rng.uniform(-6, 6), a[1] + rng.uniform(-6, 6))
        r = rng.uniform(0.3, 3.0)
        cells = grid.swept([a, b], r)
        sampled = set()
        for k in range(201):
            x, y = a[0] + (b[0] - a[0]) * k / 200, a[1] + (b[1] - a[1]) * k / 200
            sampled |= grid.disc(x, y, r)
        assert sampled <= cells
        assert cells <= grid.swept([a, b], r + 1.5)
        part = grid.swept([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)], r)
        assert part <= cells                                # a part of a way has no cell the whole way lacks


def test_two_bodies_on_the_grid_that_touch_share_a_cell():
    """Ground outside the grid has no cells, and none is needed: bodies whose centres are on the grid cannot touch
    one another - on the grid or beyond its edge - without touching a common cell."""
    rng = random.Random(7)
    grid = Grid(-3.0, 2.0, 1.0, 12, 9)
    touching = 0
    for _ in range(4000):
        a = (rng.uniform(-3.0, 9.0), rng.uniform(2.0, 11.0))
        b = (rng.uniform(-3.0, 9.0), rng.uniform(2.0, 11.0))
        ra, rb = rng.uniform(0.2, 6.0), rng.uniform(0.2, 6.0)
        if math.hypot(a[0] - b[0], a[1] - b[1]) <= ra + rb:
            touching += 1
            assert grid.disc(*a, ra) & grid.disc(*b, rb)
    assert touching > 1000
