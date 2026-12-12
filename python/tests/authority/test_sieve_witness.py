# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the shape-pose sieve certificate, probabilistic risk budget, refusal diagnosis, submodular active
witness viewpoint planning, and full silent-peer occluded handover through ArbiterNode and GateNode."""
from __future__ import annotations

import math

import numpy as np

from cap_sdk.authority import kernel
from cap_sdk.authority.cells import Grid as AuthorityGrid
from cap_sdk.authority.journal import Journal
from cap_sdk.authority.node import ArbiterNode, Bound, GateNode, Setup
from cap_sdk.authority.sieve import (
    Evidence,
    Lapsed,
    Tolerance,
    VoxelGrid,
    build_disc_model,
    build_model,
    carrier_shape,
    certify,
    dense_column,
    dozer_shape,
    excavator_shape,
    from_masks,
    next_fast_fft_len,
    required_distinct_rays,
)
from cap_sdk.authority.witness import (
    ObserverCandidate,
    diagnose_refusal,
    plan_active_witness,
    simulate_viewpoint_rays,
)


class ManualClock:
    def __init__(self, t: int = 0, line: str = "clk-0") -> None:
        self.t, self.line = t, line

    def ms(self) -> int:
        return self.t

    def timeline(self) -> str:
        return self.line

    def advance(self, dt: int) -> None:
        self.t += dt


def test_next_fast_fft_len_is_five_smooth_and_tight():
    for n in [1, 5, 7, 17, 31, 64, 65, 127, 257, 500]:
        m = next_fast_fft_len(n)
        assert m >= n
        rem = m
        for p in (2, 3, 5):
            while rem % p == 0:
                rem //= p
        assert rem == 1


def test_grid_cell_mask_roundtrip_matches_authority_grid():
    ag = AuthorityGrid(-10.0, -6.0, 1.0, 12, 8)
    vg = VoxelGrid.from_authority_grid(ag)
    chosen = ag.disc(-3.2, -1.4, 2.3)
    mask = vg.cells_to_mask(chosen)
    assert vg.mask_to_cells(mask) == chosen
    for c in chosen:
        x, y = ag.center(c)
        i, j = vg.cell((x, y))
        assert mask[i, j]


def test_sieve_soundness_monotonicity_additivity_and_tightness_2d():
    # A 3x3 domino/block rigid body on a 6x6 2D grid: holes smaller than the body cannot hold it
    inner = np.zeros((3, 3), dtype=bool)
    inner[0:2, 0:2] = True
    model = from_masks("block2x2", [[(inner, inner, np.zeros((3, 3), dtype=bool))]], voxel=1.0)
    grid = VoxelGrid((0.0, 0.0), (8, 8), 1.0)
    lapsed = [Lapsed("peer", model, outside=True)]

    # Checkerboard of seen cells: no 2x2 unseen square exists anywhere, even though half the cells are unseen!
    ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    c1 = (((ii + jj) % 2 == 0) & (ii < 4)).astype(np.int64)
    c2 = (((ii + jj) % 2 == 0) & (ii >= 4)).astype(np.int64)

    cert1 = certify(grid, c1, lapsed)
    cert12 = certify(grid, c1 + c2, lapsed)
    # Monotonicity
    assert np.all(cert12.release >= cert1.release)
    # Additivity of feasible poses for thr=1
    cert2 = certify(grid, c2, lapsed)
    assert np.array_equal(cert12.feasible["peer"][0], cert1.feasible["peer"][0] & cert2.feasible["peer"][0])
    # Full clearance despite 50% unseen cells, while dense_column only clears the 50% directly hit cells
    assert cert12.release.all()
    assert int(dense_column(grid, c1 + c2).sum()) == 32

    # Leave an actual 2x2 unseen pocket at (3..4, 3..4) where the machine really stands: soundness keeps it blocked
    counts_with_machine = c1 + c2
    counts_with_machine[3:5, 3:5] = 0
    cert_occ = certify(grid, counts_with_machine, lapsed)
    assert not cert_occ.release[3:5, 3:5].any()
    assert cert_occ.blocked["peer"][3:5, 3:5].all()


def test_sieve_3d_excavator_and_carrier_rays_and_horizon():
    grid = VoxelGrid((-8.0, -8.0), (64, 64), 0.25, nz=48, zdiv=4)
    ev1 = Evidence(grid, event=("carrier",), horizon=100.0)
    ev2 = Evidence(grid, event=("carrier",), horizon=100.0)

    # Rays before freeze horizon (t=99.0) are dropped; rays at/after horizon (t>=100.0) are kept
    ys = np.linspace(-7.5, 7.5, 64)
    origins_lo = np.column_stack([np.full(64, -7.8), ys, np.full(64, 0.85)])
    ends_lo = np.column_stack([np.full(64, 7.8), ys, np.full(64, 0.85)])
    origins_hi = np.column_stack([np.full(64, -7.8), ys, np.full(64, 1.75)])
    ends_hi = np.column_stack([np.full(64, 7.8), ys, np.full(64, 1.75)])
    assert ev1.add("obsA", 0, origins_lo, ends_lo, np.full(64, 95.0)) == 0
    assert ev1.add("obsA", 1, origins_lo, ends_lo, np.full(64, 100.0)) == 64
    assert ev2.add("obsB", 0, origins_hi, ends_hi, np.full(64, 105.0)) == 64

    merged = ev1.merge(ev2)
    # Idempotent CRDT merge
    before = merged.total().copy()
    merged.merge(ev2)
    assert np.array_equal(merged.total(), before)

    c_model = build_model(carrier_shape(), voxel=0.25, dim=3, n_yaw=16, z_top=2.75, tol=Tolerance(margin=0.01), zdiv=4)
    e_model = build_model(excavator_shape(reach=4.0, front_top=2.5), voxel=0.25, dim=3, n_yaw=12, z_top=2.75,
                          tol=Tolerance(margin=0.01), zdiv=4)
    cert = certify(grid, merged.total(), [Lapsed("c1", c_model, outside=True), Lapsed("e1", e_model, outside=True)])
    assert int(cert.release.sum()) > 0


def test_required_distinct_rays_risk_budget():
    assert required_distinct_rays(100, 3, 50, 0.0, risk_budget=1e-7) == 1
    n1 = required_distinct_rays(200, 4, 40, 1e-4, risk_budget=1e-6)
    n2 = required_distinct_rays(200, 4, 40, 1e-2, risk_budget=1e-6)
    assert 2 <= n1 <= n2
    # Verify actual union-bound inequality holds at n2 and fails at n2 - 1
    lhs = 200 * 4 * math.comb(40, n2) * (1e-2 ** n2)
    assert lhs <= 1e-6
    if n2 > 1:
        lhs_prev = 200 * 4 * math.comb(40, n2 - 1) * (1e-2 ** (n2 - 1))
        assert lhs_prev > 1e-6


def test_adjoint_fft_refusal_diagnosis_and_active_witness_behind_occluding_mound():
    """Closed-loop test of Algorithm 3 + AuthorityKernel:
    A silent machine `peer` has lapsed over a goal zone behind an earth mound (height 3.5 m at x = 0).
    Observer `me` at (-12, 0) cannot see behind the mound (`G` stays blocked).
    `plan_active_witness` produces an `AuthorityRefusal` identifying culprit poses behind the mound and selects a
    lateral vantage point (or peer `helper` at (0, -12)) with unobstructed line-of-sight; taking that sight certifies
    the goal cells via `Sieve` and unbinds `peer` in `ArbiterNode` via `GateNode.sight`!
    """
    ag = AuthorityGrid(-16.0, -16.0, 1.0, 32, 32)
    vg = VoxelGrid.from_authority_roi(ag, ag.disc(8.0, 0.0, 2.2), margin_m=22.0, subdivide=2)  # 0.5 m sub-voxels
    setup = Setup(("helper", "me", "peer"), ag, kernel.Config(eps=50, brake=500, max_life=2000, register_wait=500))
    clock = ManualClock(10_000)
    arb = ArbiterNode(setup, clock=clock)
    g_me = GateNode(setup, "me", clock=clock)
    g_peer = GateNode(setup, "peer", clock=clock)
    g_helper = GateNode(setup, "helper", clock=clock)

    def deliver(outs, sender_idx=None):
        queue = [(sender_idx, o) for o in outs]
        while queue:
            s_idx, out = queue.pop(0)
            if out.to == kernel.ARB:
                for ans in arb.on_message(s_idx, out.line, out.msg):
                    queue.append((kernel.ARB, ans))
            else:
                node = (g_helper, g_me, g_peer)[out.to]
                for ans in node.on_message(out.line, out.msg):
                    queue.append((out.to, ans))

    # Bring the site open and settle all gates
    for idx, g in enumerate((g_helper, g_me, g_peer)):
        deliver(g.tick(), idx)
    clock.advance(3000)
    for idx, g, pos in ((0, g_helper, (0.0, -13.0)), (1, g_me, (-12.0, 0.0)), (2, g_peer, (8.0, 0.0))):
        seen = g.reading()
        deliver(g.want(ag.disc(pos[0], pos[1], 1.5), seen=seen), idx)
        deliver(g.tick(), idx)
    deliver(arb.tick())
    deliver(arb.tick())
    assert arb.status()["guard"] == "open"

    # `peer` acquires authority over the goal zone around (8, 0), then moves away silently (radio cut: no attestation!)
    clock.advance(400)
    goal_cells = ag.disc(8.0, 0.0, 2.2)
    deliver(g_peer.want(goal_cells, seen=g_peer.reading()), 2)
    assert len(arb.bound()["peer"]) >= len(goal_cells)

    # Advance past `peer`'s grant expiry + brake + 2*eps (freeze horizon reached!)
    clock.advance(4000)
    # `me` asks for `goal_cells` and is refused because `peer` is still bound there
    deliver(g_me.want(ag.disc(-12.0, 0.0, 1.5), tuple(goal_cells), seen=g_me.reading()), 1)
    blocked_by = g_me.blocked_cells(goal_cells)
    assert blocked_by == {"peer": goal_cells}

    # Build terrain DEM with an occluding soil mound at x in [-2, 2], y in [-5, 5] of height 4.0 m
    cx, cy = vg.centres()
    dem = np.where((np.abs(cx) <= 2.5) & (np.abs(cy) <= 5.5), 4.0, 0.0)

    # Initial look from `me` at (-12, 0) is blocked by the mound -> goal behind mound stays uncertified
    model = build_disc_model("peer", inner_radius=1.1, outer_radius=1.8, voxel=vg.voxel, dim=2,
                             tol=Tolerance(tilt=0.0, ground=0.0, margin=0.0))
    # Verify all 3 standard construction machine shapes preserve solid interior cores in 3D (every machine at 0.5 m,
    # and every individual articulated part at 0.25 m)
    for shp in (carrier_shape(), dozer_shape(), excavator_shape()):
        m3_half = build_model(shp, voxel=0.5, dim=3, n_yaw=36)
        assert any(any(bool(b.solids) for b in part) for part in m3_half.parts)
        m3_quarter = build_model(shp, voxel=0.25, dim=3, n_yaw=36)
        assert all(all(bool(b.solids) for b in part) for part in m3_quarter.parts)
    lapsed = [Lapsed("peer", model, outside=True)]
    seen_before_look = g_me.reading()
    o0, e0 = simulate_viewpoint_rays(vg, (-12.0, 0.0, 0.0), max_range_m=28.0, angular_rays=160, dem=dem)
    counts0 = vg.carve(o0, e0)
    goal_mask = vg.cells_to_mask(goal_cells)
    cert0 = certify(vg, counts0, lapsed)
    diag0 = diagnose_refusal(vg, cert0, lapsed, goal_mask)
    assert diag0.goal_cells_blocked > 0
    assert diag0.culprit_poses_by_machine["peer"] > 0
    assert len(diag0.hotspots) > 0

    # Active witness planner evaluates safe viewpoints for `me` (flanking north to (-4, 11)) and `helper` (at (7, -11))
    observers = [
        ObserverCandidate(
            observer="me",
            current_pose=(-12.0, 0.0, 0.0),
            safe_poses=((-12.0, 0.0, 0.0), (-11.0, 2.0, 0.0), (-4.0, 11.0, -0.8)),
            max_range_m=26.0,
            angular_rays=160,
        ),
        ObserverCandidate(
            observer="helper",
            current_pose=(0.0, -13.0, 0.5),
            safe_poses=((0.0, -13.0, 0.5), (7.0, -11.0, 1.5)),
            max_range_m=26.0,
            angular_rays=160,
        ),
    ]
    refusal, recs = plan_active_witness(vg, counts0, lapsed, goal_mask, observers, dem=dem, max_views=2)
    assert len(recs) >= 1
    best = recs[0]
    assert best.expected_goal_cells_released > 0
    payload = refusal.to_dict()
    assert payload["blocked_cells_count"] == len(goal_cells) - len(vg.mask_to_cells(goal_mask & cert0.release))
    assert payload["recommended_viewpoints"][0]["expected_goal_cells_released"] > 0

    # Execute the recommended active witness look after `seen_before_look` -> Sieve certifies the goal -> unbinds `peer`!
    counts_after = counts0.copy()
    for vp in recs:
        ov, ev = simulate_viewpoint_rays(vg, (vp.x, vp.y, vp.yaw), max_range_m=26.0, angular_rays=200, dem=dem)
        counts_after += vg.carve(ov, ev)
    cert_after = certify(vg, counts_after, lapsed)
    released_ids = vg.mask_to_cells(cert_after.release) & goal_cells
    assert released_ids == goal_cells

    deliver(g_me.sight("peer", released_ids, seen_before_look), 1)
    # Now `me` requests `goal_cells` again and receives full authority with zero human intervention!
    clock.advance(400)
    deliver(g_me.want(ag.disc(-12.0, 0.0, 1.5), tuple(goal_cells), seen=g_me.reading()), 1)
    assert g_me.missing(goal_cells) == set()


def test_gate_incremental_journal_and_arbiter_chunked_bound_scale(tmp_path):
    """Regression test for large grids: Bound frames are capped at BOUND_BATCH, GateNode appends attestations
    incrementally without rewriting the full journal on every tick/grant, and journal recovery restores all numbers."""
    ag = AuthorityGrid(0.0, 0.0, 1.0, 80, 80)  # 6,400 cells > BOUND_BATCH (2048)
    setup = Setup(("a", "b"), ag, kernel.Config(eps=50, brake=500, max_life=4000, register_wait=500))
    clock = ManualClock(1_000)
    arb = ArbiterNode(setup, journal=Journal(tmp_path / "arb.json"), clock=clock)
    j_a = Journal(tmp_path / "a.json")
    ga = GateNode(setup, "a", journal=j_a, clock=clock)

    # `b` stays silent during waitRegister -> presumed bound in all 6,400 cells; `a` registers 1 cell
    for o in ga.tick():
        for ans in arb.on_message(0, o.line, o.msg):
            ga.on_message(ans.line, ans.msg)
    clock.advance(5000)
    for o in ga.want(frozenset({0}), seen=ga.reading()):
        for ans in arb.on_message(0, o.line, o.msg):
            ga.on_message(ans.line, ans.msg)
    for o in ga.tick():
        for ans in arb.on_message(0, o.line, o.msg):
            ga.on_message(ans.line, ans.msg)
    for o in arb.tick():
        if o.to == 0:
            for ans in ga.on_message(o.line, o.msg):
                arb.on_message(0, ans.line, ans.msg)
    clock.advance(1000)
    outs = arb.tick()
    bound_for_b = [o.msg for o in outs if o.to == 1 and isinstance(o.msg, Bound)]
    assert len(bound_for_b) == 1
    assert len(bound_for_b[0].cells) == ArbiterNode.BOUND_BATCH

    # Release on `ga` uses incremental journal append rather than full rewrite, and `tick()` writes nothing
    arb.join("a", "b", [10, 11])
    assert arb.joined() == {("a", "b"): frozenset({10, 11})}
    for o in ga.tick():
        for ans in arb.on_message(0, o.line, o.msg):
            ga.on_message(ans.line, ans.msg)
    clock.advance(400)
    for o in ga.want(frozenset({10, 11}), seen=ga.reading()):
        for ans in arb.on_message(0, o.line, o.msg):
            ga.on_message(ans.line, ans.msg)
    assert ga.missing({10, 11}) == set()
    saves_before = j_a.saves
    clock.advance(400)
    for o in ga.want(frozenset({11}), seen=ga.reading()):
        for ans in arb.on_message(0, o.line, o.msg):
            ga.on_message(ans.line, ans.msg)
    clock.advance(2000)
    ga.want(frozenset({11}), seen=ga.reading())  # releases cell 10 via _append_said
    assert j_a.saves == saves_before
    assert j_a.lines >= 1
    lines_before_ticks = j_a.lines
    for _ in range(10):
        clock.advance(100)
        ga.tick()
    assert j_a.saves == saves_before and j_a.lines == lines_before_ticks

    # Restarting GateNode on the same journal recovers the appended attestation numbers intact
    ga_restarted = GateNode(setup, "a", journal=Journal(tmp_path / "a.json"), clock=clock)
    assert ga_restarted.started == "with what it kept"
    assert ga_restarted.gate.said.get(10) == 1
