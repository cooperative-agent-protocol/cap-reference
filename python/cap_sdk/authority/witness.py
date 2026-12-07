# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""Refusal-driven active witness planning over the shape-pose sieve certificate (RFC-0004 witness planning layer).

When a machine asks for authority over a goal cell set `G` and frozen silent peers still cannot be ruled out of `G`
by existing free rays (`G` is not yet contained in `Certificate.release`), the authority layer produces a structured
refusal (`AuthorityRefusal`) rather than an opaque denial:

1. **Adjoint-FFT Culprit & Witness Importance Diagnosis (`diagnose_refusal`)**:
   Without iterating over individual poses in Python, two 2D FFT passes identify:
   - the exact culprit pose bins `Q_culprit(G; V)` whose outer/sweep envelope touches `G \\ Release(V)`, and
   - the 3D/2D witness importance field `W_G(v) = sum_{q in Q_culprit} 1[v in Inner(q)]`, ranking which unobserved
     voxels/cells simultaneously contradict the largest number of culprit poses when pierced by a free ray.

2. **Monotone Submodular Active Witness Viewpoint Selection (`plan_active_witness`)**:
   Given candidate observer viewpoints `p_r` inside each machine's already-authorized safe region `A_r` (for the
   requesting machine itself or for cooperative peers) and an elevation/occlusion DEM, greedy submodular maximization
   selects viewpoints maximizing newly certified goal cells (and eliminated culprit poses) minus travel cost.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cap_sdk.authority.sieve import Certificate, Lapsed, PlanarFft, VoxelGrid, certify


@dataclass(frozen=True)
class Hotspot:
    """A high-leverage plan location whose free-ray observation eliminates many culprit poses."""
    x: float
    y: float
    z: float
    cell_ij: tuple[int, int]
    culprit_weight: int


@dataclass(frozen=True)
class WitnessViewpoint:
    """A safe candidate observer pose and its predicted active-witness information gain."""
    observer: str
    x: float
    y: float
    yaw: float
    travel_m: float
    expected_goal_cells_released: int
    expected_culprits_eliminated: int
    score: float


@dataclass
class RefusalDiagnosis:
    """Exact culprit-pose and witness-importance breakdown for a blocked goal region."""
    goal_cells_total: int
    goal_cells_blocked: int
    blocked_goal_mask: np.ndarray                   # (nx, ny) bool: G \ Release(V)
    culprit_poses_by_machine: dict[str, int]        # machine -> count of culprit pose-part bins touching G
    plan_importance: np.ndarray                     # (nx, ny) int64: W_G projected onto plan cells
    voxel_importance: np.ndarray                    # grid.shape int64: 3D/2D W_G(v)
    hotspots: tuple[Hotspot, ...]


@dataclass
class ObserverCandidate:
    """An observer machine (self or peer) and safe poses `(x, y, yaw)` inside its current authority."""
    observer: str
    current_pose: tuple[float, float, float]
    safe_poses: tuple[tuple[float, float, float], ...]
    sensor_height_m: float = 2.2
    max_range_m: float = 25.0
    fov_rad: float = 2.0 * math.pi
    angular_rays: int = 72
    elevation_angles_rad: tuple[float, ...] = (-0.20, -0.08, 0.0, 0.08)


@dataclass
class AuthorityRefusal:
    """Structured refusal returned to an agent/LLM planner when frozen silent peers block requested cells."""
    goal_cells: tuple[int, ...]
    blocked_cells: tuple[int, ...]
    released_cells: tuple[int, ...]
    lapsed_machines: tuple[str, ...]
    culprit_poses_by_machine: dict[str, int]
    hotspots: tuple[Hotspot, ...]
    recommended_viewpoints: tuple[WitnessViewpoint, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_cells_count": len(self.goal_cells),
            "blocked_cells_count": len(self.blocked_cells),
            "released_cells_count": len(self.released_cells),
            "blocked_cells": list(self.blocked_cells[:64]),
            "lapsed_machines": list(self.lapsed_machines),
            "culprit_poses_by_machine": dict(self.culprit_poses_by_machine),
            "hotspots": [
                {"x": round(h.x, 2), "y": round(h.y, 2), "z": round(h.z, 2), "culprit_weight": h.culprit_weight}
                for h in self.hotspots
            ],
            "recommended_viewpoints": [
                {
                    "observer": v.observer,
                    "x": round(v.x, 2),
                    "y": round(v.y, 2),
                    "yaw": round(v.yaw, 3),
                    "travel_m": round(v.travel_m, 2),
                    "expected_goal_cells_released": v.expected_goal_cells_released,
                    "expected_culprits_eliminated": v.expected_culprits_eliminated,
                }
                for v in self.recommended_viewpoints
            ],
        }


def diagnose_refusal(
    grid: VoxelGrid,
    cert: Certificate,
    lapsed: list[Lapsed],
    goal_mask: np.ndarray,
    *,
    max_hotspots: int = 5,
    min_separation_m: float = 1.5,
) -> RefusalDiagnosis:
    """Compute culprit poses and the exact witness-importance heatmap `W_G` via adjoint 2D FFT correlations."""
    nx, ny = grid.n
    goal = goal_mask.astype(bool)
    if goal.shape != (nx, ny):
        raise ValueError(f"goal_mask shape {goal.shape} does not match grid {(nx, ny)}")
    blocked_goal = goal & ~cert.release
    n_total = int(goal.sum())
    n_blocked = int(blocked_goal.sum())
    voxel_imp = np.zeros(grid.shape, dtype=np.int64)
    culprit_counts: dict[str, int] = {}

    if n_blocked == 0 or not lapsed:
        plan_imp = voxel_imp.sum(axis=2) if grid.dim == 3 else voxel_imp.copy()
        return RefusalDiagnosis(n_total, 0, blocked_goal, culprit_counts, plan_imp, voxel_imp, ())

    f = PlanarFft((nx, ny), cert.pad)
    goal_hat = np.fft.rfft2(f.on_grid(blocked_goal.astype(float), fill=0.0))

    for mach in lapsed:
        if mach.name not in cert.feasible:
            continue
        model = mach.model
        feas_parts = cert.feasible[mach.name]
        # Positions where ALL parts of `mach` simultaneously have at least one feasible yaw
        alive_xy = cert.alive(mach.name)
        mach_culprits = 0
        band_acc: dict[tuple[int, int], np.ndarray] = {}

        for p, part in enumerate(model.parts):
            feas_p = feas_parts[p]
            for y, b in enumerate(part):
                ok_y = feas_p[y] & alive_xy
                if not ok_y.any():
                    continue
                env_mask = b.outer | b.sweep
                if not env_mask.any():
                    continue
                # Adjoint correlation: positions (x, y) whose outer/sweep mask overlaps `blocked_goal`
                touch_hat = goal_hat * np.conj(f.kernel(model, ("env", p, y), env_mask))
                touches_goal = f.back(touch_hat)[:f.p[0], :f.p[1]] > 0.5
                culprit_y = ok_y & touches_goal
                cnt = int(culprit_y.sum())
                if cnt == 0:
                    continue
                mach_culprits += cnt
                if not b.solids:
                    continue
                culp_hat = np.fft.rfft2(f.on_positions(culprit_y.astype(float)))
                for i, (k_lo, k_hi, fp) in enumerate(b.solids):
                    key = (k_lo, k_hi)
                    prod = culp_hat * f.kernel(model, ("in", p, y, i), fp)
                    band_acc[key] = prod if key not in band_acc else band_acc[key] + prod

        culprit_counts[mach.name] = mach_culprits
        for (k_lo, k_hi), spec in band_acc.items():
            w2d = np.maximum(0, np.rint(f.crop(f.back(spec))).astype(np.int64))
            if grid.dim == 2:
                voxel_imp += w2d
            else:
                voxel_imp[:, :, k_lo:k_hi + 1] += w2d[:, :, None]

    plan_imp = voxel_imp.sum(axis=2) if grid.dim == 3 else voxel_imp.copy()
    hotspots = _extract_hotspots(grid, voxel_imp, plan_imp, max_hotspots=max_hotspots,
                                 min_separation_m=min_separation_m)
    return RefusalDiagnosis(n_total, n_blocked, blocked_goal, culprit_counts, plan_imp, voxel_imp, hotspots)


def _extract_hotspots(
    grid: VoxelGrid,
    voxel_imp: np.ndarray,
    plan_imp: np.ndarray,
    *,
    max_hotspots: int,
    min_separation_m: float,
) -> tuple[Hotspot, ...]:
    if max_hotspots <= 0 or not np.any(plan_imp > 0):
        return ()
    flat_order = np.argsort(plan_imp, axis=None)[::-1]
    ny = grid.n[1]
    min_sep2 = min_separation_m * min_separation_m
    chosen: list[Hotspot] = []
    vz = grid.voxel / grid.zdiv if grid.dim == 3 else 0.0
    for flat_idx in flat_order:
        w = int(plan_imp.flat[flat_idx])
        if w <= 0:
            break
        i, j = divmod(int(flat_idx), ny)
        x = grid.lo[0] + (i + 0.5) * grid.voxel
        y = grid.lo[1] + (j + 0.5) * grid.voxel
        if any((x - h.x) ** 2 + (y - h.y) ** 2 < min_sep2 for h in chosen):
            continue
        if grid.dim == 3:
            k_best = int(np.argmax(voxel_imp[i, j]))
            z = -grid.voxel / 2 + (k_best + 0.5) * vz
        else:
            z = 0.5 * grid.voxel
        chosen.append(Hotspot(x=x, y=y, z=z, cell_ij=(i, j), culprit_weight=w))
        if len(chosen) >= max_hotspots:
            break
    return tuple(chosen)


def simulate_viewpoint_rays(
    grid: VoxelGrid,
    pose: tuple[float, float, float],
    *,
    sensor_height_m: float = 2.2,
    max_range_m: float = 25.0,
    fov_rad: float = 2.0 * math.pi,
    angular_rays: int = 72,
    elevation_angles_rad: tuple[float, ...] = (-0.20, -0.08, 0.0, 0.08),
    dem: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast visibility rays from `pose = (x, y, yaw)` against an optional terrain/obstacle DEM of shape `(nx, ny)`,
    returning `(origins, ends)` of unoccluded free-ray segments ready for `grid.carve`."""
    x0, y0, yaw0 = float(pose[0]), float(pose[1]), float(pose[2])
    nx, ny = grid.n
    ground_z = 0.0
    if dem is not None:
        ci, cj = grid.cell((x0, y0))
        if 0 <= ci < nx and 0 <= cj < ny and np.isfinite(dem[ci, cj]):
            ground_z = float(dem[ci, cj])
    z0 = ground_z + sensor_height_m

    if fov_rad >= 2.0 * math.pi - 1e-6:
        az = yaw0 + np.linspace(0.0, 2.0 * math.pi, max(4, angular_rays), endpoint=False)
    else:
        az = yaw0 + np.linspace(-fov_rad / 2.0, fov_rad / 2.0, max(2, angular_rays))

    step_m = max(0.25, grid.voxel * 0.5)
    n_steps = max(2, int(math.floor(max_range_m / step_m)))
    dists = np.arange(1, n_steps + 1, dtype=float) * step_m

    elevs = elevation_angles_rad if grid.dim == 3 else (0.0,)
    ends_list: list[tuple[float, float] | tuple[float, float, float]] = []

    for el in elevs:
        ce, se = math.cos(el), math.sin(el)
        for th in az:
            ux, uy, uz = ce * math.cos(th), ce * math.sin(th), se
            reach_d = max_range_m
            if dem is not None:
                xs = x0 + ux * dists
                ys = y0 + uy * dists
                zs = z0 + uz * dists
                iis = np.floor((xs - grid.lo[0]) / grid.voxel).astype(np.int64)
                jjs = np.floor((ys - grid.lo[1]) / grid.voxel).astype(np.int64)
                in_bounds = (iis >= 0) & (iis < nx) & (jjs >= 0) & (jjs < ny)
                hit_idx = None
                for s_idx in range(len(dists)):
                    if not in_bounds[s_idx]:
                        continue
                    h = dem[iis[s_idx], jjs[s_idx]]
                    if np.isfinite(h) and zs[s_idx] <= h + 0.05:
                        hit_idx = s_idx
                        break
                if hit_idx is not None:
                    reach_d = max(0.0, float(dists[hit_idx]) - step_m)
            elif grid.dim == 3 and uz < -1e-6:
                d_ground = -z0 / uz
                reach_d = min(max_range_m, max(0.0, d_ground - step_m))
            if reach_d <= grid.voxel * 0.5:
                continue
            if grid.dim == 3:
                ends_list.append((x0 + ux * reach_d, y0 + uy * reach_d, z0 + uz * reach_d))
            else:
                ends_list.append((x0 + ux * reach_d, y0 + uy * reach_d))

    if not ends_list:
        dim = grid.dim
        return np.empty((0, dim), dtype=float), np.empty((0, dim), dtype=float)
    ends = np.asarray(ends_list, dtype=float)
    orig = np.array([x0, y0, z0] if grid.dim == 3 else [x0, y0], dtype=float)
    origins = np.broadcast_to(orig, ends.shape).copy()
    return origins, ends


def plan_active_witness(
    grid: VoxelGrid,
    counts: np.ndarray,
    lapsed: list[Lapsed],
    goal_mask: np.ndarray,
    observers: list[ObserverCandidate],
    *,
    scope: np.ndarray | None = None,
    n_rays: int = 1,
    rho: float | None = None,
    dem: np.ndarray | None = None,
    travel_weight: float = 0.15,
    max_views: int = 3,
    top_k_exact: int = 8,
) -> tuple[AuthorityRefusal, tuple[WitnessViewpoint, ...]]:
    """Run monotone submodular greedy viewpoint selection and build a structured `AuthorityRefusal`.

    Uses the adjoint-FFT importance field `W_G` to pre-score all candidate viewpoints in `O(|rays|)`, then evaluates
    exact `certify(...)` culprit/cell gains on the top `top_k_exact` candidates at each greedy round.
    """
    goal_bool = goal_mask.astype(bool)
    base_cert = certify(grid, counts, lapsed, scope=scope, n_rays=n_rays, rho=rho)
    diag = diagnose_refusal(grid, base_cert, lapsed, goal_bool)
    goal_cells = tuple(sorted(grid.mask_to_cells(goal_bool)))
    released_set = grid.mask_to_cells(goal_bool & base_cert.release)
    released_cells = tuple(sorted(released_set))
    blocked_cells = tuple(sorted(set(goal_cells) - released_set))

    if not blocked_cells or diag.goal_cells_blocked == 0 or not observers or max_views <= 0:
        refusal = AuthorityRefusal(
            goal_cells=goal_cells,
            blocked_cells=blocked_cells,
            released_cells=released_cells,
            lapsed_machines=tuple(m.name for m in lapsed if diag.culprit_poses_by_machine.get(m.name, 0) > 0),
            culprit_poses_by_machine=diag.culprit_poses_by_machine,
            hotspots=diag.hotspots,
            recommended_viewpoints=(),
        )
        return refusal, ()

    # Pre-carve candidate viewpoint ray counts once
    carved_candidates: list[tuple[ObserverCandidate, tuple[float, float, float], float, np.ndarray]] = []
    for obs in observers:
        cx, cy, _ = obs.current_pose
        for p in obs.safe_poses:
            origins, ends = simulate_viewpoint_rays(
                grid,
                p,
                sensor_height_m=obs.sensor_height_m,
                max_range_m=obs.max_range_m,
                fov_rad=obs.fov_rad,
                angular_rays=obs.angular_rays,
                elevation_angles_rad=obs.elevation_angles_rad,
                dem=dem,
            )
            if origins.shape[0] == 0:
                continue
            delta = grid.carve(origins, ends)
            travel = math.hypot(float(p[0]) - float(cx), float(p[1]) - float(cy))
            carved_candidates.append((obs, p, travel, delta))

    cur_counts = counts.copy()
    cur_cert = base_cert
    cur_diag = diag
    selected: list[WitnessViewpoint] = []
    used_indices: set[int] = set()

    for _ in range(max_views):
        if cur_diag.goal_cells_blocked == 0 or not carved_candidates:
            break
        # Fast linear surrogate `<W_G, min(delta, 1)>` over unseen culprit voxels
        unseen_weight = np.where(cur_counts < max(1, n_rays), cur_diag.voxel_importance, 0)
        scored: list[tuple[float, int]] = []
        for idx, (_, _, travel, delta) in enumerate(carved_candidates):
            if idx in used_indices:
                continue
            surrogate = float(np.sum(unseen_weight * (delta > 0))) - travel_weight * travel
            if surrogate > -travel_weight * travel:
                scored.append((surrogate, idx))
        if not scored:
            break
        scored.sort(reverse=True)
        shortlist = [idx for _, idx in scored[:max(1, top_k_exact)]]

        best_choice: tuple[float, int, WitnessViewpoint, np.ndarray, Certificate, RefusalDiagnosis] | None = None
        cur_culprits = sum(cur_diag.culprit_poses_by_machine.values())
        cur_released_auth = len(grid.mask_to_cells(goal_bool & cur_cert.release))
        for idx in shortlist:
            obs, p, travel, delta = carved_candidates[idx]
            trial_counts = cur_counts + delta
            trial_cert = certify(grid, trial_counts, lapsed, scope=scope, n_rays=n_rays, rho=rho)
            trial_diag = diagnose_refusal(grid, trial_cert, lapsed, goal_bool)
            gained_auth_cells = max(0, len(grid.mask_to_cells(goal_bool & trial_cert.release)) - cur_released_auth)
            gained_voxels = max(0, cur_diag.goal_cells_blocked - trial_diag.goal_cells_blocked)
            eliminated_culprits = max(0, cur_culprits - sum(trial_diag.culprit_poses_by_machine.values()))
            if gained_auth_cells <= 0 and gained_voxels <= 0 and eliminated_culprits <= 0:
                continue
            # Lexicographic-weighted submodular objective: prioritize releasing blocked authority cells, then sub-voxels & culprits
            exact_score = (
                float(gained_auth_cells) * 100.0
                + float(gained_voxels) * 15.0
                + float(eliminated_culprits)
                - travel_weight * travel
            )
            vp = WitnessViewpoint(
                observer=obs.observer,
                x=float(p[0]),
                y=float(p[1]),
                yaw=float(p[2]),
                travel_m=travel,
                expected_goal_cells_released=gained_auth_cells,
                expected_culprits_eliminated=eliminated_culprits,
                score=exact_score,
            )
            if best_choice is None or exact_score > best_choice[0]:
                best_choice = (exact_score, idx, vp, trial_counts, trial_cert, trial_diag)

        if best_choice is None:
            break
        _, chosen_idx, vp, cur_counts, cur_cert, cur_diag = best_choice
        used_indices.add(chosen_idx)
        selected.append(vp)

    recs = tuple(selected)
    refusal = AuthorityRefusal(
        goal_cells=goal_cells,
        blocked_cells=blocked_cells,
        released_cells=released_cells,
        lapsed_machines=tuple(m.name for m in lapsed if diag.culprit_poses_by_machine.get(m.name, 0) > 0),
        culprit_poses_by_machine=diag.culprit_poses_by_machine,
        hotspots=diag.hotspots,
        recommended_viewpoints=recs,
    )
    return refusal, recs
