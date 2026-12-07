# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""Shape-pose sieve certificate over frozen cells, using free rays alone (RFC-0004 witness layer).

When a machine's authority over a scope of cells has lapsed and its brake time has elapsed (the freeze horizon),
its gate prevents any new motion into that scope. Therefore "no part of machine k touches point x" becomes a
monotone, stable property of the frozen scene: free rays measured after the freeze horizon by any observer at any
time retain their validity and combine commutatively.

Rather than requiring every voxel of an occluded workspace to be observed directly, the sieve certificate rules out
any 3D/2D pose of a silent machine whose opaque inner solid core was pierced by at least `n_rays` distinct free rays.
Only the union of outer envelopes (and optional jointed-front sweep spaces) over the remaining uncontradicted poses
stays blocked; all other cells of the scope are certified free of the machine and can be safely handed to `GateNode.sight`
or `ArbiterNode.sight` as a proved witness.

Implemented entirely with `numpy.fft` (no `scipy` dependency required), plus a closed-form probabilistic false-clearance
risk budget (`required_distinct_rays`) bounding mission-wide safety risk across repeated handovers.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from cap_sdk.authority.cells import Grid as AuthorityGrid

SOLID, SHELL, PLATE, SWEEP = "solid", "shell", "plate", "sweep"
EDGE = 1e-9
GUARD = 1e-9
STRICT = 1e-9
CACHE_KERNELS = True


def next_fast_fft_len(target: int) -> int:
    """Smallest 5-smooth integer (2^a * 3^b * 5^c) >= target, optimal for numpy's pocketfft real/complex transforms."""
    if target <= 6:
        return max(1, int(target))
    if (target & (target - 1)) == 0:
        return int(target)
    best = 1 << int(target - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            rem = (target + p35 - 1) // p35
            p2 = 1 if rem <= 1 else 1 << int(rem - 1).bit_length()
            cand = p35 * p2
            if target <= cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def inclination(roll: float, pitch: float) -> float:
    """Angle between a machine's up axis and the vertical for combined roll and pitch."""
    return math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch))))


# ---- Voxel grid and CRDT free-ray evidence -----------------------------------------------------------------------
@dataclass(frozen=True)
class VoxelGrid:
    """Plan cells of side `voxel` starting at `lo`. When `nz > 0`, there are `nz` thin vertical layers (`zdiv` per
    cubic voxel) so slabs thinner than one plan cell still yield sound inner bands.

    When `subdivide > 1` (or when constructed via `from_authority_roi`), each `AuthorityGrid` cell maps to a
    `subdivide x subdivide` block of finer sieve voxels, and an `AuthorityGrid` cell is certified by `mask_to_cells`
    if and only if every sub-voxel inside it is certified.
    """
    lo: tuple[float, float]
    n: tuple[int, int]
    voxel: float
    nz: int = 0
    zdiv: int = 1
    subdivide: int = 1
    auth_offset: tuple[int, int] = (0, 0)
    auth_n: tuple[int, int] | None = None

    @classmethod
    def from_authority_grid(
        cls,
        grid: AuthorityGrid,
        nz: int = 0,
        zdiv: int = 1,
        subdivide: int = 1,
    ) -> VoxelGrid:
        if subdivide < 1:
            raise ValueError(f"subdivide must be >= 1, got {subdivide}")
        return cls(
            (grid.x0, grid.y0),
            (grid.nx * subdivide, grid.ny * subdivide),
            grid.cell / subdivide,
            nz=nz,
            zdiv=zdiv,
            subdivide=subdivide,
            auth_offset=(0, 0),
            auth_n=(grid.nx, grid.ny),
        )

    @classmethod
    def from_authority_roi(
        cls,
        grid: AuthorityGrid,
        cells: Iterable[int],
        *,
        margin_m: float = 16.0,
        subdivide: int = 1,
        nz: int = 0,
        zdiv: int = 1,
    ) -> VoxelGrid:
        """Build a local ROI `VoxelGrid` cropped around `cells` with `margin_m` padding, keeping exact `AuthorityGrid`
        index conversion via `cells_to_mask` / `mask_to_cells`."""
        if subdivide < 1:
            raise ValueError(f"subdivide must be >= 1, got {subdivide}")
        valid = [int(c) for c in cells if 0 <= int(c) < grid.size]
        if not valid:
            return cls.from_authority_grid(grid, nz=nz, zdiv=zdiv, subdivide=subdivide)
        pad_cells = max(1, int(math.ceil(max(0.0, margin_m) / grid.cell)))
        ijs = [divmod(c, grid.nx) for c in valid]
        i_min = max(0, min(i for _, i in ijs) - pad_cells)
        i_max = min(grid.nx, max(i for _, i in ijs) + 1 + pad_cells)
        j_min = max(0, min(j for j, _ in ijs) - pad_cells)
        j_max = min(grid.ny, max(j for j, _ in ijs) + 1 + pad_cells)
        roi_nx, roi_ny = max(1, i_max - i_min), max(1, j_max - j_min)
        return cls(
            (grid.x0 + i_min * grid.cell, grid.y0 + j_min * grid.cell),
            (roi_nx * subdivide, roi_ny * subdivide),
            grid.cell / subdivide,
            nz=nz,
            zdiv=zdiv,
            subdivide=subdivide,
            auth_offset=(i_min, j_min),
            auth_n=(grid.nx, grid.ny),
        )

    @property
    def size(self) -> np.ndarray:
        return np.array([self.voxel, self.voxel, self.voxel / self.zdiv] if self.nz else [self.voxel, self.voxel])

    @property
    def dim(self) -> int:
        return 3 if self.nz else 2

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.n, self.nz) if self.nz else self.n

    @property
    def origin(self) -> np.ndarray:
        return np.array([*self.lo, -self.voxel / 2] if self.nz else self.lo, dtype=float)

    def voxels(self, counts: np.ndarray) -> np.ndarray:
        if self.zdiv == 1 or not self.nz:
            return counts
        return counts.reshape(*self.n, self.nz // self.zdiv, self.zdiv).sum(axis=3)

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.lo[0] + (np.arange(self.n[0]) + 0.5) * self.voxel
        ys = self.lo[1] + (np.arange(self.n[1]) + 0.5) * self.voxel
        return np.meshgrid(xs, ys, indexing="ij")

    def cell(self, xy: tuple[float, float] | np.ndarray) -> tuple[int, int]:
        return (int(np.floor((xy[0] - self.lo[0]) / self.voxel)), int(np.floor((xy[1] - self.lo[1]) / self.voxel)))

    def _authority_dims(self) -> tuple[int, int, int, int]:
        s = self.subdivide
        roi_nx, roi_ny = self.n[0] // s, self.n[1] // s
        anx, any_ = self.auth_n if self.auth_n is not None else (roi_nx, roi_ny)
        return anx, any_, roi_nx, roi_ny

    def cells_to_mask(self, cells: Iterable[int]) -> np.ndarray:
        """Convert 1D `AuthorityGrid` cell indices (`j * nx + i`) into a boolean plan mask of shape `self.n`."""
        s = self.subdivide
        anx, any_, roi_nx, roi_ny = self._authority_dims()
        oi, oj = self.auth_offset
        coarse = np.zeros((roi_nx, roi_ny), dtype=bool)
        idx = np.fromiter((int(c) for c in cells if 0 <= int(c) < anx * any_), dtype=np.int64)
        if idx.size:
            aj, ai = np.divmod(idx, anx)
            ri, rj = ai - oi, aj - oj
            in_roi = (ri >= 0) & (ri < roi_nx) & (rj >= 0) & (rj < roi_ny)
            coarse[ri[in_roi], rj[in_roi]] = True
        if s == 1:
            return coarse
        return np.repeat(np.repeat(coarse, s, axis=0), s, axis=1)

    def mask_to_cells(self, mask: np.ndarray) -> frozenset[int]:
        """Convert a boolean plan mask of shape `self.n` back to `AuthorityGrid` cell indices (`j * nx + i`).
        When `subdivide > 1`, an authority cell is included iff all `subdivide x subdivide` sub-voxels are True."""
        if mask.shape != self.n:
            raise ValueError(f"expected mask of shape {self.n}, got {mask.shape}")
        s = self.subdivide
        anx, _, roi_nx, roi_ny = self._authority_dims()
        oi, oj = self.auth_offset
        coarse = mask if s == 1 else mask.reshape(roi_nx, s, roi_ny, s).all(axis=(1, 3))
        ri, rj = np.nonzero(coarse)
        return frozenset(int((rj_k + oj) * anx + (ri_k + oi)) for ri_k, rj_k in zip(ri.tolist(), rj.tolist(), strict=False))

    def carve(self, origins: np.ndarray, ends: np.ndarray, max_samples: int = 4_000_000,
              return_pairs: bool = False):
        """Count, per voxel, how many segments `origin -> end` cross its interior (at most once per segment/voxel)."""
        o = np.atleast_2d(np.asarray(origins, dtype=float))
        e = np.atleast_2d(np.asarray(ends, dtype=float))
        if o.shape[0] == 0 or e.shape[0] == 0 or o.size == 0 or e.size == 0:
            empty = np.zeros(self.shape, dtype=np.int64)
            return (empty, np.empty((0, 2), dtype=np.int64)) if return_pairs else empty
        shape = np.array(self.shape)
        total_size = int(np.prod(shape))
        counts = np.zeros(total_size, dtype=np.int64)
        pairs = []
        d = e - o
        length = np.linalg.norm(d, axis=1)
        cell = self.size
        lo, hi = self.origin, self.origin + shape * cell
        big = max(float(np.abs(o).max(initial=0.0)), float(np.abs(e).max(initial=0.0)), float(np.abs(lo).max()),
                  float(np.abs(hi).max()), 1.0)
        edge = np.maximum(EDGE, 64 * np.finfo(float).eps * big / cell)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        still = d == 0
        inside = (o >= lo) & (o <= hi)
        t_near = np.where(still, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
        t_far = np.where(still, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
        t_in = np.maximum(t_near.max(axis=1), 0.0)
        t_out = np.minimum(t_far.min(axis=1), 1.0)
        rays = np.flatnonzero((length > 0) & (t_out > t_in))
        if rays.size == 0:
            empty = counts.reshape(self.shape)
            return (empty, np.empty((0, 2), dtype=np.int64)) if return_pairs else empty
        step = np.full(len(o), self.voxel / 2)
        if self.nz and self.zdiv > 1:
            with np.errstate(divide="ignore"):
                step = np.minimum(step, cell[2] / (np.abs(d[:, 2]) / np.maximum(length, 1e-300)))
        n_s = np.floor((t_out[rays] - t_in[rays]) * length[rays] / step[rays]).astype(np.int64) + 1
        start = 0
        while start < rays.size:
            stop = start + max(1, int(np.searchsorted(np.cumsum(n_s[start:]), max_samples)))
            sel, ns = rays[start:stop], n_s[start:stop]
            ray = np.repeat(sel, ns)
            j = np.arange(ns.sum()) - np.repeat(np.cumsum(ns) - ns, ns)
            t = t_in[ray] + j * (step[ray] / length[ray])
            p = o[ray] + d[ray] * t[:, None]
            f = (p - lo) / cell
            ijk = np.floor(f).astype(np.int64)
            ok = np.all((ijk >= 0) & (ijk < shape) & (f - ijk >= edge) & (f - ijk <= 1 - edge), axis=1)
            key = np.where(ok, np.ravel_multi_index(np.where(ok[:, None], ijk, 0).T, self.shape), -1)
            keep = np.ones(key.size, dtype=bool)
            keep[1:] = (key[1:] != key[:-1]) | (ray[1:] != ray[:-1])
            keep &= key >= 0
            counts += np.bincount(key[keep], minlength=total_size)
            if return_pairs:
                pairs.append(np.stack([ray[keep], key[keep]], axis=1))
            start = stop
        counts = counts.reshape(self.shape)
        return (counts, np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=np.int64)) if return_pairs else counts


class Evidence:
    """State-based grow-only free-ray counter per observer on one grid and freeze horizon."""

    def __init__(self, grid: VoxelGrid, event=None, horizon: float = -math.inf):
        self.grid, self.event, self.horizon = grid, event, horizon
        self.by: dict[str, np.ndarray] = {}
        self.batches: dict[str, int] = {}

    def add(self, observer: str, batch: int, origins, ends, times) -> int:
        if batch != self.batches.get(observer, 0):
            raise ValueError(f"{observer}: batch {batch} handed over, batch {self.batches.get(observer, 0)} expected")
        origins = np.atleast_2d(np.asarray(origins, dtype=float))
        ends = np.atleast_2d(np.asarray(ends, dtype=float))
        times_arr = np.broadcast_to(np.asarray(times, dtype=float), (len(origins),))
        late = times_arr >= self.horizon
        got = self.grid.carve(origins[late], ends[late]) if int(late.sum()) > 0 else np.zeros(self.grid.shape, dtype=np.int64)
        self.by[observer] = self.by.get(observer, 0) + got
        self.batches[observer] = batch + 1
        return int(late.sum())

    def merge(self, other: Evidence) -> Evidence:
        if (other.grid, other.event, other.horizon) != (self.grid, self.event, self.horizon):
            raise ValueError("evidence of another grid, event or freeze horizon")
        for name, counts in other.by.items():
            self.by[name] = np.maximum(self.by[name], counts) if name in self.by else counts.copy()
            self.batches[name] = max(self.batches.get(name, 0), other.batches.get(name, 0))
        return self

    def total(self) -> np.ndarray:
        out = np.zeros(self.grid.shape, dtype=np.int64)
        for counts in self.by.values():
            out += counts
        return out


# ---- Machine rigid/articulated shape discretization --------------------------------------------------------------
@dataclass(frozen=True)
class Box:
    cx: float
    cy: float
    cz: float
    lx: float
    ly: float
    lz: float
    kind: str = SOLID

    def reach(self) -> float:
        return math.hypot(abs(self.cx) + self.lx / 2, abs(self.cy) + self.ly / 2)

    @property
    def z_lo(self) -> float:
        return self.cz - self.lz / 2

    @property
    def z_hi(self) -> float:
        return self.cz + self.lz / 2

    @property
    def z_far(self) -> float:
        return max(abs(self.z_lo), abs(self.z_hi))


@dataclass(frozen=True)
class Part:
    name: str
    boxes: tuple[Box, ...]


@dataclass(frozen=True)
class Shape:
    name: str
    parts: tuple[Part, ...]

    def all_boxes(self) -> list[Box]:
        return [b for p in self.parts for b in p.boxes]


@dataclass(frozen=True)
class Tolerance:
    tilt: float = math.radians(3.0)
    ground: float = 0.05
    margin: float = 0.03


DEFAULT_TOLERANCE = Tolerance()


@dataclass
class Bin:
    yaw: float
    solids: list[tuple[int, int, np.ndarray]]
    outer: np.ndarray
    sweep: np.ndarray


@dataclass
class Model:
    name: str
    voxel: float
    dim: int
    n_yaw: int
    nz: int
    radius: int
    parts: list[list[Bin]] = field(default_factory=list)
    line: list[int] = field(default_factory=list)
    cache: dict = field(default_factory=dict, repr=False)
    zdiv: int = 1
    margin: float = 0.0
    ground: float = 0.0
    sweep_z: tuple[float, float] | None = None

    def yaw_bin(self, yaw: float) -> int:
        return int(round(yaw / (2 * math.pi / self.n_yaw))) % self.n_yaw


def bands(inner: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    out, k, nz = [], 0, inner.shape[2]
    while k < nz:
        fp = inner[:, :, k]
        if not fp.any():
            k += 1
            continue
        j = k
        while j + 1 < nz and np.array_equal(inner[:, :, j + 1], fp):
            j += 1
        out.append((k, j, fp.copy()))
        k = j + 1
    return out


def line_bound(inner: np.ndarray, dim: int) -> int:
    if not inner.any():
        return 0
    ext = [int(np.any(inner, axis=tuple(a for a in range(3) if a != ax)).sum()) for ax in range(3)]
    return min(int(inner.sum()), sum(ext[:dim]) - (dim - 1))


def layers(voxel: float, z_top: float, zdiv: int) -> int:
    return (int(math.floor(z_top / voxel + 0.5)) + 1) * zdiv


def build_model(shape: Shape, voxel: float, dim: int = 3, n_yaw: int = 72, z_top: float = 3.6,
                tol: Tolerance = DEFAULT_TOLERANCE, zdiv: int = 4) -> Model:
    a = voxel
    hd = a * math.sqrt(2) / 2
    dyaw = math.pi / n_yaw
    if not (0 <= tol.tilt < math.pi / 2 and tol.ground >= 0 and tol.margin >= 0):
        raise ValueError(f"invalid tolerance: {tol}")
    st, ct = math.sin(tol.tilt), 1 - math.cos(tol.tilt)
    zdiv = zdiv if dim == 3 else 1
    nz = layers(a, z_top, zdiv) if dim == 3 else 1
    vz = a / zdiv
    boxes = shape.all_boxes()
    reach = max(b.reach() for b in boxes)
    worst = 2 * hd + reach * dyaw + max(b.z_far for b in boxes) * st + reach * ct + tol.margin + GUARD
    r = int(math.ceil((reach + worst) / a)) + 1
    ax = np.arange(-r, r + 1) * a
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    rho = np.hypot(X, Y)
    model = Model(shape.name, a, dim, n_yaw, nz, r, zdiv=zdiv, margin=tol.margin, ground=tol.ground)
    sweep_z = [math.inf, -math.inf]
    for part in shape.parts:
        bins, line = [], 0
        for k in range(n_yaw):
            yaw = 2 * math.pi * k / n_yaw
            c, s = math.cos(yaw), math.sin(yaw)
            inner = np.zeros((2 * r + 1, 2 * r + 1, nz), dtype=bool)
            outer = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
            sweep = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
            for box in part.boxes:
                over_x = np.abs(c * X + s * Y - box.cx) - box.lx / 2
                over_y = np.abs(-s * X + c * Y - box.cy) - box.ly / 2
                v = tol.ground + (box.reach() + 2 * hd) * st + box.z_far * ct + tol.margin + GUARD
                h_out = 2 * hd + box.reach() * dyaw + box.z_far * st + box.reach() * ct + tol.margin + GUARD
                near = np.hypot(np.maximum(over_x, 0), np.maximum(over_y, 0)) <= h_out
                if box.kind == SWEEP:
                    sweep |= near
                    sweep_z = [min(sweep_z[0], box.z_lo - v), max(sweep_z[1], box.z_hi + v)]
                else:
                    outer |= near
                if box.kind != SOLID:
                    continue
                far = rho + 2 * hd
                h_in = 2 * hd + far * dyaw + box.z_far * st + far * ct + tol.margin + GUARD
                fp = (over_x + h_in <= 0) & (over_y + h_in <= 0)
                if dim == 2:
                    inner[:, :, 0] |= fp
                    continue
                k_lo = max(int(math.ceil((box.z_lo + v + a / 2) / vz + GUARD)), zdiv)
                k_hi = min(int(math.floor((box.z_hi - v + a / 2) / vz - GUARD)) - 1, nz - 1)
                if k_lo <= k_hi:
                    inner[:, :, k_lo:k_hi + 1] |= fp[:, :, None]
            bins.append(Bin(yaw, bands(inner), outer, sweep))
            line = max(line, line_bound(inner, dim))
        model.parts.append(bins)
        model.line.append(line)
    if sweep_z[0] <= sweep_z[1] and dim == 3:
        model.sweep_z = (sweep_z[0], sweep_z[1])
    return model


def from_masks(name: str, parts: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]], voxel: float = 1.0) -> Model:
    r = parts[0][0][0].shape[0] // 2
    model = Model(name, voxel, 2, len(parts[0]), 1, r)
    for part in parts:
        bins, line = [], 0
        for k, (inner, outer, sweep) in enumerate(part):
            inner3 = inner[:, :, None]
            bins.append(Bin(2 * math.pi * k / len(part), bands(inner3), outer.copy(), sweep.copy()))
            line = max(line, line_bound(inner3, 2))
        model.parts.append(bins)
        model.line.append(line)
    return model


def any_angle(model: Model) -> Model:
    side = 2 * model.radius + 1
    out = Model(model.name + ", any angle", model.voxel, model.dim, 1, model.nz, model.radius, zdiv=model.zdiv,
                margin=model.margin, ground=model.ground, sweep_z=model.sweep_z)
    for part in model.parts:
        inner = np.ones((side, side, model.nz), dtype=bool)
        outer = np.zeros((side, side), dtype=bool)
        sweep = np.zeros((side, side), dtype=bool)
        for b in part:
            here = np.zeros_like(inner)
            for k_lo, k_hi, fp in b.solids:
                here[:, :, k_lo:k_hi + 1] |= fp[:, :, None]
            inner &= here
            outer |= b.outer
            sweep |= b.sweep
        out.parts.append([Bin(0.0, bands(inner), outer, sweep)])
        out.line.append(line_bound(inner, model.dim))
    return out


def disc_shape(name: str, inner_radius: float, outer_radius: float, height: float = 2.0) -> Shape:
    """Conservative axis-symmetric cylindrical/square-core approximation from a known body radius."""
    core_side = max(0.2, inner_radius * math.sqrt(2.0))
    outer_side = max(core_side, outer_radius * 2.0)
    return Shape(name, (Part("body", (
        Box(0.0, 0.0, height / 2.0, core_side, core_side, height * 0.8, SOLID),
        Box(0.0, 0.0, height / 2.0, outer_side, outer_side, height, SHELL),
    )),))


def build_disc_model(
    name: str,
    inner_radius: float,
    outer_radius: float,
    voxel: float,
    *,
    dim: int = 2,
    height: float = 2.0,
    z_top: float = 3.6,
    tol: Tolerance = DEFAULT_TOLERANCE,
    zdiv: int = 4,
) -> Model:
    """Exact rotationally invariant (`n_yaw=1`) cylindrical/disc model without inscribed-square or yaw-bin shrinkage."""
    if not (0 < inner_radius <= outer_radius and voxel > 0):
        raise ValueError("require 0 < inner_radius <= outer_radius and voxel > 0")
    a = voxel
    hd = a * math.sqrt(2.0) / 2.0
    st, ct = math.sin(tol.tilt), 1.0 - math.cos(tol.tilt)
    zdiv = zdiv if dim == 3 else 1
    nz = layers(a, z_top, zdiv) if dim == 3 else 1
    vz = a / zdiv
    h_out = 2.0 * hd + height * st + outer_radius * ct + tol.margin + GUARD
    r = int(math.ceil((outer_radius + h_out) / a)) + 1
    ax = np.arange(-r, r + 1) * a
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    rho = np.hypot(X, Y)
    outer = rho <= outer_radius + h_out
    h_in = 2.0 * hd + height * st + (rho + 2.0 * hd) * ct + tol.margin + GUARD
    fp = (rho + h_in) <= inner_radius
    inner = np.zeros((2 * r + 1, 2 * r + 1, nz), dtype=bool)
    if dim == 2:
        inner[:, :, 0] = fp
    else:
        v = tol.ground + (inner_radius + 2.0 * hd) * st + height * ct + tol.margin + GUARD
        k_lo = max(int(math.ceil((0.2 + v + a / 2.0) / vz + GUARD)), zdiv)
        k_hi = min(int(math.floor((height - v + a / 2.0) / vz - GUARD)) - 1, nz - 1)
        if k_lo <= k_hi:
            inner[:, :, k_lo:k_hi + 1] = fp[:, :, None]
    sweep = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
    model = Model(name, a, dim, 1, nz, r, zdiv=zdiv, margin=tol.margin, ground=tol.ground)
    model.parts.append([Bin(0.0, bands(inner), outer, sweep)])
    model.line.append(line_bound(inner, dim))
    return model


def carrier_shape() -> Shape:
    return Shape("carrier", (Part("body", (
        Box(0.0, 1.2, 0.45, 4.6, 0.5, 0.9),
        Box(0.0, -1.2, 0.45, 4.6, 0.5, 0.9),
        Box(0.0, 0.0, 0.85, 4.6, 2.9, 0.8),
        Box(1.7, -0.75, 1.65, 1.2, 1.2, 0.8),
        Box(1.7, 0.65, 2.05, 1.2, 1.2, 1.6, SHELL),
        Box(-0.7, 0.0, 1.85, 3.2, 2.7, 1.2, SHELL),
    )),))


def dozer_shape() -> Shape:
    return Shape("dozer", (Part("body", (
        Box(0.0, 0.95, 0.4, 3.2, 0.5, 0.8),
        Box(0.0, -0.95, 0.4, 3.2, 0.5, 0.8),
        Box(0.0, 0.0, 0.8, 3.2, 2.4, 0.8),
        Box(0.8, 0.0, 1.55, 1.5, 1.2, 0.7),
        Box(-0.6, 0.0, 2.05, 1.5, 1.5, 1.7, SHELL),
        Box(2.1, 0.0, 0.6, 0.7, 3.2, 1.2, PLATE),
    )),))


def excavator_shape(reach: float = 9.5, front_top: float = 9.0) -> Shape:
    return Shape("excavator", (
        Part("undercarriage", (
            Box(0.0, 1.15, 0.45, 4.2, 0.6, 0.9),
            Box(0.0, -1.15, 0.45, 4.2, 0.6, 0.9),
            Box(0.0, 0.0, 0.8, 3.4, 2.4, 0.6),
        )),
        Part("upper", (
            Box(-1.3, 0.0, 1.75, 2.4, 2.6, 1.3),
            Box(0.7, 0.8, 2.05, 1.6, 1.0, 1.9, SHELL),
            Box(0.4, -0.6, 1.6, 1.4, 1.4, 1.0, SHELL),
            Box(reach / 2, -0.2, front_top / 2, reach, 1.3, front_top, SWEEP),
        )),
    ))


# ---- FFT correlation engine and certificate ----------------------------------------------------------------------
@dataclass
class Lapsed:
    name: str
    model: Model
    impossible: np.ndarray | None = None
    outside: bool = False


@dataclass
class Certificate:
    release: np.ndarray
    blocked: dict[str, np.ndarray]
    feasible: dict[str, list[np.ndarray]]
    pad: int
    thr: dict[str, int] = field(default_factory=dict)
    thin: dict[str, bool] = field(default_factory=dict)

    def alive(self, name: str) -> np.ndarray:
        out = None
        for part in self.feasible[name]:
            here = part.any(axis=0)
            out = here if out is None else out & here
        return out


class PlanarFft:
    """Padded 2D real-FFT correlation/convolution helper using `numpy.fft`."""

    def __init__(self, n: tuple[int, int], pad: int):
        self.n, self.pad = n, pad
        self.p = (n[0] + 2 * pad, n[1] + 2 * pad)
        self.m = tuple(next_fast_fft_len(q + pad) for q in self.p)

    def on_grid(self, a: np.ndarray, fill: float = 0.0) -> np.ndarray:
        out = np.full(self.m, float(fill))
        out[self.pad:self.pad + self.n[0], self.pad:self.pad + self.n[1]] = a
        return out

    def on_positions(self, a: np.ndarray) -> np.ndarray:
        out = np.zeros(self.m)
        out[:self.p[0], :self.p[1]] = a
        return out

    def kernel(self, model: Model | None, key, mask: np.ndarray) -> np.ndarray:
        cache = model.cache if model is not None and CACHE_KERNELS else {}
        ckey = (self.m, key)
        if ckey not in cache:
            r = mask.shape[0] // 2
            k = np.zeros(self.m)
            k[np.ix_(np.arange(-r, r + 1) % self.m[0], np.arange(-r, r + 1) % self.m[1])] = mask
            cache[ckey] = np.fft.rfft2(k)
        return cache[ckey]

    def back(self, spectrum: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(spectrum, s=self.m)

    def crop(self, a: np.ndarray) -> np.ndarray:
        return a[self.pad:self.pad + self.n[0], self.pad:self.pad + self.n[1]]


def disc(radius_cells: float) -> np.ndarray:
    r = int(math.floor(radius_cells))
    ax = np.arange(-r, r + 1)
    return (ax[:, None] ** 2 + ax[None, :] ** 2) <= radius_cells ** 2 + 1e-9


def thin_reach(voxel: float, dim: int, rho: float) -> float:
    return (rho + voxel) * math.sqrt(dim)


def thin_ok(grid: VoxelGrid, model: Model, rho: float | None) -> bool:
    if rho is None:
        return False
    a, dim = grid.voxel, grid.dim
    if rho - model.margin < a * math.sqrt(dim) * (1 + STRICT):
        return False
    if dim == 2:
        return True
    top = (grid.nz // grid.zdiv - 0.5) * a
    if rho - model.ground < a / 2:
        return False
    return model.sweep_z is None or model.sweep_z[1] - rho < top


def certify(grid: VoxelGrid, counts: np.ndarray, lapsed: list[Lapsed], scope: np.ndarray | None = None,
            n_rays: int = 1, rho: float | None = None) -> Certificate:
    """Compute the sound, monotone, optimal free-ray sieve certificate over `scope`."""
    nx, ny = grid.n
    a, dim = grid.voxel, grid.dim
    if not (n_rays >= 1 and counts.shape == grid.shape and (dim == 2 or grid.nz % grid.zdiv == 0)):
        raise ValueError("counts/grid mismatch or invalid n_rays")
    scope = np.ones((nx, ny), dtype=bool) if scope is None else scope.astype(bool)
    if not lapsed:
        return Certificate(scope.copy(), {}, {}, 0)
    stable = np.where(scope[:, :, None] if dim == 3 else scope, counts, 0)
    use_thin = {m.name: thin_ok(grid, m.model, rho) for m in lapsed}
    reach = thin_reach(a, dim, rho) / a if any(use_thin.values()) and rho is not None else 0.0
    pad = max([m.model.radius for m in lapsed] + [int(math.ceil(reach))])
    f = PlanarFft((nx, ny), pad)
    thr_thin = (n_rays - 1) * (grid.zdiv if dim == 3 else 1) + 1

    cert = Certificate(scope.copy(), {}, {}, pad, thin=use_thin)
    for mach in lapsed:
        model = mach.model
        if not (model.voxel == a and model.dim == dim and (dim == 2 or (model.nz, model.zdiv) == (grid.nz, grid.zdiv))):
            raise ValueError("model and grid differ")
        thr = (n_rays - 1) * sum(model.line) + 1
        if thr * max(len(model.parts), 1) >= 2 ** 31:
            raise OverflowError("threshold exceeds int32 bound")
        cert.thr[mach.name] = thr
        gone = None if mach.impossible is None else mach.impossible.astype(bool)
        c = np.minimum(stable, thr).astype(np.int64)
        if gone is not None:
            c = np.where(gone[:, :, None] if dim == 3 else gone, thr, c)
        csum = np.concatenate([np.zeros((nx, ny, 1), dtype=np.int64), np.cumsum(c, axis=2)], axis=2) if dim == 3 else None
        band_hat: dict[tuple[int, int], np.ndarray] = {}

        def band(
            k_lo: int,
            k_hi: int,
            csum=csum,
            c=c,
            thr=thr,
            outside=mach.outside,
            cache=band_hat,
        ) -> np.ndarray:
            if (k_lo, k_hi) not in cache:
                s = csum[:, :, k_hi + 1] - csum[:, :, k_lo] if dim == 3 else c
                cache[(k_lo, k_hi)] = np.fft.rfft2(f.on_grid(np.minimum(s, thr), fill=thr if outside else 0))
            return cache[(k_lo, k_hi)]

        crossings = []
        for p, part in enumerate(model.parts):
            s_p = np.zeros((model.n_yaw, *f.p), dtype=np.int32)
            for y, b in enumerate(part):
                if not b.solids:
                    continue
                acc = 0
                for i, (k_lo, k_hi, fp) in enumerate(b.solids):
                    acc = acc + band(k_lo, k_hi) * np.conj(f.kernel(model, ("in", p, y, i), fp))
                s_p[y] = np.minimum(np.rint(f.back(acc)[:f.p[0], :f.p[1]]), thr)
            crossings.append(s_p)
        least = [s.min(axis=0) for s in crossings]
        feasible, rigid_hat, sweep_hat = [], 0, 0
        for p, part in enumerate(model.parts):
            others = sum(least) - least[p]
            ok = (crossings[p] + others[None]) < thr
            feasible.append(ok)
            for y, b in enumerate(part):
                if not ok[y].any():
                    continue
                ok_hat = np.fft.rfft2(f.on_positions(ok[y]))
                if b.outer.any():
                    rigid_hat = rigid_hat + ok_hat * f.kernel(model, ("out", p, y), b.outer)
                if b.sweep.any():
                    sweep_hat = sweep_hat + ok_hat * f.kernel(model, ("sweep", p, y), b.sweep)
        blocked = np.zeros((nx, ny), dtype=bool)
        if not isinstance(rigid_hat, int):
            blocked |= f.crop(f.back(rigid_hat)) > 0.5
        if not isinstance(sweep_hat, int):
            swept = f.crop(f.back(sweep_hat)) > 0.5
            if use_thin[mach.name]:
                unseen = (grid.voxels(stable)[:, :, 1:] < thr_thin).any(axis=2) if dim == 3 else stable < thr_thin
                if gone is not None:
                    unseen = unseen & ~gone
                thin = f.crop(f.back(np.fft.rfft2(f.on_grid(unseen, fill=0.0 if mach.outside else 1.0))
                                     * f.kernel(None, None, disc(reach)))) > 0.5
                swept &= thin
            blocked |= swept
        if gone is not None:
            blocked &= ~gone
        cert.blocked[mach.name] = blocked
        cert.feasible[mach.name] = feasible
        cert.release &= ~blocked
    return cert


def dense_column(grid: VoxelGrid, counts: np.ndarray, scope: np.ndarray | None = None) -> np.ndarray:
    seen = (grid.voxels(counts)[:, :, 1:] >= 1).all(axis=2) if grid.dim == 3 else counts >= 1
    return seen if scope is None else seen & scope


# ---- Probabilistic mission-wide false-clearance risk budget ------------------------------------------------------
def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def required_distinct_rays(
    max_handovers: int,
    num_machines: int,
    max_pose_rays: int,
    ray_false_free_prob: float,
    risk_budget: float = 1e-6,
) -> int:
    """Smallest `n_rays >= 1` bounding mission-wide false-clearance probability below `risk_budget`.

    Bounds `K * |M| * C(N_ray, n_rays) * p_err^{n_rays} <= risk_budget` by union bound over at most `max_handovers`
    silent-peer handovers and `num_machines` machines, when at most `max_pose_rays` rays pierce the true pose's
    inner solid and each ray independently errs (spurious pass-through) with probability <= `ray_false_free_prob`.
    """
    if max_handovers <= 0 or num_machines <= 0 or ray_false_free_prob <= 0.0:
        return 1
    if not (0.0 < risk_budget < 1.0):
        raise ValueError(f"risk_budget must be in (0, 1), got {risk_budget}")
    if ray_false_free_prob >= 1.0 or max_pose_rays <= 0:
        raise ValueError("invalid ray_false_free_prob or max_pose_rays")
    log_budget = math.log(risk_budget) - math.log(max_handovers) - math.log(num_machines)
    log_p = math.log(ray_false_free_prob)
    for n_rays in range(1, max_pose_rays + 1):
        if _log_comb(max_pose_rays, n_rays) + n_rays * log_p <= log_budget:
            return n_rays
    raise ValueError("risk_budget cannot be met within max_pose_rays for the given ray_false_free_prob")


Grid = VoxelGrid
build = build_model
