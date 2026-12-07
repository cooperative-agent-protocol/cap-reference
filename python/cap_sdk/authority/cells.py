# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The site's cells: a grid on the ground that the arbiter and every gate number alike (RFC-0004).

A cell is a square of the grid, named by one number. What a machine can touch is given as discs (a point and a
radius: the body's circle grown by the position's uncertainty and the stopping distance); the cells of a disc are all
that the closed disc touches, so a cell is never left out by rounding.

Ground outside the grid has no cells, and a machine whose centre stays on the grid needs none. Two discs that overlap
have a common point on the line between their centres, and the grid is convex: two bodies whose centres are on the
grid cannot touch one another without touching a common cell. `Grid.at` says whether a point is on the grid; a drive
lets its machine's centre go nowhere else.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    x0: float          # the grid's corner with the smallest coordinates (m, in the site's frame)
    y0: float
    cell: float        # a cell's side (m)
    nx: int            # cells along x
    ny: int            # cells along y

    def __post_init__(self) -> None:
        if not (self.cell > 0 and self.nx > 0 and self.ny > 0 and self.nx * self.ny < 2 ** 32
                and all(math.isfinite(v) for v in (self.x0, self.y0, self.cell))):
            raise ValueError(f"not a grid: {self}")

    def spec(self) -> str:
        """The grid as a text that two processes with the same grid write alike (what a site's fingerprint reads)."""
        return f"{self.x0!r},{self.y0!r},{self.cell!r},{self.nx},{self.ny}"

    @property
    def size(self) -> int:
        return self.nx * self.ny

    # ---- cells ---------------------------------------------------------------------------------------------------
    def at(self, x: float, y: float) -> int | None:
        """The cell that holds the point, or None outside the grid."""
        i, j = math.floor((x - self.x0) / self.cell), math.floor((y - self.y0) / self.cell)
        return j * self.nx + i if 0 <= i < self.nx and 0 <= j < self.ny else None

    def center(self, c: int) -> tuple[float, float]:
        j, i = divmod(c, self.nx)
        return self.x0 + (i + 0.5) * self.cell, self.y0 + (j + 0.5) * self.cell

    def corners(self, c: int) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of a cell."""
        j, i = divmod(c, self.nx)
        return (self.x0 + i * self.cell, self.y0 + j * self.cell,
                self.x0 + (i + 1) * self.cell, self.y0 + (j + 1) * self.cell)

    def disc(self, x: float, y: float, r: float) -> frozenset[int]:
        """Every cell of the grid that the closed disc touches."""
        s = self.cell
        tol = 1e-9 * max(1.0, abs(x), abs(y), r)                 # a cell that is touched within rounding is touched
        r = max(0.0, r) + tol
        i0 = max(0, math.floor((x - r - self.x0) / s))
        i1 = min(self.nx - 1, math.floor((x + r - self.x0) / s))
        j0 = max(0, math.floor((y - r - self.y0) / s))
        j1 = min(self.ny - 1, math.floor((y + r - self.y0) / s))
        out = []
        r2 = r * r
        for j in range(j0, j1 + 1):
            ymin = self.y0 + j * s
            dy = ymin - y if y < ymin else y - (ymin + s) if y > ymin + s else 0.0
            if dy * dy > r2:
                continue
            for i in range(i0, i1 + 1):
                xmin = self.x0 + i * s
                dx = xmin - x if x < xmin else x - (xmin + s) if x > xmin + s else 0.0
                if dx * dx + dy * dy <= r2:
                    out.append(j * self.nx + i)
        return frozenset(out)

    def swept(self, points: Iterable[tuple[float, float]], r: float) -> frozenset[int]:
        """The cells touched by a disc of radius r that visits the points in turn, moving straight from each to
        the next. Exact: a cell is in the set if and only if the moving disc touches it, so a part of a way never
        has a cell that the whole way lacks."""
        cells: set[int] = set()
        last: tuple[float, float] | None = None
        n = 0
        for x, y in points:
            n += 1
            if last is not None:
                self._capsule(last[0], last[1], x, y, r, cells)
            last = (x, y)
        if n == 1 and last is not None:
            cells |= self.disc(last[0], last[1], r)
        return frozenset(cells)

    def _capsule(self, ax: float, ay: float, bx: float, by: float, r: float, out: set[int]) -> None:
        """Adds the cells within r of the segment from a to b."""
        s = self.cell
        r = max(0.0, r) + 1e-9 * max(1.0, abs(ax), abs(ay), abs(bx), abs(by), r)
        i0 = max(0, math.floor((min(ax, bx) - r - self.x0) / s))
        i1 = min(self.nx - 1, math.floor((max(ax, bx) + r - self.x0) / s))
        j0 = max(0, math.floor((min(ay, by) - r - self.y0) / s))
        j1 = min(self.ny - 1, math.floor((max(ay, by) + r - self.y0) / s))
        dx, dy = bx - ax, by - ay
        len2 = dx * dx + dy * dy
        r2 = r * r
        far2 = (r + s * 0.70710678118654757) ** 2                 # the centre this far from the way: not touched
        half = s / 2.0

        def to_way2(px: float, py: float) -> float:              # a point's distance to the segment, squared
            if len2 == 0.0:
                return (px - ax) ** 2 + (py - ay) ** 2
            t = ((px - ax) * dx + (py - ay) * dy) / len2
            t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
            return (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2

        for j in range(j0, j1 + 1):
            ymin = self.y0 + j * s
            ymax, cy = ymin + s, ymin + half
            for i in range(i0, i1 + 1):
                xmin = self.x0 + i * s
                xmax, cx = xmin + s, xmin + half
                d2 = to_way2(cx, cy)
                if d2 > far2:
                    continue
                if d2 > r2:
                    # the square against the segment: nearest are an end of the segment and the square, or a
                    # corner of the square and the segment - unless the segment crosses the square
                    ex = xmin - ax if ax < xmin else ax - xmax if ax > xmax else 0.0
                    ey = ymin - ay if ay < ymin else ay - ymax if ay > ymax else 0.0
                    d2 = ex * ex + ey * ey
                    if d2 > r2:
                        ex = xmin - bx if bx < xmin else bx - xmax if bx > xmax else 0.0
                        ey = ymin - by if by < ymin else by - ymax if by > ymax else 0.0
                        d2 = ex * ex + ey * ey
                    if d2 > r2:
                        d2 = min(to_way2(xmin, ymin), to_way2(xmax, ymin), to_way2(xmin, ymax), to_way2(xmax, ymax))
                    if d2 > r2 and not self._crosses(ax, ay, dx, dy, xmin, ymin, xmax, ymax):
                        continue
                out.add(j * self.nx + i)

    @staticmethod
    def _crosses(ax: float, ay: float, dx: float, dy: float, xmin: float, ymin: float, xmax: float,
                 ymax: float) -> bool:
        """The segment from a to a + d has a point in the rectangle."""
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, ax - xmin), (dx, xmax - ax), (-dy, ay - ymin), (dy, ymax - ay)):
            if p == 0.0:
                if q < 0.0:
                    return False
                continue
            t = q / p
            if p < 0.0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
        return True
