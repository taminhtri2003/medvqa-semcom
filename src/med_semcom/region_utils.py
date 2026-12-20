"""Non-overlapping grid regions with exact integer coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    index: int
    row: int
    col: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def area(self) -> int:
        return (self.y1 - self.y0) * (self.x1 - self.x0)

    def slice(self) -> tuple[slice, slice]:
        return slice(self.y0, self.y1), slice(self.x0, self.x1)


def grid_regions(h: int, w: int, rows: int, cols: int) -> list[Region]:
    """Partition an h x w image into rows x cols cells; boundaries are rounded linspace (exact cover)."""
    ys = np.round(np.linspace(0, h, rows + 1)).astype(int)
    xs = np.round(np.linspace(0, w, cols + 1)).astype(int)
    out = []
    for r in range(rows):
        for c in range(cols):
            out.append(Region(r * cols + c, r, c, int(ys[r]), int(ys[r + 1]), int(xs[c]), int(xs[c + 1])))
    return out


def box_region_overlap(box_xywh: tuple[float, float, float, float], reg: Region) -> float:
    """Fraction of the region's area covered by the box."""
    x, y, bw, bh = box_xywh
    ix = max(0.0, min(x + bw, reg.x1) - max(x, reg.x0))
    iy = max(0.0, min(y + bh, reg.y1) - max(y, reg.y0))
    return ix * iy / max(1, reg.area)
