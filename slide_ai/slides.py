"""Static slides of MEC ("sliders" of the map Impossible Slide): lanes that carry the hero in a straight line.

What the map script does (StaticSlide.ts, Slide, CheckTerrain, To_turn_on_slide):
- a hero that slides (not walking) and ENTERS the ENTRY rectangle (an enter event of a region: one that is already in it,
  released there by another lane, is not taken) (x1, y1, x2, y2) is taken by the lane: its
  slide speed becomes the lane speed and it is turned to the lane angle (instantly; with `canTurnAngle`, it turns
  to it first, at the terrain's turn rate, then may steer within +-canTurnAngle of it);
- while in the lane, clicks are ignored (no `canTurnAngle`), the terrain is not checked at all (a death terrain
  under the lane does not kill), only monsters kill;
- leaving the bounding box of the four points (+-64) kills the hero ("left static slide sideways");
- entering the EXIT rectangle (x3, y3, x4, y4) releases the hero: the terrain is read again at the next check.
The rectangles are the cells of 32 x 32 they touch (a region of the engine), at least one cell.
A lane at an angle that is not a multiple of 90 (Penguin Slide level 10: 45 and 225) has for entry and for exit a row of
squares of 32 along the segment from (x1, y1) to (x2, y2) (MEC createDiagonalRegions: one every 32 units, each from its
point to its point + 32), not the rectangle of the two points: that square of 600 x 600 took the hero anywhere in it,
the deadly ground between the two bands of a slider included, and the AIs died there (2026-11-26). The box the hero must
not leave is the rectangle of the four points, +-64, at any angle (StaticSlide.isInRegion).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from .physics import SLIDE_PERIOD

REGION_CELL = 32.0
BOX_MARGIN = 64.0
ALIGNED_TOLERANCE = 0.5      # degrees: aligned with the lane (ALIGNED_ANGLE_TOLERANCE)
MAX_FORCED_STEPS = 80        # planner: steps simulated after the horizon while the hero is still in a lane


def _diagonal_boxes(ax, ay, bx, by, size=REGION_CELL):
    """MEC createDiagonalRegions, each square widened to the cells of the engine (toRegionCells)."""
    n = int(math.floor(math.hypot(bx - ax, by - ay) / size))
    if n <= 0:
        return [_cells(ax, ay, bx, by)]
    sx, sy = (bx - ax) / n, (by - ay) / n
    return [_cells(ax + i * sx, ay + i * sy, ax + i * sx + size, ay + i * sy + size) for i in range(n)]


def _cells(ax, ay, bx, by):
    x0 = math.floor(min(ax, bx) / REGION_CELL) * REGION_CELL
    y0 = math.floor(min(ay, by) / REGION_CELL) * REGION_CELL
    x1 = max(math.ceil(max(ax, bx) / REGION_CELL) * REGION_CELL, x0 + REGION_CELL)
    y1 = max(math.ceil(max(ay, by) / REGION_CELL) * REGION_CELL, y0 + REGION_CELL)
    return x0, y0, x1, y1


class StaticSlides:
    """The lanes of a level, as arrays (n, 4) ready for the compiled planner."""

    def __init__(self, items: list):
        n = len(items)
        self.n = n
        self.ent = np.zeros((n, 4))
        self.ext = np.zeros((n, 4))
        self.ang = np.zeros(n)           # degrees
        self.mv = np.zeros(n)            # distance per slide period (speed * SLIDE_PERIOD)
        self.speed = np.zeros(n)
        self.cta = np.zeros(n)           # canTurnAngle (0: none)
        self.box = np.zeros((n, 4))
        self.key = []                    # (x1, y1) of the map: identifies the lane in the game state
        eb, xb = [], []                  # squares of the entries and of the exits: (x1, y1, x2, y2, lane)
        for k, s in enumerate(items):
            if s["angle"] % 90 != 0:
                ents = _diagonal_boxes(s["x1"], s["y1"], s["x2"], s["y2"])
                exts = _diagonal_boxes(s["x3"], s["y3"], s["x4"], s["y4"])
            else:
                ents = [_cells(s["x1"], s["y1"], s["x2"], s["y2"])]
                exts = [_cells(s["x3"], s["y3"], s["x4"], s["y4"])]
            eb += [tuple(b) + (k,) for b in ents]
            xb += [tuple(b) + (k,) for b in exts]
            self.ent[k] = (min(b[0] for b in ents), min(b[1] for b in ents), max(b[2] for b in ents), max(b[3] for b in ents))
            self.ext[k] = (min(b[0] for b in exts), min(b[1] for b in exts), max(b[2] for b in exts), max(b[3] for b in exts))
            self.ang[k] = float(s["angle"]) % 360.0
            self.speed[k] = float(s["speed"])
            self.mv[k] = float(s["speed"]) * SLIDE_PERIOD
            self.cta[k] = float(s.get("canTurnAngle") or 0.0)
            xs = (s["x1"], s["x2"], s["x3"], s["x4"])
            ys = (s["y1"], s["y2"], s["y3"], s["y4"])
            self.box[k] = (min(xs) - BOX_MARGIN, min(ys) - BOX_MARGIN, max(xs) + BOX_MARGIN, max(ys) + BOX_MARGIN)
            self.key.append((int(s["x1"]), int(s["y1"])))
        self.ent_boxes = np.array(eb, dtype=np.float64).reshape(-1, 5)      # (the kernel's s_ent / s_ext)
        self.ext_boxes = np.array(xb, dtype=np.float64).reshape(-1, 5)

    @classmethod
    def from_level_json(cls, level_json: dict):
        items = level_json.get("staticSlides") or []
        return cls(items) if items else None

    def find(self, x1, y1) -> int:
        """Index of the lane whose entry starts at (x1, y1) (what control.lua sends), -1 if none."""
        try:
            return self.key.index((int(round(x1)), int(round(y1))))
        except ValueError:
            return -1

    @staticmethod
    def _inside(boxes, x, y):
        return (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])

    def in_entry(self, k, x, y) -> bool:
        b = self.ent_boxes[self.ent_boxes[:, 4] == k]
        return bool(self._inside(b, x, y).any())

    def entry_at(self, x, y) -> int:
        hit = self.ent_boxes[self._inside(self.ent_boxes, x, y)]
        return int(hit[0, 4]) if len(hit) else -1

    def entries_at(self, x, y) -> frozenset:
        """The lanes whose entry contains (x, y)."""
        return frozenset(int(k) for k in self.ent_boxes[self._inside(self.ent_boxes, x, y), 4])

    def in_exit(self, k, x, y) -> bool:
        b = self.ext_boxes[self.ext_boxes[:, 4] == k]
        return bool(self._inside(b, x, y).any())

    def in_box(self, k, x, y) -> bool:
        b = self.box[k]
        return b[0] <= x <= b[2] and b[1] <= y <= b[3]

    def points(self) -> np.ndarray:
        """All the corners (to size the raster of the level)."""
        return np.concatenate([self.ent.reshape(-1, 2)[:, :], self.ext.reshape(-1, 2)[:, :],
                               self.box.reshape(-1, 2)[:, :]])

    def links(self, origin, cell, gx, gy):
        """Distance-field links [((j, i) start, (j, i) landing, length)]: from each cell of an entry, straight along
        the lane to the first cell of the exit; none if the ray leaves the lane's box first (certain death)."""
        out = []
        for k in range(self.n):
            e = self.ent[k]
            a = math.radians(self.ang[k])
            ux, uy = math.cos(a), math.sin(a)
            i0 = max(0, int(math.floor((e[0] - origin[0]) / cell)))
            i1 = min(gx - 1, int(math.floor((e[2] - origin[0]) / cell)))
            j0 = max(0, int(math.floor((e[1] - origin[1]) / cell)))
            j1 = min(gy - 1, int(math.floor((e[3] - origin[1]) / cell)))
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    x = origin[0] + cell * (i + 0.5)
                    y = origin[1] + cell * (j + 0.5)
                    if not self.in_entry(k, x, y):
                        continue
                    d, step = 0.0, cell / 2.0
                    land = None
                    while d < 40000.0:
                        d += step
                        px, py = x + ux * d, y + uy * d
                        if not self.in_box(k, px, py):
                            break
                        if self.in_exit(k, px, py):
                            li = int(math.floor((px - origin[0]) / cell))
                            lj = int(math.floor((py - origin[1]) / cell))
                            if 0 <= li < gx and 0 <= lj < gy:
                                land = (lj, li)
                            break
                    if land is not None and land != (j, i):
                        out.append(((j, i), land, d))
        return out
