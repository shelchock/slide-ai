"""Monster spawners of MEC (MonsterSpawn): every 1 / frequency seconds, `spawnAmount` monsters appear on the start side
of a rectangle and walk straight across it; they vanish when they leave it.

Where each monster appears along the start side (MEC, TrapezeRegion.calcValOffset):
  - `fixedSpawnOffset` given: a fixed sequence. Each monster appears `fixedSpawnOffset` units further along the side
    than the one before; past the end of the side, the position wraps around (side length = width - 8). The stream
    is then a pattern that repeats: knowing the last monsters, the next ones are known (place and time);
  - otherwise: at random.

Three users:
  - `Spawner.from_json`: both shapes of the map data (older maps: minX/maxX/minY/maxY + `sens` in degrees + `frequence`;
    newer: mecRegion {x1, y1, x2, y2, direction} + `frequency`). The companion needs the rectangles to know where a
    monster vanishes (it used to read only the newer shape: on Impossible Slide every spawned monster was prolonged
    for 3 s beyond its region, a wall of monsters that do not exist);
  - `SpawnerSim`: the bench world (bench.py) makes the monsters as the game does;
  - `SpawnerModel`: the companion predicts the monsters that are not there yet (fixed sequences only), so that a plan
    crossing the start side of a spawner knows what will appear in front of the hero.

Monster rows, as the compiled planner takes them (fast_planner): x0, y0, vx, vy, t0, t1, reach.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

LINE_INSET = 4.0            # MEC: OFFSET_FOR_START_LINE_NOT_SPAWNED_MONSTERS_TO_BE_CONSIDERED_OUT
# (the older maps name the way the monsters go: "upToDown"...; checked against the units of a recorded game, Crab Slide,
# 2026-11-16: heading and speed of every spawner as the data say. They were not read: no spawner of Crab, Continental and
# Murloc v6.0 existed for the bench nor for the predictions)
_DIRECTIONS = {"right": 0.0, "up": 90.0, "left": 180.0, "down": 270.0,
               "lefttoright": 0.0, "downtoup": 90.0, "righttoleft": 180.0, "uptodown": 270.0}


@dataclass
class Spawner:
    rect: tuple             # (x0, y0, x1, y1)
    angle: float            # direction of the monsters, degrees (0: +x, 90: +y, 180: -x, 270: -y)
    period: float           # seconds between two spawns
    amount: int             # monsters per spawn
    fixed: float | None     # fixedSpawnOffset (None: random positions)
    speed: float
    reach: float            # deadly radius of a monster, hero radius included
    label: str = ""
    delay: float = 0.0      # initialDelay
    tilted: bool = False    # a slanted direction (not a multiple of 90 degrees): the zone is the rectangle turned that way

    # A spawner of the older data (minX... + "sens" in degrees) at a slanted angle: its zone is the rectangle of the data
    # turned round its centre to the direction, its x extent along the way the monsters go, its y extent across.
    # Measured on Turtle Slide level 12 (sens 135, 2026-11-27): the monsters appear along a line across the way, 596 units
    # behind the centre (half the x extent, 611, less the inset), 600 long (the y extent, 617), centred on it. Before,
    # such a spawner was left out: the bench had no monster there, the pilot nothing to expect.
    @property
    def frame(self):
        """(cx, cy, ux, uy, length, across) of the zone: centre, unit vector of the way, length along it, width across."""
        x0, y0, x1, y1 = self.rect
        a = math.radians(self.angle)
        if self.tilted:
            return 0.5 * (x0 + x1), 0.5 * (y0 + y1), math.cos(a), math.sin(a), x1 - x0, y1 - y0
        ux, uy = round(math.cos(a)), round(math.sin(a))
        horiz = self.angle in (0.0, 180.0)
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1), float(ux), float(uy), (x1 - x0) if horiz else (y1 - y0),             (y1 - y0) if horiz else (x1 - x0)

    def along_side(self, x, y):
        """(along, across) of points (arrays welcome): along from the start side the way the monsters go, across from the
        middle of it."""
        cx, cy, ux, uy, length, _ = self.frame
        dx, dy = x - cx, y - cy
        return dx * ux + dy * uy + 0.5 * length, -dx * uy + dy * ux

    @classmethod
    def from_json(cls, ms: dict, monster_types: dict, hero_radius: float):
        r = ms.get("mecRegion") or {}
        if all(k in r for k in ("x1", "y1", "x2", "y2")):
            rect = (min(r["x1"], r["x2"]), min(r["y1"], r["y2"]), max(r["x1"], r["x2"]), max(r["y1"], r["y2"]))
            angle = _DIRECTIONS.get(str(r.get("direction", "")).lower())
        elif all(k in ms for k in ("minX", "maxX", "minY", "maxY")):
            rect = (float(ms["minX"]), float(ms["minY"]), float(ms["maxX"]), float(ms["maxY"]))
            sens = ms.get("sens", 0)
            angle = _DIRECTIONS.get(sens.lower()) if isinstance(sens, str) else float(sens) % 360.0
        else:
            return None
        tilted = angle is not None and angle % 90.0 != 0.0 and "mecRegion" not in ms
        if angle is None or (angle % 90.0 != 0.0 and not tilted):
            return None                 # (trapeze regions: only their monsters are followed, as before)
        freq = ms.get("frequency", ms.get("frequence")) or 0.0
        mt = monster_types.get(ms.get("monsterTypeLabel")) or {}
        fixed = ms.get("fixedSpawnOffset")
        return cls(tuple(float(v) for v in rect), float(angle), 1.0 / float(freq) if freq else math.inf,
                   int(ms.get("spawnAmount", 1) or 1), float(fixed) if isinstance(fixed, (int, float)) else None,
                   float(mt.get("speed", 375.0)), float(mt.get("immolationRadius", 0.0)) + hero_radius,
                   str(ms.get("label", "")), float(ms.get("initialDelay", 0.0) or 0.0), tilted)

    # -- geometry: `along` is measured from the start side in the direction of the monsters, `side` along that side
    @property
    def horizontal(self) -> bool:
        return self.angle in (0.0, 180.0)

    @property
    def unit(self):
        a = math.radians(self.angle)
        if self.tilted:
            return math.cos(a), math.sin(a)
        return round(math.cos(a)), round(math.sin(a))

    @property
    def length(self) -> float:
        if self.tilted:
            return self.frame[4]
        x0, y0, x1, y1 = self.rect
        return (x1 - x0) if self.horizontal else (y1 - y0)

    @property
    def side_range(self):
        """(lowest, highest) coordinate a monster can appear at along the start side."""
        if self.tilted:
            half = 0.5 * self.frame[5] - LINE_INSET
            return (-half, half) if half > 0 else (0.0, 0.0)
        x0, y0, x1, y1 = self.rect
        lo, hi = (y0 + LINE_INSET, y1 - LINE_INSET) if self.horizontal else (x0 + LINE_INSET, x1 - LINE_INSET)
        if hi < lo:                     # a rectangle with no width (a line of monsters one behind the other)
            lo = hi = (lo + hi) / 2.0
        return lo, hi

    def start_point(self, side: float):
        if self.tilted:
            cx, cy, ux, uy, length, _ = self.frame
            back = 0.5 * length - LINE_INSET
            return cx - ux * back - uy * side, cy - uy * back + ux * side
        x0, y0, x1, y1 = self.rect
        if self.angle == 0.0:
            return x0 + LINE_INSET, side
        if self.angle == 180.0:
            return x1 - LINE_INSET, side
        if self.angle == 90.0:
            return side, y0 + LINE_INSET
        return side, y1 - LINE_INSET

    def locate(self, x: float, y: float):
        """(along, side) of a point; along < 0 or > length: outside."""
        if self.tilted:
            return self.along_side(x, y)
        x0, y0, x1, y1 = self.rect
        if self.angle == 0.0:
            return x - x0, y
        if self.angle == 180.0:
            return x1 - x, y
        if self.angle == 90.0:
            return y - y0, x
        return y1 - y, x

    def contains(self, x: float, y: float, slack: float = 8.0) -> bool:
        if self.tilted:
            a, b = self.along_side(x, y)
            return -slack <= a <= self.length + slack and abs(b) <= 0.5 * self.frame[5] + slack
        x0, y0, x1, y1 = self.rect
        return x0 - slack <= x <= x1 + slack and y0 - slack <= y <= y1 + slack

    def next_side(self, side: float, sign: float = 1.0) -> float:
        """Position of the monster that follows one at `side` in a fixed sequence (wraps around the side)."""
        lo, hi = self.side_range
        span = hi - lo
        if span <= 1e-6:
            return lo
        s = side + sign * self.fixed
        while s > hi + 1e-6:
            s -= span
        while s < lo - 1e-6:
            s += span
        return s

    def row(self, side: float, t0: float):
        """Planner row of a monster appearing at `side` at time t0."""
        x, y = self.start_point(side)
        ux, uy = self.unit
        from .live import EXIT_SLACK            # (still there a little past the far side: MEC watches the zone every few frames)
        return (x, y, ux * self.speed, uy * self.speed, t0, t0 + (self.length - LINE_INSET + EXIT_SLACK) / self.speed,
                self.reach)


SPAWN_AVOID_COST = 40.0     # path units per cell of the distance grid, on the line where a spawner's monsters appear
SPAWN_REACT = 1.0           # s: the way the monsters go in that time, in front of the line, still costs (less and less)


def spawn_cost(spawners):
    """Cost function (cx (1, gx), cy (gy, 1)) -> (gy, gx) for terrain.geodesic_field: the band where the monsters of a
    spawner appear, from their reach behind the line to the way they go in SPAWN_REACT in front of it, SPAWN_AVOID_COST per
    cell on the line, 0 at the far edge. A cost, not a wall: the course moves a little away from where monsters may appear
    at any moment (a monster that appears is seen too late: Turtle Slide level 12, 17 deaths on 2026-11-27, at the foot of
    a spawner of random places along the path), and still goes through when there is no other way. None: no spawner."""
    spawners = [s for s in spawners if math.isfinite(s.period)]
    if not spawners:
        return None

    def cost(cx, cy):
        pen = np.zeros(np.broadcast(cx, cy).shape)
        for s in spawners:
            a, b = s.along_side(cx, cy)
            front = s.speed * SPAWN_REACT + s.reach
            half = 0.5 * s.frame[5] + s.reach
            band = (a >= -s.reach) & (a <= front) & (np.abs(b) <= half)
            w = SPAWN_AVOID_COST * np.clip(1.0 - np.maximum(a, 0.0) / front, 0.0, 1.0)
            pen = np.maximum(pen, np.where(band, w, 0.0))
        return pen
    return cost


def level_spawners(level_json: dict, monster_types: dict, hero_radius: float) -> list:
    out = []
    for ms in level_json.get("monsterSpawns") or []:
        s = Spawner.from_json(ms, monster_types, hero_radius)
        if s is not None:
            out.append(s)
    return out


def spawn_rects(level_json: dict) -> list:
    """Rectangles of all the spawners of a level, whatever their shape in the data: where their monsters vanish."""
    out = []
    for ms in level_json.get("monsterSpawns") or []:
        r = ms.get("mecRegion") or {}
        if all(k in r for k in ("x1", "y1", "x2", "y2")):
            out.append((min(r["x1"], r["x2"]), min(r["y1"], r["y2"]), max(r["x1"], r["x2"]), max(r["y1"], r["y2"])))
        elif all(k in ms for k in ("minX", "maxX", "minY", "maxY")):
            x0, y0, x1, y1 = float(ms["minX"]), float(ms["minY"]), float(ms["maxX"]), float(ms["maxY"])
            sens = ms.get("sens", 0)
            ang = None if isinstance(sens, str) else float(sens) % 360.0
            if ang is not None and ang % 90.0 != 0.0:
                # (a slanted zone: the rectangle turned round its centre, Spawner.frame; its monsters go out of the data's
                # rectangle, so the box of the turned one)
                a = math.radians(ang)
                ux, uy, cx, cy = math.cos(a), math.sin(a), 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                hl, hw = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
                xs = [cx + i * hl * ux - j * hw * uy for i in (-1, 1) for j in (-1, 1)]
                ys = [cy + i * hl * uy + j * hw * ux for i in (-1, 1) for j in (-1, 1)]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            out.append((x0, y0, x1, y1))
    return out


def spawn_ways(level_json: dict) -> list:
    """Unit vector of the way the monsters of each spawner go, in the order of spawn_rects (None: not known)."""
    out = []
    for ms in level_json.get("monsterSpawns") or []:
        r = ms.get("mecRegion") or {}
        if all(k in r for k in ("x1", "y1", "x2", "y2")):
            ang = _DIRECTIONS.get(str(r.get("direction", "")).lower())
        elif all(k in ms for k in ("minX", "maxX", "minY", "maxY")):
            sens = ms.get("sens", 0)
            ang = _DIRECTIONS.get(sens.lower()) if isinstance(sens, str) else float(sens) % 360.0
        else:
            continue
        out.append(None if ang is None else (math.cos(math.radians(ang)), math.sin(math.radians(ang))))
    return out


def spawn_kinds(level_json: dict, monster_types: dict, hero_radius: float) -> list:
    """(rectangle, speed, reach) of each spawner of a level, whatever its shape: what its monsters are. The reach is the
    deadly radius of the spawner's own monster type, hero radius included (live.MoverTracker)."""
    out = []
    for ms, rect in zip([m for m in (level_json.get("monsterSpawns") or [])
                         if all(k in (m.get("mecRegion") or {}) for k in ("x1", "y1", "x2", "y2"))
                         or all(k in m for k in ("minX", "maxX", "minY", "maxY"))], spawn_rects(level_json)):
        mt = monster_types.get(ms.get("monsterTypeLabel")) or {}
        if "immolationRadius" not in mt:
            continue                    # (unknown type: the tracker keeps its default)
        out.append((tuple(float(v) for v in rect), float(mt.get("speed", 375.0)),
                    float(mt["immolationRadius"]) + hero_radius))
    return out


class SpawnerSim:
    """The spawners of a level in a simulated world: monsters appear and cross their rectangle, as in the game.
    rows(t): planner rows of the monsters alive between t and t + ahead."""

    def __init__(self, spawners, seed=0, t0=0.0, warm=30.0):
        self.spawners = list(spawners)
        self.rng = np.random.default_rng(seed)
        self.units = []                 # [handle, spawner index, row]
        self.next_handle = 1_000_000
        self.side = []
        self.next_t = []
        for s in self.spawners:
            lo, hi = s.side_range
            self.side.append(float(self.rng.uniform(lo, hi)))
            # (the level has been running for a while: the rectangles are already full of monsters)
            self.next_t.append(t0 - warm + float(self.rng.uniform(0.0, s.period)) if math.isfinite(s.period) else math.inf)
        self.advance(t0)

    def advance(self, t):
        for k, s in enumerate(self.spawners):
            while self.next_t[k] <= t:
                for _ in range(s.amount):
                    if s.fixed is not None:
                        self.side[k] = s.next_side(self.side[k])
                    else:
                        lo, hi = s.side_range
                        self.side[k] = float(self.rng.uniform(lo, hi))
                    self.units.append([self.next_handle, k, s.row(self.side[k], self.next_t[k])])
                    self.next_handle += 1
                self.next_t[k] += s.period
        self.units = [u for u in self.units if u[2][5] > t]

    def rows(self, t):
        self.advance(t)
        return np.array([u[2] for u in self.units], dtype=np.float64).reshape(-1, 7)

    def observations(self, t, x, y, radius):
        """What the game reports (line N): (handle, x, y, facing) of the monsters within `radius` of (x, y)."""
        out = []
        for handle, k, r in self.units:
            if r[4] > t:
                continue
            px, py = r[0] + r[2] * (t - r[4]), r[1] + r[3] * (t - r[4])
            if abs(px - x) < radius and abs(py - y) < radius:
                out.append((handle, round(px), round(py), self.spawners[k].angle))
        return out


class SpawnerModel:
    """Predicts the next monsters of the fixed-sequence spawners from the monsters seen (MoverTracker.units).

    For each spawner: the monsters seen inside its rectangle are grouped in waves by the time they appeared (position
    along the rectangle / speed). When the two latest waves are complete and follow each other in the sequence (which
    also tells in which direction the sequence runs along the side), the waves to come within `horizon` seconds are
    returned as planner rows. Nothing is predicted otherwise: the planner then knows only the monsters it sees."""

    TOL = 6.0               # units: two positions along the side are "the same"

    def __init__(self, spawners, horizon=3.0):
        # a spawner with random places on a start side no longer than TOL * 2 (a strip, slideme2 level 3: 2 units wide)
        # makes its monsters at one place: it is a fixed sequence (offset 0), its waves are known as well
        narrow = [replace(s, fixed=0.0) for s in spawners
                  if s.fixed is None and s.side_range[1] - s.side_range[0] <= 2.0 * self.TOL]
        self.spawners = [s for s in spawners if s.fixed is not None and math.isfinite(s.period)] +             [s for s in narrow if math.isfinite(s.period)]
        self.horizon = horizon
        self.last = [None] * len(self.spawners)     # (time, side, sign) of the last monster of the latest wave

    def _same(self, s, a, b):
        lo, hi = s.side_range
        span = hi - lo
        if span <= 1e-6:
            return abs(a - b) <= self.TOL
        d = abs(a - b) % span
        return min(d, span - d) <= self.TOL

    def _ordered(self, s, sides, sign):
        """The wave in the order it was made (each one `fixed` after the previous, in direction `sign`): `s.amount`
        positions of `sides`, or None. Other positions may be there: monsters of another spawner whose zone overlaps
        this one (slideme13 level 12, 2026-11-27: the zones of spawners 2 and 3 share x 8340 to 8484; every wave of 3 was
        seen with 10 monsters, never taken for one, and the rows to come were never predicted: three AIs killed by one)."""
        n = s.amount
        for first in sides:
            seq, cur, left = [first], first, [v for v in sides if v is not first]
            while len(seq) < n:
                nxt = s.next_side(cur, sign)
                hit = [v for v in left if self._same(s, v, nxt)]
                if not hit:
                    break
                seq.append(hit[0])
                left.remove(hit[0])
                cur = hit[0]
            if len(seq) == n:
                return seq
        return None

    def update(self, units):
        """units: MoverTracker.units (handle -> [t, x, y, vx, vy, measured])."""
        for k, s in enumerate(self.spawners):
            born = []
            for t, x, y, vx, vy, _ in units.values():
                if not s.contains(x, y):
                    continue
                ux, uy = s.unit
                if vx * ux + vy * uy <= 0.5 * s.speed:        # not going the way of this spawner
                    continue
                along, side = s.locate(x, y)
                born.append((t - (along - LINE_INSET) / s.speed, side))
            if len(born) < 2 * s.amount:
                continue
            born.sort()
            waves = [[born[0]]]
            for b in born[1:]:
                if b[0] - waves[-1][0][0] < 0.35 * s.period:
                    waves[-1].append(b)
                else:
                    waves.append([b])
            if len(waves) < 2 or len(waves[-1]) < s.amount or len(waves[-2]) < s.amount:
                continue
            t_last = float(np.mean([b[0] for b in waves[-1]]))
            t_prev = float(np.mean([b[0] for b in waves[-2]]))
            if abs((t_last - t_prev) - s.period) > 0.25 * s.period:
                continue                                      # (a wave in between was not seen)
            for sign in (1.0, -1.0):
                new = self._ordered(s, [b[1] for b in waves[-1]], sign)
                old = self._ordered(s, [b[1] for b in waves[-2]], sign)
                if new and old and self._same(s, s.next_side(old[-1], sign), new[0]):
                    self.last[k] = (t_last, new[-1], sign)
                    break

    def predict(self, t):
        rows = []
        for k, s in enumerate(self.spawners):
            if self.last[k] is None:
                continue
            t_last, side, sign = self.last[k]
            if t - t_last > 4.0 * s.period:
                self.last[k] = None                           # nothing seen of it for a while
                continue
            # every wave after the last one seen whole (one that has just appeared may not be in the states yet: a
            # monster given twice costs nothing)
            tw = t_last + s.period
            while tw <= t + self.horizon:
                lo, hi = s.side_range
                for _ in range(s.amount):
                    side = s.next_side(side, sign)
                    row = s.row(side, tw)
                    if row[5] > t:
                        rows.append(row)
                        # right at an end of the side, the game may have wrapped to the other end (positions are
                        # known to the unit): both places are avoided
                        if hi - side < self.TOL:
                            rows.append(s.row(side - (hi - lo), tw))
                        elif side - lo < self.TOL:
                            rows.append(s.row(side + (hi - lo), tw))
                tw += s.period
        return np.array(rows, dtype=np.float64).reshape(-1, 7)
