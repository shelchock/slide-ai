"""Spreading lava (MEC's terrain types of kind "burn", 2026-12-23): slide ground that burns in waves, from the tiles of lava touching
the ground of a level.

What MEC does (TerrainBurnRunner, one per burn type and level played), every `propagationTime`: puts out the tiles that have burnt
for `burningTime` ticks (they cannot catch fire again for `timeToBurnAgain` ticks), then lights the slide tiles touching a source or
a burning tile (4 neighbours; not the slide types that cannot burn). A tile d tiles away from the nearest source therefore burns from
tick d to tick d + burningTime, then again every burningTime + timeToBurnAgain ticks: waves that run along the level at one tile
(128 units) per tick. The fire starts with the level. A burning tile kills like any deadly ground.

fields(md, level) gives d for every tile of a level; LavaClock works out when the fire was lit from the state of one tile next to a
source (a watch of triggers.py, line C of the game); the planner's kernel is told of both (fast_planner: burning ground is deadly).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from numba import njit

from .mapdata import KIND_WALK

SIDES = ((0, 1), (0, -1), (1, 0), (-1, 0))
TILE = 128.0


class LavaField:
    """The fire of one burn type in one level: `dist` (tiles from the sources, 0: never burns), on the vertices of the map."""

    def __init__(self, dist, tick, burn, rest, sources, tile, watch):
        self.dist, self.tick, self.burn, self.rest = dist, float(tick), int(burn), int(rest)
        self.sources, self.tile, self.watch = sources, tile, watch

    @property
    def period(self):
        return self.tick * (self.burn + self.rest)

    def burning(self, d, age):
        """Is a tile at distance d burning `age` seconds after the fire was lit?"""
        k = math.floor(age / self.tick + 1e-6)
        return d > 0 and k >= d and (k - d) % (self.burn + self.rest) < self.burn


    def code_burns(self, origin, x, y, age):
        j, i = int(math.floor((y - origin[1]) / TILE + 0.5)), int(math.floor((x - origin[0]) / TILE + 0.5))
        return (0 <= j < self.dist.shape[0] and 0 <= i < self.dist.shape[1]
                and self.burning(int(self.dist[j, i]), age))


FRONT = 0.5                     # s: the pilot counts a tile as burning this long before it does...
TAIL = 0.9                      # ... and this long after (0.25: it rode right behind the wave and ran into it where a diagonal took it
#                                 there faster than it could turn)
TIGHT = 0.06                    # ... the same when no plan holds with these
SIDE = 16.0                     # units: and this much around its edges


def margins(field, origin, x, y, age):
    """(before, after) for a plan that starts at (x, y): FRONT and TAIL, less where the hero already stands nearer the fire than that
    (else every plan would be dead from its first step)."""
    j, i = int(math.floor((y - origin[1]) / TILE + 0.5)), int(math.floor((x - origin[0]) / TILE + 0.5))
    if not (0 <= j < field.dist.shape[0] and 0 <= i < field.dist.shape[1]) or field.dist[j, i] <= 0:
        return FRONT, TAIL
    since = age - field.tick * int(field.dist[j, i])                # (s since it first caught fire)
    if since < 0.0:
        return min(FRONT, max(TIGHT, -0.8 * since)), TAIL
    since %= field.period
    out = since - field.tick * field.burn
    if out < 0.0:
        return TIGHT, TIGHT
    return min(FRONT, max(TIGHT, 0.8 * (field.period - since))), min(TAIL, max(TIGHT, 0.8 * out))


class LavaClock:
    """When the fire of a level was lit (game time), from the tile next to a source: it burns from tick 1, for `burn` ticks, every
    period. `lit`: inf while there is no fire. A fire that was already there when the hero came is taken as an old one: every wave it
    can have is on its way."""

    SURE = 0.45                 # s: an edge this near the one expected is that one

    def __init__(self, field):
        self.f, self.lit = field, math.inf
        self.t = self.first = self.bit = None
        long_ago = int(field.dist.max()) // (field.burn + field.rest) + 2
        self.old = long_ago * field.period

    def _start(self, t, bit):
        """Nothing known of the phase: burning, it has just caught fire (put right at the next edge); not burning, the level begins and
        the fire with it (the hero stepped onto the first tile as it caught fire, before any state showed it)."""
        self.first, self.lit = t, (t - self.f.tick - self.old if bit else t)

    def _off(self, at, bit):
        """How far `at` is from the nearest edge of that kind (s, after: > 0)."""
        f = self.f
        return (at - self.lit - f.tick * (1 if bit else 1 + f.burn) + 0.5 * f.period) % f.period - 0.5 * f.period

    def update(self, t, bit):
        f, bit = self.f, bool(bit)
        if self.t is None or t < self.t - 0.5:                  # (first state, or another game)
            self._start(t, bit)
        elif t <= self.t:
            return self.lit
        elif t - self.t > 0.5 or bit == self.bit:
            # no edge seen: is it what was expected? (the states stop while the hero is dead)
            if math.isfinite(self.lit):
                if f.burning(1, t - self.lit) != bit and min(abs(self._off(t, True)), abs(self._off(t, False))) > self.SURE:
                    if bit:
                        self._start(t, bit)
                    else:
                        self.lit = math.inf                     # (no fire after all: the hero came between two waves)
            elif bit:
                self._start(t, bit)
        else:
            at = 0.5 * (t + self.t)
            off = self._off(at, bit) if math.isfinite(self.lit) else math.inf
            if abs(off) < self.SURE:
                self.lit += off if abs(off) > 0.06 else 0.3 * off
            elif bit:                                           # a fire just lit; or, long after the first state, an old one
                self.lit = at - f.tick - (self.old if at - self.first > f.tick + 0.8 else 0.0)
            elif self.lit < self.first - 0.5 * self.old:        # it was burning at the first state: now its phase is known
                self.lit = at - f.tick * (1 + f.burn) - self.old
            else:                                               # put out: the level starts again
                self.first, self.lit = t, math.inf
        self.t, self.bit = t, bit
        return self.lit


# -- from where, and when, can the goal still be reached? ----------------------------------------------------------------------
# A hero slides faster than the waves (550 against 427 units/s) and cannot slow down: in a corridor one tile wide, where it has no
# room to circle, it runs into the tail of the wave ahead unless it entered late enough; and it must not enter one a wave comes up.
HALF = 64.0                     # units: the cells of the table (a tile is 2 x 2 of them)
PACES = (1.0, 0.85)             # the goal must be within reach at the speed of the slide, and at less (turns, detours)
# s added to the time a tile burns, before and after: the widest reserve the hero still has is the one it keeps (with one table at 0.45 it
# lived on its edge and a turn a little wide put it out of reach: Murloc Slide lava level 7, 5 deaths a game)
RESERVES = ((0.5, 1.6), (0.4, 1.0), (0.25, 0.45))
MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


FORWARD = 0.7


@njit(cache=True, nogil=True)
def _reach(cells, near, burn_from, burn_to, stay, goal, n, sweeps):
    """ok[layer, cell]: can the goal be reached from this cell, leaving at this layer (of n in a period)? Backwards in time, until
    nothing changes. near (m, 8): the cells a move leads to (-1: none; the last 4, diagonal: every other layer)."""
    m = cells
    ok = np.zeros((n, m), dtype=np.uint8)
    for k in range(m):
        if goal[k]:
            for q in range(n):
                ok[q, k] = 1
    for _ in range(sweeps):
        changed = False
        for q in range(n - 1, -1, -1):
            a = ok[(q + 1) % n]
            b = ok[q]
            for k in range(m):
                if b[k]:
                    continue
                if burn_to[k] > burn_from[k] and (q - burn_from[k]) % n < burn_to[k] - burn_from[k]:
                    continue
                go = stay[k] and a[k] == 1
                if not go:
                    for z in range(8 if q % 2 == 0 else 4):
                        r = near[k, z]
                        if r >= 0 and a[r] == 1:
                            go = True
                            break
                if go:
                    b[k] = 1
                    changed = True
        if not changed:
            break
    return ok


# where the goal is out of reach at the full speed of the slide (a corridor one tile wide 215 tiles long: Murloc Slide lava level 7):
# the tables of a hero that weaves, slower and slower along the corridor; the pilot then goes at that pace
WEAVES = (0.92, 0.88, 0.84, 0.8)


def reach_table(level, goal_level, speed=550.0, reserves=RESERVES[-1:], paces=PACES):
    """(index of each cell of 64 (-1: none), tables [layer, cell], one per reserve, 1: the goal can be reached, origin x, y, s per layer)
    for a goal (its distance field) of a level with lava. The waves are taken as old ones (every period alike)."""
    f, (ox, oy) = level.lava, level.lava_origin
    x0, y0, x1, y1 = level.bbox
    gx0, gy0 = ox - 64.0 + HALF * math.floor((x0 - ox + 64.0) / HALF), oy - 64.0 + HALF * math.floor((y0 - oy + 64.0) / HALF)
    nx, ny = int(math.ceil((x1 - gx0) / HALF)), int(math.ceil((y1 - gy0) / HALF))
    xs, ys = gx0 + (np.arange(nx) + 0.5) * HALF, gy0 + (np.arange(ny) + 0.5) * HALF
    c, (dox, doy) = goal_level.grid_cell, goal_level.grid_origin
    dist = np.full((ny, nx), np.inf)
    for a in (-16.0, 16.0):                         # (the nearest of its four quarters: a monster that stands may fill the others)
        for b in (-16.0, 16.0):
            gi, gj = np.floor((xs + a - dox) / c).astype(int), np.floor((ys + b - doy) / c).astype(int)
            good_i, good_j = (gi >= 0) & (gi < goal_level.dist.shape[1]), (gj >= 0) & (gj < goal_level.dist.shape[0])
            part = np.ix_(good_j, good_i)
            dist[part] = np.minimum(dist[part], goal_level.dist[np.ix_(gj[good_j], gi[good_i])])
    ti, tj = np.floor((xs - ox) / TILE + 0.5).astype(int), np.floor((ys - oy) / TILE + 0.5).astype(int)
    hh, ww = f.dist.shape
    in_i, in_j = (ti >= 0) & (ti < ww), (tj >= 0) & (tj < hh)
    d = np.zeros((ny, nx), dtype=np.int64)
    d[np.ix_(in_j, in_i)] = f.dist[np.ix_(tj[in_j], ti[in_i])]
    free = np.isfinite(dist)
    # room to circle: the cell is in a free square of 256
    block = free[:-3, :-3].copy() if min(ny, nx) > 3 else np.zeros((0, 0), dtype=bool)
    for a in range(4):
        for b in range(4):
            if len(block):
                block &= free[a:ny - 3 + a, b:nx - 3 + b]
    wide = np.zeros_like(free)
    for a in range(4):
        for b in range(4):
            if len(block):
                wide[a:ny - 3 + a, b:nx - 3 + b] |= block
    ri = np.clip(((xs - level.raster_origin[0]) / level.raster_res + 0.5).astype(int), 0, level.codes.shape[1] - 1)
    rj = np.clip(((ys - level.raster_origin[1]) / level.raster_res + 0.5).astype(int), 0, level.codes.shape[0] - 1)
    kinds = level.code_kind[level.codes[np.ix_(rj, ri)]]
    stay = wide | (kinds == KIND_WALK)
    index = np.full((ny, nx), -1, dtype=np.int32)
    J, I = np.nonzero(free)
    m = len(J)
    index[J, I] = np.arange(m)
    near = np.full((m, 8), -1, dtype=np.int64)
    dk = dist[J, I]
    gain = np.full((m, 8), -np.inf)                 # how much nearer the goal a move brings, for its length
    for z, (dj, di) in enumerate(MOVES):
        j, i = J + dj, I + di
        inside = (j >= 0) & (j < ny) & (i >= 0) & (i < nx)
        to = np.where(inside, index[np.clip(j, 0, ny - 1), np.clip(i, 0, nx - 1)], -1)
        if dj and di:                               # (not across the corner of deadly ground)
            to = np.where(inside & free[np.clip(j, 0, ny - 1), I] & free[J, np.clip(i, 0, nx - 1)], to, -1)
        near[:, z] = to
        gain[:, z] = np.where(to >= 0, (dk - dk[np.maximum(to, 0)]) / (HALF * math.hypot(dj, di)), -np.inf)
    # where there is no room to turn the hero can neither go back nor lose time from side to side: only the moves that bring it nearer
    # the goal by most of their length, or the best ones there are
    # (the best straight one always: the diagonals are only every other layer)
    best = np.where(np.arange(8)[None, :] < 4, gain[:, :4].max(axis=1, keepdims=True), gain.max(axis=1, keepdims=True))
    near[~stay[J, I][:, None] & ~((gain > 0.0) & ((gain >= FORWARD) | (gain >= best - 0.1)))] = -1
    ex0, ey0, ex1, ey1 = goal_level.end_region
    goal = (dk <= 1.5 * c) | ((xs[I] >= ex0) & (xs[I] <= ex1) & (ys[J] >= ey0) & (ys[J] <= ey1))
    tables = []
    for before, after in reserves:
        out = None
        for pace in paces:
            n = 2 * int(round(f.period * speed * pace / HALF / 2.0))
            dt = f.period / n
            first = np.round((f.tick * d[J, I] - before) / dt).astype(np.int64)
            last = np.where(d[J, I] > 0, np.round((f.tick * (d[J, I] + f.burn) + after) / dt).astype(np.int64), first)
            ok = _reach(m, near, first, last, stay[J, I], goal, n, 60)
            if out is None:
                out, n0 = ok, n
            else:
                out = out & ok[(np.arange(n0) * n // n0)]
        tables.append(np.ascontiguousarray(out))
    return index, tables, gx0, gy0, f.period / n0


def goal_table(level, goal_level):
    """The tables of a goal (pace, index, ok, origin x, y, s per layer), kept (the fields of the goals are few: finish, meteors, throw zones, a teammate to rescue)."""
    kept = level.__dict__.setdefault("_lava_tables", {})
    key = id(goal_level.dist)
    got = kept.get(key)
    if got is None or got[0] is not goal_level.dist:
        if len(kept) > 24:
            kept.pop(next(iter(kept)))
        first = reach_table(level, goal_level, reserves=RESERVES)
        tables = [(1.0, first[0], ok) + first[2:] for ok in first[1]]
        if (first[1][-1].max(axis=0) == 0).any():
            for w in WEAVES:
                t = reach_table(level, goal_level, reserves=RESERVES[-1:], paces=(w,))
                tables.append((w, t[0], t[1][0]) + t[2:])
        got = kept[key] = (goal_level.dist, tables)
    return got[1]


def widest(tables, x, y, age):
    """The table (pace, index, ok, origin x, y, s per layer) with the widest reserve from which the goal can still be reached, at (x, y),
    `age` s after the fire was lit (None: none, it is too late)."""
    _, index, _, gx, gy, _ = tables[0]
    j, i = int(math.floor((y - gy) / HALF)), int(math.floor((x - gx) / HALF))
    if not (0 <= j < index.shape[0] and 0 <= i < index.shape[1]) or index[j, i] < 0:
        return tables[0]
    return next((t for t in tables if t[2][int(math.floor(age / t[5])) % t[2].shape[0], index[j, i]]), None)


def pace(level, goal_level, x, y, age):
    """The share of its full pace a hero sliding at (x, y) should keep not to run into the wave ahead (1: all of it)."""
    if not math.isfinite(age):
        return 1.0
    tables = goal_table(level, goal_level)
    got = widest(tables, x, y, age)
    return got[0] if got is not None else tables[-1][0]


def wrong_way(level, goal_level):
    """Cost for the field of a goal (same grid): the corridors one tile wide that the waves come up on the way to it, where no moment
    is a good one (Murloc Slide lava level 2: the short way is the one back). None if there are none."""
    index, (ok,), gx, gy, _ = reach_table(level, goal_level)
    never = ok.max(axis=0) == 0
    if not never.any():
        return None
    h, w = goal_level.dist.shape
    c = goal_level.grid_cell
    j = np.floor((goal_level.grid_origin[1] + (np.arange(h) + 0.5) * c - gy) / HALF).astype(int)
    i = np.floor((goal_level.grid_origin[0] + (np.arange(w) + 0.5) * c - gx) / HALF).astype(int)
    cells = index[np.ix_(np.clip(j, 0, index.shape[0] - 1), np.clip(i, 0, index.shape[1] - 1))]
    return np.where((cells >= 0) & never[np.maximum(cells, 0)], WRONG_WAY, 0.0)


LAVA_VERSION = 1                # (of the fields kept by goals.py)
WRONG_WAY = 50.0                # times its length: what a stretch of such a corridor costs


def _kinds(md):
    names = [str(g) for g in md.ground_tiles]
    out = {}
    for t in md.game_data.get("terrainTypesMec") or []:
        if t.get("terrainTypeId") in names:
            out[names.index(t["terrainTypeId"])] = t
    return out


def _flood(seeds, tex, ok, blocked=None):
    zone, order = np.zeros(tex.shape, dtype=bool), deque()

    def reach(j, i):
        if (0 <= j < tex.shape[0] and 0 <= i < tex.shape[1] and not zone[j, i] and ok[tex[j, i]]
                and not (blocked is not None and blocked[j, i])):
            zone[j, i] = True
            order.append((j, i))
    for j, i in seeds:
        reach(j, i)
    while order:
        j, i = order.popleft()
        for dj, di in SIDES:
            reach(j + dj, i + di)
    return zone


def _start_tiles(md, start):
    """The tiles whose centre is in the start (BurnZone.tilesOfRect), as (row, column) of the map's vertices."""
    ox, oy = md.origin
    x0, x1 = sorted((start["minX"], start["maxX"]))
    y0, y1 = sorted((start["minY"], start["maxY"]))
    a, b, c, d = math.ceil(x0 / TILE), math.floor(x1 / TILE), math.ceil(y0 / TILE), math.floor(y1 / TILE)
    if a > b or c > d:
        a = b = math.floor(0.5 * (x0 + x1) / TILE + 0.5)
        c = d = math.floor(0.5 * (y0 + y1) / TILE + 0.5)
    return [(ty - int(round(oy / TILE)), tx - int(round(ox / TILE))) for ty in range(c, d + 1) for tx in range(a, b + 1)]


def level_lava(md, index):
    """LavaField of a level, or None (no burn type in the map, or no source touching the level's ground). (One burn type per
    level: the first that has sources.)"""
    md = md.for_level(index)                         # (a level laid on a terrain of its own: hidden.py)
    kinds = _kinds(md)
    burns = [k for k, t in kinds.items() if t.get("kind") == "burn"]
    level = md.levels[index]
    if not burns or not level.get("start"):
        return None
    n = len(md.ground_tiles)
    walk = np.array([kinds.get(k, {}).get("kind") == "walk" for k in range(n)])
    ground = np.array([kinds.get(k, {}).get("kind") in ("walk", "slide") for k in range(n)])
    can = np.array([kinds.get(k, {}).get("kind") == "slide" and kinds[k].get("canBurn", True) is not False for k in range(n)])
    tex = md.tex
    zone_of = lambda lv: _flood(_start_tiles(md, lv["start"]), tex, walk)
    start = zone_of(level)
    after = md.levels[index + 1] if index + 1 < len(md.levels) else None
    before = md.levels[index - 1] if index > 0 else None
    zone = _flood(np.argwhere(start), tex, ground, zone_of(after) if after and after.get("start") else None)
    if before and before.get("start"):
        zone &= ~_flood(np.argwhere(zone_of(before)), tex, ground, start)
    near = np.zeros_like(zone)
    near[1:] |= zone[:-1]
    near[:-1] |= zone[1:]
    near[:, 1:] |= zone[:, :-1]
    near[:, :-1] |= zone[:, 1:]
    for b in burns:
        sources = np.argwhere(near & (tex == b))
        if not len(sources):
            continue
        dist, todo = np.zeros(tex.shape, dtype=np.int32), deque()

        def light(j, i, d):
            if 0 <= j < tex.shape[0] and 0 <= i < tex.shape[1] and not dist[j, i] and can[tex[j, i]]:
                dist[j, i] = d
                todo.append((j, i))
        for j, i in sources:
            for dj, di in SIDES:
                light(j + dj, i + di, 1)
        if not todo:
            continue
        j0, i0 = todo[0]
        while todo:
            j, i = todo.popleft()
            for dj, di in SIDES:
                light(j + dj, i + di, int(dist[j, i]) + 1)
        t = kinds[b]
        return LavaField(dist, max(0.02, float(t["propagationTime"])), int(t["burningTime"]), int(t["timeToBurnAgain"]),
                         [tuple(int(v) for v in s) for s in sources], b,
                         ["tile", int(md.origin[0] + TILE * i0), int(md.origin[1] + TILE * j0), [str(md.ground_tiles[b])]])
    return None
