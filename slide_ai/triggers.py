"""What the map's own triggers change in a LEVEL (the model of mapscript.map_model, laid on the level's terrain).

  - regions that teleport the hero: links of the distance fields and rows of the portal table (zero freeze, or the delay);
  - regions that kill: deadly ground, for good or until a region is entered (circles that open a gate) or on a timer;
  - ground that comes and goes: when a hero enters a region or several (circles that count), or on a timer.

The level is computed with every gate that can be opened OPEN; `patches` lists them. During the game the map itself says in which
state each one is (the "watches": the tile of a vertex, a trigger switched on or off; control.lua's line C), and `TriggerRun`, one
per game, repaints the raster, tells the planner what is about to close and the pilot which regions to enter.
"""
from __future__ import annotations

import math

import numpy as np

from .mapdata import KIND_DEATH
from .terrain import CODE_KILL, TerrainQuery, build_effective_raster

TRIGGERS_VERSION = 1
CELL = 32.0
WINDOW = 256.0               # units around repainted tiles where the terrain is compared
DISC = 64.0                  # units: step of the discs that stand for a zone about to close


def level_lavas(md) -> list:
    """lava.level_lava of every level of the map (None: no lava), worked out once."""
    got = md.__dict__.get("_lavas")
    if got is None:
        from .lava import level_lava
        got = md.__dict__["_lavas"] = [level_lava(md, k) for k in range(len(md.levels))]
    return got


def covered(rect):
    """The cells of 32 a region covers: (x0, y0, x1, y1)."""
    return (math.floor(rect[0] / CELL) * CELL, math.floor(rect[1] / CELL) * CELL,
            (math.floor(rect[2] / CELL) + 1) * CELL, (math.floor(rect[3] / CELL) + 1) * CELL)


def _tile_deadly(md):
    kinds = {t.tile_id: t.kind for t in md.terrain_types}
    return lambda tile: kinds.get(tile) == KIND_DEATH


def _apply(tex, vertices, g):
    for j, i in vertices:
        tex[j, i] = g


def watches(md) -> list:
    """What the game is asked during the play, in the order of its answer (one digit each, control.lua's line C):
    ("tile", x, y, [tiles]) -> 0 (another tile) or k (the k-th of the list); ("trigger", name) -> 1 (on) or 0."""
    got = md.__dict__.get("_watches")
    if got is not None:
        return got
    m = md.triggers or {}
    found = {}

    def add(w):
        found[repr(w)] = w

    names = [str(g) for g in md.ground_tiles]
    for g in m.get("paints") or []:
        tiles = _states(g)
        # a vertex every state of which can be told from the ground of the map
        vs = sorted(tuple(v) for v in g["vertices"])
        v = next((v for v in vs if names[int(md.tex[v[0], v[1]])] not in tiles), vs[0])
        g["watch"] = ["tile", int(md.origin[0] + 128 * v[1]), int(md.origin[1] + 128 * v[0]), tiles]
        add(g["watch"])
    for g in m.get("kills") or []:
        if g["keys"] or g["every"]:
            add(["trigger", g["trigger"]])
    for keys in [s["keys"] for g in m.get("paints") or [] for s in g["states"].values()] + [g["keys"] for g in m.get("kills") or []]:
        for key in keys:
            for _, t in key:
                if t:
                    add(["trigger", t])
    for f in level_lavas(md):
        if f is not None:
            add(f.watch)
    out = [found[k] for k in sorted(found)]
    md.__dict__["_watches"] = out
    md.__dict__["_watch_at"] = {repr(w): k for k, w in enumerate(out)}
    return out


def watch_text(md) -> tuple:
    """(the watches as the bridge reads them, a number that says which list it is): "T x y tile,tile;G trigger;..."."""
    import zlib
    text = ";".join("T %d %d %s" % (w[1], w[2], ",".join(w[3])) if w[0] == "tile" else "G %s" % w[1] for w in watches(md))
    return text, zlib.crc32(text.encode("utf8")) % 1000000


def _watch_index(md, w):
    watches(md)
    return md.__dict__["_watch_at"].get(repr(w))


def _states(g) -> list:
    return sorted(set(g["states"]) | set(g["every"] or {}))


class LevelTriggers:
    """The triggers that concern one level (`box`: its bounding box)."""

    def __init__(self, md, box, end=None):
        """end: the finish of the level (what lies on it comes after the level)."""
        self.md = md
        watches(md)
        m = md.triggers or {}
        self.box = box
        inside = lambda x, y: box[0] <= x <= box[2] and box[1] <= y <= box[3]
        at_end = lambda r: end is not None and r[0] <= end[2] + CELL and r[2] >= end[0] - CELL and r[1] <= end[3] + CELL and r[3] >= end[1] - CELL
        middle = lambda r: (0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))
        self.teleports = [t for t in m.get("teleports") or [] if inside(*middle(t["rect"])) and not at_end(t["rect"])]
        self.kills = [g for g in m.get("kills") or [] if inside(*middle(g["rect"]))]
        ox, oy = md.origin
        # (what is only opened from the finish is for the next level: slideme3 level 8, whose course went over ground that the
        # end of the level paints, 2026-12-23)
        self.paints = [dict(g, states={t: dict(s, keys=[k for k in s["keys"] if not any(at_end(r) for r, _ in k)])
                                       for t, s in g["states"].items()}) for g in m.get("paints") or []
                       if inside(ox + 128.0 * g["vertices"][0][1], oy + 128.0 * g["vertices"][0][0])]
        self.deadly = _tile_deadly(md)
        self.names = [str(g) for g in md.ground_tiles]
        self.course = {}             # index in self.paints -> the tile the course is computed with (None: the map's)

    def __bool__(self):
        return bool(self.teleports or self.kills or self.paints)

    def signature(self) -> list:
        return [TRIGGERS_VERSION, self.teleports, self.kills, [[g["vertices"], g["states"], g["every"]] for g in self.paints]] if self else []

    def course_tex(self, tex) -> np.ndarray:
        """The level's grid of tiles with every way that can be opened open."""
        out = tex
        for k, g in enumerate(self.paints):
            base_deadly = any(self.deadly(self.names[int(tex[j, i])]) for j, i in g["vertices"])
            tiles = [t for t in _states(g) if t in self.names]
            safe = [t for t in tiles if not self.deadly(t) and (g["every"] or g["states"][t]["keys"])]
            self.course[k] = safe[0] if base_deadly and safe else None
            if self.course[k] is not None:
                if out is tex:
                    out = tex.copy()
                _apply(out, g["vertices"], self.names.index(self.course[k]))
        return out

    def static_kills(self) -> list:
        """The regions that always kill (the cells of 32 they cover), and those that carry the hero to its death."""
        return ([covered(g["rect"]) for g in self.kills if g["on"] and not g["keys"] and not g["every"]]
                + [covered(t["rect"]) for t in self.teleports if t["deadly"]])

    def ways(self) -> list:
        """[(region (cells), x, y, delay)]: the teleports that lead somewhere in the box."""
        b = self.box
        return [(covered(t["rect"]), float(t["to"][0]), float(t["to"][1]), float(t["delay"])) for t in self.teleports
                if not t["deadly"] and b[0] <= t["to"][0] <= b[2] and b[1] <= t["to"][1] <= b[3]]

    # -- the gates --------------------------------------------------------------------------------------------------------
    def patches(self, level, md_before, md_course) -> list:
        """The gates of the level (see the module), for TriggerRun: dicts with
          "vertices" [(j, i)] and "tiles" [index of the ground of each value, 0: that of the map] for a ground, "rect" for a zone;
          "open": the values that let a hero through; "course": the value the level's course was computed with;
          "watch": its place in the game's answer; "start": its value when a game starts;
          "changes" {value: (keys, delay, back)}: keys [[(region, watch of its trigger or None), ...], ...] give this value `delay` s
          after all the regions of one key were entered, for `back` s (None: for good);
          "every": (s open, s closed) or None;
          "discs" (n, 3: x, y, r): the ground that kills when it is closed; "needed": the course goes over it, "at" this far from the
          finish."""
        import dataclasses
        ny, nx = level.codes.shape
        ox, oy = level.raster_origin
        res = level.raster_res
        out = []

        def keys_of(ks):
            return [[(covered(r), _watch_index(self.md, ["trigger", t]) if t else None) for r, t in k] for k in ks]

        for k, g in enumerate(self.paints):
            w = _window(level, self.md, g["vertices"])
            if w is None:
                continue
            i0, j0, i1, j1 = w
            tiles = _states(g)
            index = [None] + [self.names.index(t) if t in self.names else None for t in tiles]
            opened = {v for v, t in enumerate(tiles, 1) if not self.deadly(t)}
            base = [self.names[int(md_before.tex[j, i])] for j, i in g["vertices"]]
            if not any(self.deadly(t) for t in base):
                opened.add(0)
            course = self.course.get(k)
            course = tiles.index(course) + 1 if course is not None else (tiles.index(base[0]) + 1 if base[0] in tiles else 0)
            shut = next((v for v in range(len(index)) if v not in opened and (v == 0 or index[v] is not None)), None)
            cells = np.zeros(0, dtype=np.int64)
            if shut is not None:
                tex = md_course.tex.copy()
                for j, i in g["vertices"]:
                    tex[j, i] = md_before.tex[j, i] if shut == 0 else index[shut]
                box = (ox + res * i0, oy + res * j0, ox + res * i1, oy + res * j1)
                here = level.codes[j0:j1 + 1, i0:i1 + 1]
                got = build_effective_raster(TerrainQuery(dataclasses.replace(md_course, tex=tex, hidden={})), box, res)[0]
                jj, ii = np.nonzero((got[:here.shape[0], :here.shape[1]] == CODE_KILL) & (here != CODE_KILL))
                cells = (jj + j0) * nx + (ii + i0)
            every = None
            if g["every"]:
                on = [s for t, s in g["every"].items() if not self.deadly(t)]
                off = [s for t, s in g["every"].items() if self.deadly(t)]
                every = (float(on[0]), float(off[0])) if on and off else None
            changes = {tiles.index(t) + 1: (keys_of(st["keys"]), float(st["delay"]), st["back"]) for t, st in g["states"].items()}
            out.append({"name": "ground (%d,%d)" % (self.md.origin[0] + 128 * g["vertices"][0][1], self.md.origin[1] + 128 * g["vertices"][0][0]),
                        "vertices": [tuple(v) for v in g["vertices"]], "tiles": index, "open": opened, "course": course,
                        "watch": _watch_index(self.md, g["watch"]), "start": tiles.index(base[0]) + 1 if base[0] in tiles else 0,
                        "changes": changes, "every": every, "cells": cells})
        for g in self.kills:
            if g["on"] and not g["keys"] and not g["every"]:
                continue                                     # (deadly for good: in the level's codes)
            r = covered(g["rect"])
            i0, i1 = max(int(math.ceil((r[0] - ox) / res)), 0), min(int(math.ceil((r[2] - ox) / res)), nx)
            j0, j1 = max(int(math.ceil((r[1] - oy) / res)), 0), min(int(math.ceil((r[3] - oy) / res)), ny)
            if i0 >= i1 or j0 >= j1:
                continue
            jj, ii = np.mgrid[j0:j1, i0:i1]
            cells = (jj * nx + ii).ravel()
            cells = cells[level.codes.ravel()[cells] != CODE_KILL]
            out.append({"name": "zone (%d,%d)" % (r[0], r[1]), "rect": r, "open": {0}, "course": 0,
                        "watch": _watch_index(self.md, ["trigger", g["trigger"]]), "start": 1 if g["on"] else 0,
                        "changes": {0: (keys_of(g["keys"]), 0.0, g.get("back"))} if g["keys"] else {},
                        "every": (float(g["every"][1]), float(g["every"][0])) if g["every"] else None, "cells": cells})
        from .level import _course_crosses
        for p in out:
            p["discs"] = self._discs(level, p["cells"])
            p["at"] = _course_crosses(level, p["cells"]) if p["course"] in p["open"] else None
            p["needed"] = p["at"] is not None
        return out

    @staticmethod
    def _discs(level, cells) -> np.ndarray:
        """Discs over these cells of the raster: the deadly ground of a closed gate, as the planner's timed hazards take it."""
        if not len(cells):
            return np.zeros((0, 3))
        jj, ii = np.divmod(np.asarray(cells), level.codes.shape[1])
        x = level.raster_origin[0] + level.raster_res * ii
        y = level.raster_origin[1] + level.raster_res * jj
        step = min(DISC, max(16.0, min(float(np.ptp(x)), float(np.ptp(y))) + level.raster_res))
        spots = {}
        for a, b in zip(x.tolist(), y.tolist()):
            spots.setdefault((int(a // step), int(b // step)), []).append((a, b))
        out = []
        for pts in spots.values():
            p = np.array(pts)
            c = 0.5 * (p.min(axis=0) + p.max(axis=0))
            out.append((c[0], c[1], float(np.hypot(*(p - c).T).max()) + 0.5 * level.raster_res))
        return np.array(out, dtype=np.float64)


def _window(level, md, vertices):
    """(i0, j0, i1, j1): the part of the level's raster that repainting these tiles can change, or None (outside)."""
    ny, nx = level.codes.shape
    js, is_ = [v[0] for v in vertices], [v[1] for v in vertices]
    m = 128.0 + WINDOW
    ox, oy, res = level.raster_origin[0], level.raster_origin[1], level.raster_res
    i0, i1 = max(int((md.origin[0] + 128.0 * min(is_) - m - ox) // res), 0), min(int((md.origin[0] + 128.0 * max(is_) + m - ox) // res) + 1, nx - 1)
    j0, j1 = max(int((md.origin[1] + 128.0 * min(js) - m - oy) // res), 0), min(int((md.origin[1] + 128.0 * max(js) + m - oy) // res) + 1, ny - 1)
    return (i0, j0, i1, j1) if i0 < i1 and j0 < j1 else None


def repaint(level, md, tex, vertices, zones=()):
    """The part of level.codes around these tiles, made again from the grid of tiles `tex`; the zones (x0, y0, x1, y1) are deadly.
    Returns the window (i0, j0, i1, j1) written, or None."""
    import dataclasses
    w = _window(level, md, vertices)
    if w is None:
        return None
    i0, j0, i1, j1 = w
    ox, oy, res = level.raster_origin[0], level.raster_origin[1], level.raster_res
    here = level.codes[j0:j1 + 1, i0:i1 + 1]
    # (only the tiles around: the grid of the map may be 500 x 500)
    a, b = max(min(v[0] for v in vertices) - 8, 0), min(max(v[0] for v in vertices) + 9, tex.shape[0])
    c, d = max(min(v[1] for v in vertices) - 8, 0), min(max(v[1] for v in vertices) + 9, tex.shape[1])
    part = dataclasses.replace(md, tex=tex[a:b, c:d], z=None, origin=(md.origin[0] + 128.0 * c, md.origin[1] + 128.0 * a), hidden={})
    q = TerrainQuery(part)
    # (a margin, left out: deadly ground within its tolerance of a ground outside the window was taken for deadly, 2026-12-23)
    m = int(math.ceil((max([t.tolerance_dist for t in q.types if t.kind == KIND_DEATH] + [0.0]) + 2.0 * res) / res)) + 1
    got = build_effective_raster(q, (ox + res * (i0 - m), oy + res * (j0 - m), ox + res * (i1 + m), oy + res * (j1 + m)), res)[0]
    here[:] = got[m:m + here.shape[0], m:m + here.shape[1]]
    for z in zones:
        _zone(level, z, w)
    return w


def _zone(level, r, window=None, code=CODE_KILL):
    """Writes a zone in level.codes (only what lies in the window); returns the part written, or None."""
    ox, oy, res = level.raster_origin[0], level.raster_origin[1], level.raster_res
    ny, nx = level.codes.shape
    wi0, wj0, wi1, wj1 = window if window is not None else (0, 0, nx - 1, ny - 1)
    i0, i1 = max(int(math.ceil((r[0] - ox) / res)), wi0), min(int(math.ceil((r[2] - ox) / res)), wi1 + 1)
    j0, j1 = max(int(math.ceil((r[1] - oy) / res)), wj0), min(int(math.ceil((r[3] - oy) / res)), wj1 + 1)
    if i0 >= i1 or j0 >= j1:
        return None
    level.codes[j0:j1, i0:i1] = code
    return i0, j0, i1 - 1, j1 - 1


class TriggerRun:
    """The gates of a level during one game: their state, the raster that goes with it, what is about to close, what to enter.

    The game says in which state each one is (GameState.watch, line C of the bridge). Without it (a map built before) the state is
    worked out from where the heroes went."""

    NEAR = 1800.0                # units: the gates given to the planner as things that close
    SPAN = 9.0                   # s ahead
    EDGE = 0.08                  # s: the moment of a change is known to a state or two

    def __init__(self, level):
        self.level, self.md = level, level.trigger_md
        self.patches = level.triggers
        self.tex = level.trigger_md.tex.copy()               # (the course's: every gate open)
        self.shown = [p["course"] for p in self.patches]     # the value the raster shows
        self.value = [p["start"] for p in self.patches]
        self.since = [None] * len(self.patches)              # when the present value was seen to come
        self.entered = {}                                    # (region, watch) -> when it was entered
        self.done = {}                                       # (patch, value) -> last completion taken into account
        self.coming = [[] for _ in self.patches]             # [(time, value)] the changes to come
        self.inside, self.started = set(), False
        self._way = self._links = None                       # (see on_the_way)
        self.always = {tuple(r) for r in level.trigger_kills}

    def _parts(self, t, positions, bits):
        first, self.started = not self.started, True
        parts = {part for p in self.patches for keys, _, _ in p["changes"].values() for key in keys for part in key}
        now = {part[0] for part in parts if any(part[0][0] <= x < part[0][2] and part[0][1] <= y < part[0][3] for x, y in positions)}
        for part in parts:
            region, watch = part
            if watch is not None and bits is not None and watch < len(bits):
                if bits[watch]:
                    self.entered.pop(part, None)
                elif part not in self.entered:
                    self.entered[part] = t if region in now or not first else -math.inf      # (before this pilot looked)
            elif region in now and region not in self.inside and (watch is None or part not in self.entered):
                self.entered[part] = t
        self.inside = now

    def update(self, t, positions, bits=None) -> list:
        """Takes in a state of the game: heroes at `positions`, its answer `bits`. Returns the windows of the raster changed."""
        self._parts(t, positions, bits)
        dirty = []
        for k, p in enumerate(self.patches):
            for value, (keys, delay, back) in p["changes"].items():
                full = [max(self.entered[part] for part in key) for key in keys if key and all(part in self.entered for part in key)]
                if full and max(full) > self.done.get((k, value), -math.inf):
                    at = self.done[(k, value)] = max(full)
                    self.coming[k] = [c for c in self.coming[k] if c[1] != value] + [(at + delay, value)]
                    if back is not None:
                        self.coming[k].append((at + delay + float(back), p["start"]))
                    self.coming[k].sort()
            w = p["watch"]
            old = self.value[k]
            if bits is not None and w is not None and w < len(bits):
                self.value[k] = int(bits[w])
                self.coming[k] = [c for c in self.coming[k] if c[0] > t - 1.0 and not (c[1] == self.value[k] and c[0] <= t + 0.3)]
            else:
                for c in [c for c in self.coming[k] if c[0] <= t]:
                    self.value[k] = c[1]
                    self.coming[k].remove(c)
            if self.value[k] != old:
                self.since[k] = t
            show = p["course"] if p["every"] and p["course"] in p["open"] else self.value[k]
            if show != self.shown[k]:
                self.shown[k] = show
                dirty.append(k)
        return self._paint(dirty)

    def _paint(self, dirty) -> list:
        out = []
        plain = self.level.trigger_plain
        for k in dirty:
            if "vertices" in self.patches[k]:
                p, v = self.patches[k], self.shown[k]
                tile = p["tiles"][v] if v < len(p["tiles"]) else None
                for j, i in p["vertices"]:
                    self.tex[j, i] = plain[j, i] if tile is None else tile
        zones = [p["rect"] for k, p in enumerate(self.patches) if "rect" in p and self.shown[k] not in p["open"]] + list(self.always)
        for k in dirty:
            p = self.patches[k]
            if "vertices" in p:
                w = repaint(self.level, self.md, self.tex, p["vertices"], zones)
            elif self.shown[k] not in p["open"]:
                w = _zone(self.level, p["rect"])
            else:                                            # (the ground under the zone again)
                w = repaint(self.level, self.md, self.tex, self._under(p["rect"]), zones)
            if w is not None:
                out.append(w)
        return out

    def window(self, k):
        """(i0, j0, i1, j1): the part of the raster that gate k changes, or None."""
        p = self.patches[k]
        return _window(self.level, self.md, p["vertices"] if "vertices" in p else self._under(p["rect"]))

    def _under(self, r) -> list:
        """The tiles of the corners of a zone."""
        ox, oy = self.md.origin
        h, w = self.tex.shape
        return [(min(max(int((y - oy) // 128), 0), h - 1), min(max(int((x - ox) // 128), 0), w - 1)) for x in (r[0], r[2]) for y in (r[1], r[3])]

    def closings(self, k, t):
        """[(from, to)]: when gate k is closed, among the times that the raster does not show."""
        p = self.patches[k]
        shut = self.value[k] not in p["open"]
        end = t + self.SPAN
        if p["every"] and p["course"] in p["open"]:
            on, off = p["every"]
            since = self.since[k]
            if since is None:
                return [(t - 1.0, end)] if shut else []
            out = []
            a = since if shut else since + on
            while a < end:
                out.append((a - self.EDGE, a + off + self.EDGE))
                a += on + off
            return out
        if shut:
            return []
        closing = [c[0] for c in self.coming[k] if c[1] not in p["open"]]
        return [(min(closing) - self.EDGE, end)] if closing and min(closing) < end else []

    def rows(self, t, x, y) -> np.ndarray:
        """The gates that close within SPAN near (x, y), as still monsters for that time (env.movers' rows)."""
        out = []
        for k, p in enumerate(self.patches):
            d = p["discs"]
            if not len(d):
                continue
            near = d[np.hypot(d[:, 0] - x, d[:, 1] - y) < self.NEAR]
            if not len(near):
                continue
            for a, b in self.closings(k, t):
                r = np.zeros((len(near), 7))
                r[:, 0], r[:, 1], r[:, 4], r[:, 5], r[:, 6] = near[:, 0], near[:, 1], a, b, near[:, 2]
                out.append(r)
        return np.concatenate(out) if out else np.zeros((0, 7))

    def beside(self, x, y, reach=48.0) -> bool:
        """Is this place on or next to ground that comes and goes?"""
        return any(len(p["discs"]) and bool((np.hypot(p["discs"][:, 0] - x, p["discs"][:, 1] - y) <= p["discs"][:, 2] + reach).any())
                   for p in self.patches)

    def wanted(self, d=math.inf) -> frozenset:
        """The regions a hero `d` from the finish has to enter to open the gates the course goes through (none: nothing to do, or it
        is on its way). (A gate behind it may well close: at the end of slideme6 level 4, the AI turned back to open it again.)"""
        shut = [k for k in self.shut() if self.patches[k]["needed"] and self.patches[k]["at"] <= d + 200.0]
        self.wanted_at = max([-1.0] + [self.patches[k]["at"] for k in shut if self.openers([k])])   # (how far from the finish the first gate still closed is)
        return self.openers(shut)

    def shut(self) -> list:
        """The gates that are closed, and stay so until a hero does something."""
        return [k for k, p in enumerate(self.patches)
                if not (p["every"] or self.value[k] in p["open"] or any(v in p["open"] for _, v in self.coming[k]))]

    def openers(self, gates) -> frozenset:
        """The regions to enter to open these gates."""
        out = set()
        for k in gates:
            p = self.patches[k]
            left = [[part[0] for part in key if part not in self.entered or part[1] is None] for v, (keys, _, _) in p["changes"].items()
                    if v in p["open"] for key in keys]
            left = [r for r in left if r]
            if left:
                out |= set(min(left, key=len))
        return frozenset(out)

    def on_the_way(self, goal_level, x, y) -> tuple:
        """The closed gates that the way from (x, y) to this goal goes over (kept until a gate changes or the hero is 500 units away).
        The way goes on beyond the portals: the closed gate of slideme6 level 4 is behind one, what opens it is before."""
        key = (id(goal_level), tuple(self.value), int(x // 500.0), int(y // 500.0))
        if self._way is not None and self._way[0] == key:
            return self._way[1]
        gates = [(k, self.patches[k]["discs"]) for k in self.shut() if len(self.patches[k]["discs"])]
        d, (ox, oy), c = goal_level.dist, goal_level.grid_origin, goal_level.grid_cell
        i, j = int((x - ox) // c), int((y - oy) // c)
        found = set()
        if self._links is None:
            self._links = {}                                 # (cell -> where a lane or a portal leads from there)
            for a, b, _ in getattr(self.level, "lane_links", None) or []:
                self._links.setdefault((int(a[0]), int(a[1])), []).append((int(b[0]), int(b[1])))
        links = self._links if c == 32.0 and tuple(goal_level.grid_origin) == tuple(self.level.grid_origin) else {}
        while gates and 0 < i < d.shape[1] - 1 and 0 < j < d.shape[0] - 1:
            around = d[j - 1:j + 2, i - 1:i + 2]
            dj, di = divmod(int(np.argmin(around)), 3)
            far = [q for q in links.get((j, i), ()) if d[q] < around[dj, di]]
            if far:
                j, i = min(far, key=lambda q: d[q])
            elif not np.isfinite(around[dj, di]) or (dj == 1 and di == 1):
                break
            else:
                i, j = i + di - 1, j + dj - 1
            px, py = ox + c * (i + 0.5), oy + c * (j + 0.5)
            found.update(k for k, e in gates if (np.hypot(e[:, 0] - px, e[:, 1] - py) <= e[:, 2]).any())
        self._way = (key, tuple(sorted(found)))
        return self._way[1]


def region_links(ways, origin, cell, gx, gy) -> list:
    """Links [((j, i) start, (j, i) landing, length)] of the distance grid: from the cells of each region to where it sends."""
    out = []
    for r, x, y, delay in ways:
        li, lj = int((x - origin[0]) // cell), int((y - origin[1]) // cell)
        if not (0 <= li < gx and 0 <= lj < gy):
            continue
        for j in range(max(int((r[1] - origin[1]) // cell), 0), min(int((r[3] - 1.0 - origin[1]) // cell), gy - 1) + 1):
            for i in range(max(int((r[0] - origin[0]) // cell), 0), min(int((r[2] - 1.0 - origin[0]) // cell), gx - 1) + 1):
                if (j, i) != (lj, li):
                    out.append(((j, i), (lj, li), 1.0 + 500.0 * delay))
    return out


def portal_rows(ways, hero_radius=0.0) -> np.ndarray:
    """Rows of the portal table (portals.portal_table) for the regions that teleport: discs along each region. The freeze is minus
    the delay (less a hair): the hero goes on for that long, then finds itself there (MEC's cooldown has no part in it)."""
    rows = []
    for r, x, y, delay in ways:
        w, h = r[2] - r[0], r[3] - r[1]
        step = max(min(w, h), CELL)
        nx, ny = max(int(math.ceil(w / step)), 1), max(int(math.ceil(h / step)), 1)
        for a in range(nx):
            for b in range(ny):
                rows.append((r[0] + w * (a + 0.5) / nx, r[1] + h * (b + 0.5) / ny, x, y, 1.0, 0.5 * max(w / nx, h / ny), -delay - 0.001))
    return np.array(rows, dtype=np.float64).reshape(-1, 7)
