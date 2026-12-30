"""Switches of MEC (clearMobs): touching the trigger monster switches its "block" monsters off for a while.

What the map script does (ClearMob.activate, touchMonster):
- touching the trigger does not kill; it switches every block monster off (TemporarilyDisableMonster) for
  `disableDuration` s, and touching it again starts the time again; a duration of 0 kills the blocks for good;
- a trigger holds ONE switch: each record naming it replaces the one before (Monster.setClearMob), as for the portals.

Levers (Alpha Slide, its own script AlphaSlide_leversAndObstacles, levels 5 and 7): a hero coming within 75 of a "lever"
monster takes away, for good, the "obstacle" monster nearest to it, and the lever. Which obstacle depends on those left
(two levers may have the same nearest one): a lever is a switch whose block is the nearest obstacle still there.

The AI (SwitchGoals): when the blocks close every way to the finish, go and touch the switch whose blocks open it, then
pass while they are off. The planner knows when they come back (fast_planner: a block switched off is left out of the
patrols and comes back as a still monster at that moment), so it does not start a crossing it cannot finish in time.
"""
from __future__ import annotations

import math
import threading

import numpy as np
from numba import njit

from .killers import FIRST_ID
from .physics import SLIDE_PERIOD
from .portals import _position

GOAL_SWITCH = "touch the switch"
GOAL_PASS = "pass the blocks (switch on)"
GOAL_ROUND = "finish, round the blocks"
NEVER = (1e18, 1e18, -1e18, -1e18)      # no "win" on an intermediate goal


@njit(cache=True, nogil=True)
def _same_ground(free, j0, i0):
    """The cells of `free` connected to (j0, i0) (8 neighbours)."""
    gy, gx = free.shape
    out = np.zeros((gy, gx), dtype=np.bool_)
    todo = [(j0, i0)]
    out[j0, i0] = True
    while todo:
        j, i = todo.pop()
        for a in range(max(j - 1, 0), min(j + 2, gy)):
            for b in range(max(i - 1, 0), min(i + 2, gx)):
                if free[a, b] and not out[a, b]:
                    out[a, b] = True
                    todo.append((a, b))
    return out


class _Missing(Exception):
    """A field choose needs is not made yet (it is being made in the background)."""


def effective_switches(level_json: dict, monster_types: dict, level) -> list:
    """[(trigger x, trigger y, reach, block indices in the level's monster table, block rows of level.portal_table,
    duration)]: the last record of each trigger monster that has at least one block the model knows. A block is a deadly
    monster, or a portal (Penguin Slide level 11: the blocks are portals that send the hero back; the switch makes them
    passable: a monster switched off loses its contact, MEC Monster.temporarilyDisable)."""
    from .level import monster_id
    mons = {monster_id(m, k): m for k, m in enumerate(level_json.get("monsters") or [])}
    index = {int(i): k for k, i in enumerate(np.asarray(level.mon_ids).tolist())}
    pt = getattr(level, "portal_table", np.zeros((0, 7)))
    last = {}
    for rec in level_json.get("clearMobs") or []:
        if rec.get("triggerMobId") is not None:
            last[int(rec["triggerMobId"])] = rec
    out = []
    for tid, rec in last.items():
        m = mons.get(tid)
        pos = _position(m) if m else None
        if pos is None:
            continue
        deadly, rows = [], []
        for b in rec.get("blockMobsIds") or []:
            b = int(b)
            if b in index:
                deadly.append(index[b])
                continue
            bm = mons.get(b)
            bp = _position(bm) if bm else None
            if bp is not None and len(pt):
                rows += [int(q) for q in np.nonzero(np.hypot(pt[:, 0] - bp[0], pt[:, 1] - bp[1]) < 1.0)[0]]
        if not deadly and not rows:
            continue
        r = float(monster_types.get(m.get("monsterTypeLabel"), {}).get("immolationRadius", 0) or 0) + level.hero_radius
        out.append((pos[0], pos[1], max(r, level.hero_radius), np.array(deadly, dtype=np.int64),
                    np.array(sorted(set(rows)), dtype=np.int64), float(rec.get("disableDuration") or 0.0)))
    return out


LEVER_REACH = 60.0          # the AI counts a lever touched within this (the game: 75, TriggerRegisterUnitInRangeSimple)


def lever_switches(level_json: dict, level) -> list:
    """[(lever x, lever y, reach, obstacle indices in the level's monster table, lever monster id)]: the levers of a level
    whose monsters include both "lever" and "obstacle" ones (the convention of the Alpha Slide script)."""
    from .level import monster_id
    index = {int(i): k for k, i in enumerate(np.asarray(level.mon_ids).tolist())}
    levers, obstacles = [], []
    for j, m in enumerate(level_json.get("monsters") or []):
        lab = m.get("monsterTypeLabel")
        if lab == "lever":
            pos = _position(m)
            if pos is not None:
                levers.append((pos[0], pos[1], monster_id(m, j)))
        elif lab == "obstacle" and monster_id(m, j) in index:
            obstacles.append(index[monster_id(m, j)])
    if not levers or not obstacles:
        return []
    idx = np.array(sorted(obstacles), dtype=np.int64)
    return [(x, y, LEVER_REACH, idx, int(mid)) for x, y, mid in levers]


class SwitchGoals:
    """The distance fields of a level with switches, and the choice of the goal. Fields (made when first needed, kept):
    the finish and the trigger of each switch, with the blocks of a given set of switches open and the others walls.
    """

    def __init__(self, level, goals, switches, levers=()):
        self.level = level
        self.goals = goals                      # LevelGoals: its _field (walls, edges, links) makes the fields
        # switches 0 .. n_clear - 1: clearMobs; then the levers, whose block is found when needed (_lever_remaining)
        self.n_clear = len(switches)
        self.switches = list(switches) + [(x, y, r, idx, np.zeros(0, dtype=np.int64), 0.0) for x, y, r, idx, _ in levers]
        self.lever_ids = [int(mid) for *_, mid in levers]
        self.obstacles = sorted({int(k) for _, _, _, idx, _ in levers for k in idx})
        self.removed = set()                    # obstacles taken away (indices in the level's monster table)
        self.used = set()                       # levers used (switch indices)
        self._recent = {}                       # ("k", obstacle) / ("i", lever) -> game time the AI saw it happen
        self.touched_at = [-math.inf] * len(self.switches)
        lv = level
        self.blocks = []                        # per switch: [(id, x, y, reach)] in the form of LevelGoals.blockers
        pt = lv.portal_table
        for _, _, _, idx, rows, _ in switches:
            # (walls of the fields: the deadly disc + SQUEEZE - 20, LevelGoals._field adds 20: no way squeezing by a block)
            w = self.SQUEEZE - 20.0
            self.blocks.append([(int(lv.mon_ids[k]), float(lv.mon_a[k, 0]), float(lv.mon_a[k, 1]),
                                 float(lv.mon_reach[k]) + lv.hero_radius + w) for k in idx]
                               + [(-1 - int(q), float(pt[q, 0]), float(pt[q, 1]), float(pt[q, 5]) + w) for q in rows])
        self.blocks += [[] for _ in levers]     # (a lever's block: the nearest obstacle left, _lever_remaining)
        self.until = [-math.inf] * len(self.switches)       # game time each switch stays on (inf: blocks dead for good)
        self._end = {}
        self._touch = {}
        self._last = None
        self._places = {}                       # id(goal level) -> (it, the switches whose blocks cover all of its place)
        self._bg_lock = threading.Lock()
        self._bg_busy = False

    def _end_target(self):
        x0, y0, x1, y1 = self.level.end_region
        return lambda cx, cy: (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)

    def _obstacle_block(self, k):
        lv = self.level
        return (int(lv.mon_ids[k]), float(lv.mon_a[k, 0]), float(lv.mon_a[k, 1]),
                float(lv.mon_reach[k]) + lv.hero_radius + self.SQUEEZE - 20.0)

    def _nearest_obstacle(self, i, remaining):
        tx, ty = self.switches[i][0], self.switches[i][1]
        a = self.level.mon_a
        return min(remaining, key=lambda k: math.hypot(float(a[k, 0]) - tx, float(a[k, 1]) - ty), default=None)

    def _lever_remaining(self, opened=()):
        """The obstacles still there once the levers in `opened` are used (in their order: each takes the nearest left)."""
        remaining = [k for k in self.obstacles if k not in self.removed]
        for i in sorted(opened):
            if i >= self.n_clear and i not in self.used:
                k = self._nearest_obstacle(i, remaining)
                if k is not None:
                    remaining.remove(k)
        return remaining

    def _walls(self, opened):
        """Blocks that are walls when the switches `opened` are on (a switch killed for good counts as on)."""
        return ([b for i, bl in enumerate(self.blocks) if i not in opened and self.until[i] != math.inf for b in bl]
                + [self._obstacle_block(k) for k in self._lever_remaining(opened)])

    def _key(self, opened):
        return frozenset(opened) | frozenset(i for i in range(self.n_clear) if self.until[i] == math.inf)

    def _cache_key(self, key):
        # (the fields depend only on the walls: after a lever, "nothing opened" has the walls "that lever opened" had)
        return frozenset(b[0] for b in self._walls(key))

    def end_level(self, opened=(), compute=True):
        """The finish, the blocks of the switches `opened` open, the others walls."""
        key = self._key(opened)
        ck = self._cache_key(key)
        if ck not in self._end:
            if not compute:
                raise _Missing()
            self._end[ck] = self.goals._level_with(self.goals._field(self._end_target(), self._walls(key), strict=True),
                                                   self.level.end_region)
        return self._end[ck]

    def touch_level(self, i, opened=(), compute=True):
        """The trigger of switch i, the blocks of the switches `opened` open."""
        key = self._key(opened)
        ck = (i, self._cache_key(key))
        if ck not in self._touch:
            if not compute:
                raise _Missing()
            tx, ty, r = self.switches[i][:3]
            reach = r + 10.0
            self._touch[ck] = self.goals._level_with(self.goals._field(
                lambda cx, cy: np.hypot(cx - tx, cy - ty) <= reach, self._walls(key), strict=True), NEVER)
        return self._touch[ck]

    # (names of the first version, kept for the probes and tests)
    def closed(self):
        return self.end_level(())

    def open_level(self, i):
        return self.end_level((i,))

    def warm(self):
        """The fields of the start of the level (in the background when the brain is made: a few seconds on a large
        level); those of the switches turned on are made when first needed."""
        self.end_level(())
        for i in range(len(self.switches)):
            if i in self.used:
                continue
            self.end_level((i,))
            self.touch_level(i)

    def touched(self, i, t):
        if i >= self.n_clear:
            if i in self.used:
                return
            k = self._nearest_obstacle(i, self._lever_remaining())
            self.used.add(i)
            self._recent[("i", i)] = t
            if k is not None:
                self.removed.add(k)
                self._recent[("k", k)] = t
            return
        self.touched_at[i] = t
        dur = self.switches[i][5]
        self.until[i] = math.inf if dur <= 0.0 else t + dur

    def watch(self, positions, t):
        """Heroes seen at `positions` [(x, y)] at game time t: a switch they touch is on."""
        for i, (tx, ty, r) in enumerate(s[:3] for s in self.switches):
            if any(math.hypot(x - tx, y - ty) <= r + 8.0 for x, y in positions):
                self.touched(i, t)

    RECENT = 1.0                # s during which what the AI saw itself outweighs a game line that has not caught up

    def sync(self, gone, disabled, t):
        """What the game says (lines Z and Y of the state, bridge/control.lua): the monsters of the level taken away
        (`gone`, ids) and those switched off (`disabled`, ids): whoever touched the switch, the player or another AI."""
        ids = np.asarray(self.level.mon_ids)
        gone, disabled = set(gone), set(disabled)
        for key, at in list(self._recent.items()):
            if t - at > self.RECENT or t < at:
                del self._recent[key]
        if self.n_clear < len(self.switches):
            self.removed = ({k for k in self.obstacles if int(ids[k]) in gone}
                            | {v for (c, v) in self._recent if c == "k"})
            self.used = ({self.n_clear + j for j, mid in enumerate(self.lever_ids) if mid in gone}
                         | {v for (c, v) in self._recent if c == "i"})
        for i in range(self.n_clear):
            blk = [int(ids[k]) for k in self.switches[i][3]]
            if not blk or blk[0] >= FIRST_ID:
                continue            # (blocks that are portals, or units of the map's script (killers.py): not in the lines)
            if all(b in gone for b in blk):
                self.until[i] = math.inf
            elif all(b in disabled or b in gone for b in blk):
                if self.until[i] <= t:          # switched on by someone else: on for its duration from now
                    self.until[i] = t + self.switches[i][5]
                    self.touched_at[i] = t
            elif self.until[i] > t and t - self.touched_at[i] > self.RECENT:
                self.until[i] = -math.inf       # the game says the blocks are back (the level started again...)

    def off_blocks(self, t):
        """({index in the level's monster table: game time it comes back}, {row of level.portal_table: the same}) of the
        blocks switched off now."""
        mons, rows = {}, {}
        for i, sw in enumerate(self.switches):
            if self.until[i] > t:
                for k in sw[3]:
                    mons[int(k)] = max(mons.get(int(k), -math.inf), self.until[i])
                for q in sw[4]:
                    rows[int(q)] = max(rows.get(int(q), -math.inf), self.until[i])
        for k in self.removed:
            mons[int(k)] = math.inf
        return mons, rows

    def reset(self):
        """The level starts again: every switch off, the blocks back."""
        self.until = [-math.inf] * len(self.switches)
        self.removed, self.used, self._recent = set(), set(), {}

    SWITCH_COST = 300.0         # path units added to the way by a switch (the timing: it may have to be touched again)

    def choose(self, x, y, t):
        """The choice below, made from the fields already made; those missing are made in a thread meanwhile (0.5 s
        each on a large level: the AI must not stand still while they are made) and the last choice is kept."""
        try:
            self._last = self._choose(x, y, t, False)
        except _Missing:
            with self._bg_lock:
                if not self._bg_busy:
                    self._bg_busy = True
                    threading.Thread(target=self._choose_bg, args=(x, y, t), daemon=True).start()
        return self._last

    def _choose_bg(self, x, y, t):
        try:
            self._choose(x, y, t, True)
        except Exception as e:              # (never kill the pilot for a goal)
            print("  switches: %s" % e)
        finally:
            self._bg_busy = False

    def place(self, touch) -> float:
        """How far from the finish the switch of this "touch" goal is, on the level's course (inf: off it)."""
        near = [(self._from_switch(touch, i), i) for i in range(len(self.switches))]
        return self._from_switch(self.level, min(near)[1]) if near else math.inf

    def _from_switch(self, level, i):
        """Distance in `level` from where a hero touching switch i stands: its centre, or around it within its reach
        (a lever of Alpha Slide level 5 stands 31 units from a deadly rock: no hero stands on it)."""
        tx, ty, r = self.switches[i][:3]
        best = level.distance_to_end(tx, ty)
        for a in range(0, 360, 30):
            for f in (0.5, 0.9):
                d = level.distance_to_end(tx + f * r * math.cos(math.radians(a)), ty + f * r * math.sin(math.radians(a)))
                if d < best:
                    best = d
        return best

    def _choose(self, x, y, t, compute):
        """(goal, level) when the blocks are in the way from (x, y), else None (the normal course). The course of the level
        crosses a block where it finds no other way (a static monster costs, it is no wall), and the planner, for which
        the block kills, stood in front of it (slideme10 level 5). The cheapest of: the finish with the switches that are
        on (round the other blocks), or touching a switch first, possibly a second one after it (Project Standy level 9:
        switch A opens the only passage to switch B, which opens the corridor to the finish)."""
        if not self.switches:
            return None
        n = len(self.switches)
        on = frozenset(i for i in range(n) if self.until[i] > t + 0.5)
        best = None
        lever = None
        fin = self.end_level(on, compute)
        d = fin.distance_to_end(x, y)
        if math.isfinite(d):
            best = (d, GOAL_PASS if on else GOAL_ROUND, fin)
        for i in range(n):
            if i in on or i in self.used:
                continue
            tl = self.touch_level(i, on, compute)
            dt = tl.distance_to_end(x, y)
            if not math.isfinite(dt):
                continue
            on_i = on | {i}
            rest = self._from_switch(self.end_level(on_i, compute), i)
            for j in range(n):
                if j in on_i or j in self.used:
                    continue
                if j >= self.n_clear and i >= self.n_clear:
                    continue                # (chains of levers: one at a time, below)
                dj = self._from_switch(self.touch_level(j, on_i, compute), i)
                if math.isfinite(dj):
                    rest = min(rest, dj + self._from_switch(self.end_level(on_i | {j}, compute), j) + self.SWITCH_COST)
            if not math.isfinite(rest):
                if i >= self.n_clear and (lever is None or dt < lever[0]):
                    lever = (dt, tl)
                continue
            score = dt + rest + self.SWITCH_COST
            if best is None or score < best[0]:
                best = (score, GOAL_SWITCH, tl)
        if best is None and lever is None:
            # More switches in a row than the chains above look at (Penguin Slide level 11, 2026-11-26: one switch per
            # "letter", four in turn; with the blocks of the later ones as walls no chain of two reached the finish, and
            # the AI stood before the first row of blocks). The switch that can be reached, then the way on, the switches
            # further on taken as open (each will be the goal when its turn comes).
            allon = frozenset(range(n))
            for i in range(n):
                if i in on or i in self.used:
                    continue
                tl = self.touch_level(i, on, compute)
                dt = tl.distance_to_end(x, y)
                if not math.isfinite(dt):
                    continue
                rest = self._from_switch(self.end_level(allon, compute), i)
                if math.isfinite(rest) and (best is None or dt + rest < best[0]):
                    best = (dt + rest, GOAL_SWITCH, tl)
            if best is not None:
                return best[1], best[2]
        if best is None and lever is not None:
            # the finish needs more levers than that (Alpha Slide level 5: all five, three obstacles in a row): each
            # lever takes one obstacle away; the nearest one that can be reached, then again from there
            return GOAL_SWITCH, lever[1]
        if best is None:
            return None
        if best[1] == GOAL_ROUND and math.isfinite(self.level.distance_to_end(x, y)) and not self.course_blocked(x, y, t):
            return None             # the course does not go through a block
        return best[1], best[2]

    PLACE_SPARE = 2.0           # s: the blocks must stay off this long after the hero is there

    def for_place(self, glv, x, y, t):
        """(goal, level) of the switch to touch before going to the place of `glv` (a throw zone), or None: every cell of that
        place the hero can go to lies in the disc of a block (slideme15 level 5: the only slab to throw the meteor from is taken by a deadly tree,
        which a switch takes away for 15 s; the AI turned round the slab for good, 2026-12-23)."""
        gj, gi = int((y - glv.grid_origin[1]) // glv.grid_cell), int((x - glv.grid_origin[0]) // glv.grid_cell)
        if not (0 <= gj < glv.dist.shape[0] and 0 <= gi < glv.dist.shape[1]) or not math.isfinite(glv.dist[gj, gi]):
            return None
        got = self._places.get(id(glv))
        if got is None or got[0] is not glv or not got[2][gj, gi]:
            mine = _same_ground(np.ascontiguousarray(np.isfinite(glv.dist)), gj, gi)
            j, i = np.nonzero((glv.dist <= 0.0) & mine)
            px = glv.grid_origin[0] + glv.grid_cell * (i + 0.5)
            py = glv.grid_origin[1] + glv.grid_cell * (j + 0.5)
            free, by = np.ones(len(px), dtype=bool), []
            for k in range(self.n_clear):
                hit = np.zeros(len(px), dtype=bool)
                for _, bx, by_, r in self.blocks[k]:
                    hit |= np.hypot(px - bx, py - by_) <= r
                if hit.any():
                    by.append(k)
                    free &= ~hit
            got = self._places[id(glv)] = (glv, () if free.any() or not len(px) else tuple(by), mine)
        speed = max(float(np.max(self.level.code_slide_move)) / SLIDE_PERIOD, 1.0)
        need = glv.distance_to_end(x, y) / speed + self.PLACE_SPARE
        best = None
        for k in got[1]:
            if self.until[k] - t < need:
                tl = self.touch_level(k)
                d = tl.distance_to_end(x, y)
                if math.isfinite(d) and (best is None or d < best[0]):
                    best = (d, GOAL_SWITCH, tl)
        return best[1:] if best is not None else None

    AHEAD = 2500.0              # units of the course looked at ahead of the hero
    SQUEEZE = 60.0              # a course passing this near a block's deadly edge goes through it for the planner (slideme10
                                # level 5: 20 units between the block and the deadly ground; the AI stood there 5 minutes)

    def course_blocked(self, x, y, t, along=None):
        """Does the course of the level (or the field `along`: a goal level), followed from (x, y) for AHEAD units, go through
        (or squeeze by) a block that is on? (The fields of the course and of the goals are not measured alike: their distances
        cannot be compared.)"""
        lv = self.level if along is None else along
        live = ([b for i, bl in enumerate(self.blocks) if not self.until[i] > t for b in bl]
                + [self._obstacle_block(k) for k in self._lever_remaining()])
        if not live:
            return False
        bx = np.array([b[1] for b in live])
        by = np.array([b[2] for b in live])
        br = np.array([b[3] for b in live])
        step = 16.0
        for _ in range(int(self.AHEAD / step)):
            if lv.in_end(x, y):
                return False
            if np.any(np.hypot(bx - x, by - y) <= br + 20.0):            # (br: + SQUEEZE - 20)
                return True
            dx, dy = lv.path_direction(x, y)
            n = math.hypot(dx, dy)
            if n < 1e-9:
                return False
            x, y = x + step * dx / n, y + step * dy / n
        return False
