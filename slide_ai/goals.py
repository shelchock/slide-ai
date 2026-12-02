"""Intermediate goals of a level: a meteor to pick up, a monster to bring down, then the finish.

In some levels a "clickable" monster (standing, wide radius) blocks the
way. A meteor (an item lying on the level) must be picked up, taken within range of the monster (spell of
the item, based on Storm Bolt: range 600) and thrown at it (right click on the monster). The game's
script (control.lua) picks up and throws by itself; here the planner is given the right destination:
a distance field to the meteors, then to the throw zone, then to the finish.
"""
from __future__ import annotations

import copy
import math
import os
import threading

import numpy as np

from . import load_npz, savez_atomic
from .mapdata import KIND_NONE, KIND_SLIDE, KIND_WALK, load_map
from .portals import PORTALS_VERSION
from .terrain import (CODE_KILL, CODE_NONE, EDGE_WEIGHT, EDGE_WEIGHT_ICE, _any_within, edge_penalty, geodesic_field,
                      without_small_kill)

THROW_RANGE = 600.0         # range of the spell A002 (Storm Bolt, not changed by the map)
THROW_MARGIN = 15.0         # aimed a little nearer than the range (control.lua throws at range - 10)
# A meteor is thrown only walking (not sliding): the throw zone is made of the cells of ground where
# one walks (the "intermediate platform"), within range of the monster.
GOAL_WALL_MARGINS = (40.0, 15.0)     # the static monsters' margin in the goal fields, widest first
TARGET_CLEAR = 36.0         # units of room the target cells of a goal (meteor, throw zone) are chosen to have, when there are such cells
CACHE_VERSION = 30           # 29: the fields pay for the band where spawned monsters appear (spawners.spawn_cost);
                             # 28          # 25: portals that send back are walls (level.back_portal_walls); 24: lanes at an angle (slides._diagonal_boxes); 23: portals without a touchable trigger left out (portals._effective); 22: throw cells counted if a point of them is in range (_throw_cells); 21: throw zones within 8 units of the edge of a platform (THROW_STAND); 20: the levels' rasters of level.CACHE_VERSION 19; 4: the fields use the links of the lanes (static slides); 5: meteor reach 64; 6: wider throw zone;
#                              7: and the jumps (Continental Slide level 5: the meteor lies on ground reached by a jump)
# A meteor is picked up when the hero is within 90 units of it (control.lua PICKUP_RADIUS), not necessarily on it:
# on Impossible Slide the meteors lie in death terrain, the hero takes them from the walkable ground 24 to 48 units
# away. The target is every ground cell within METEOR_REACH (cell centres: 16 units of slack on the 90).
# 2026-11-16: 94 (and the script picks up within 120, control.lua PICKUP_RADIUS). At 64 the target cells of Impossible Slide level 5
# were 20 to 40 units from the death terrain the meteors lie in, nearer than one step of the walk (47 units): every plan that
# followed the path overshot into it, and the AIs stood on the walkway, 105 units from the meteor. The walkway is the target now.
METEOR_REACH = 94.0

GOAL_END, GOAL_METEOR, GOAL_THROW = "finish", "meteor", "throw"
GOAL_WAIT_THROW = "wait near the monster (a teammate has the meteor)"

# Loop levels (no finish: the map never ends them): back and forth for ever between areas
# where a U-turn is possible. Each target is at the far end of a ring of ice, opposite its way in:
# the hero goes round the grass in the middle and comes out on the other side (turning 0.95 turn/s: a radius
# of ~92 units, no U-turn on the spot in a corridor of 128).
LOOP_CACHE_VERSION = 1
LOOPS = {
    "Back_This_Originhard_M2_20261002--v2.3.1": {0: [
        ("end of the level", (1224.0, 5312.0, 1352.0, 5440.0)),          # ring at the top right, upper arm
        ("U-turn near the jump", (-64.0, -4160.0, 64.0, -3904.0)),   # ring at the cross, below the cross
    ]},
    # a jump at the start leaves the platform for the terrain (no way back to it): the second target is where the jump
    # lands, the beginning of the ice course
    "Back_This_Invasion_M2_20261002--v2.3.1": {0: [
        ("end of the level", (2976.0, 9376.0, 3072.0, 9472.0)),           # top right
        ("back to the start", (-2560.0, 560.0, -2240.0, 760.0)),          # where the start jump lands
    ]},
}


AUTO_LOOP_VERSION = 1
BACK_ROOM = 160.0            # automatic loops: the return target has this much ground around it (room to turn)


def auto_loop(level, md, cache_dir=None):
    """Loop of a level that has no finish and no hand-made entry in LOOPS (the "Back This" maps): [(name, rect)].
    Target 1: the end the level found (the farthest point from the start). Target 2: the ice nearest to the start among
    what can be reached from that end (the course may leave the start behind it: Back This starts on a platform and a
    jump takes the hero off it), at least BACK_ROOM from the deadly ground, so that the hero can turn there."""
    from .level import level_jump_links
    from .mapdata import KIND_SLIDE
    from .terrain import _any_within
    lv = level
    links = level_jump_links(md, lv.codes, lv.raster_origin, lv.raster_res, lv.relief) if lv.relief is not None else []
    links = list(links) + list(getattr(lv, "lane_links", None) or [])
    forward = [(b, a, length) for a, b, length in links]       # distances from the end: links reversed
    x0, y0, x1, y1 = lv.end_region
    dist, _, g_origin, g_cell = geodesic_field(
        lv.codes, lv.raster_origin, lv.raster_res, lv.end_region, cell=lv.grid_cell, links=forward,
        target=lambda cx, cy: (cx >= x0 - lv.grid_cell) & (cx <= x1 + lv.grid_cell) & (cy >= y0 - lv.grid_cell)
        & (cy <= y1 + lv.grid_cell))
    gy, gx = dist.shape
    cx = g_origin[0] + g_cell * (np.arange(gx) + 0.5)
    cy = g_origin[1] + g_cell * (np.arange(gy) + 0.5)
    res = lv.raster_res
    ci = np.clip(np.round((cx - lv.raster_origin[0]) / res).astype(int), 0, lv.codes.shape[1] - 1)
    cj = np.clip(np.round((cy - lv.raster_origin[1]) / res).astype(int), 0, lv.codes.shape[0] - 1)
    kill = lv.codes == CODE_KILL
    roomy = ~_any_within(kill, int(BACK_ROOM / res))[cj[:, None], ci[None, :]]
    ice = lv.code_kind[lv.codes[cj[:, None], ci[None, :]]] == KIND_SLIDE
    ok = np.isfinite(dist) & roomy & ice & (dist > 2000.0)
    if not ok.any():
        return None
    sx = (lv.start_rect[0] + lv.start_rect[2]) / 2.0
    sy = (lv.start_rect[1] + lv.start_rect[3]) / 2.0
    d2 = np.where(ok, np.hypot(cx[None, :] - sx, cy[:, None] - sy), np.inf)
    j, i = np.unravel_index(int(np.argmin(d2)), d2.shape)
    h = 64.0
    back = (float(cx[i] - h), float(cy[j] - h), float(cx[i] + h), float(cy[j] + h))
    return [("end of the level", tuple(float(v) for v in lv.end_region)), ("back to the start side", back)]


_SHARED = {}                    # (map, level) -> the fields made during the game, shared by the AIs (LevelGoals._sh)
_SHARED_LOCK = threading.Lock()


# The thread that decides in real time (the pilot, HeroPilot.plan) does not wait for a field being made: it goes on with the
# last one of the same kind (the meteors on the ground before one was picked up, the throw zone with one more monster
# alive...) while the new one is made in the background. Penguin Slide level 10, 2026-11-26: a teammate picked up a meteor,
# the field of the meteors left took 0.55 s to make in AI 1's decision, which slid on without an order past the place to
# turn and died on the grass. The other threads (the classification of the meteors, prewarm) wait: they keep what they find.
REALTIME = threading.local()


class _Shared:
    """What the AIs of one level share: the fields made during the game (one per set of monsters alive, of meteors...).
    Each AI made its own: when a monster fell, the three made the same fields at once, and played at 4 decisions a second
    for 3 s (The Slide Garden level 4, 2026-11-21: two AIs died on the ice just after the throw)."""

    def __init__(self):
        self.fields = {}
        self.building = {}
        self.ahead = {}
        self.ahead_fields = {}
        self.lock = threading.RLock()
        self.ahead_busy = False
        self.last = {}                  # family of a field (its key without the sets it depends on) -> the last one made


class LevelGoals:
    """The distance fields of each goal, and the choice of the current goal."""

    def __init__(self, level, map_path, index, cache_dir=None):
        self.level = level
        level_index = index         # (`index` is reused below for the monsters)
        self._level_index = index
        self._guide = self._edge = self._room = None
        md = load_map(map_path, cache_dir)
        self._md = md
        self._links = None
        lj = md.levels[index]
        types = md.monster_types()
        self.meteors = np.array([(m["x"], m["y"]) for m in lj.get("meteors") or []], dtype=np.float64).reshape(-1, 2)
        hero = level.hero_radius
        self.blockers = []          # (id, x, y, portee de contact)
        self.hits = {}              # id -> meteors it takes to bring the monster down (nbMeteorsToKill)
        self._on_meteor_field = None    # the meteor (or "any") whose field this hero was last on (choose: hysteresis)
        self.job = None             # co-op: ("meteor", (x, y)) / ("throw", id) / ("wait", None): this AI's share (see choose)
        if len(self.meteors):
            from .level import monster_id
            for index, m in enumerate(lj["monsters"]):
                mt = types.get(m.get("monsterTypeLabel"), {})
                if m.get("monsterClassName") == "MonsterNoMove" and mt.get("isClickable"):
                    self.blockers.append((monster_id(m, index), float(m["x"]), float(m["y"]),
                                          float(mt.get("immolationRadius", 0)) + hero))
                    self.hits[self.blockers[-1][0]] = max(1, int(mt.get("nbMeteorsToKill", 1) or 1))
        self.active = bool(len(self.meteors) and self.blockers)
        self.present = None             # indices of the meteors still on the ground (None: not known: all of them)
        self.present_xy = None          # where they lie (n, 2) (None: not known; empty: none is left)
        with _SHARED_LOCK:
            self._sh = _SHARED.setdefault((os.path.abspath(map_path), index), _Shared())
        self._present_fields = self._sh.fields      # key -> distance field made when asked (meteors, throw zones...)
        self._ahead = self._sh.ahead                # (alive, meteors) -> meteors worth fetching (_good_meteors), in a thread
        self._ahead_fields = self._sh.ahead_fields
        self._ahead_lock = self._sh.lock
        self.levels = {GOAL_END: level}
        self.loop, self.loop_index, self.laps = [], 0, 0
        loop = LOOPS.get(md.name, {}).get(index)
        if loop is None and not lj.get("end") and len(md.levels) == 1:
            loop = auto_loop(level, md, cache_dir)        # a map made of one level without finish: there and back
        if loop and not self.active:
            self._setup_loop(md, index, loop, cache_dir)
        if not self.active:
            return
        cache = None
        if cache_dir:
            cache = os.path.join(cache_dir, md.name, "level_%02d_goals.npz" % level_index)
        fields = None
        if cache and os.path.exists(cache):
            c = load_npz(cache)
            portals_ok = (not len(getattr(level, "portal_table", ()))
                          or ("portals" in c.files and int(c["portals"]) == PORTALS_VERSION)) if c is not None else False
            if c is not None and int(c["version"]) == CACHE_VERSION and c["meteor_dist"].shape == level.dist.shape                     and portals_ok:         # (the box of the level and its portal links: as when the fields were made)
                fields = {k: (c[k + "_dist"], c[k + "_dir"]) for k in ["meteor"] + ["throw_%d" % b[0] for b in self.blockers]}
        if fields is None:
            fields = {}
            met = self.meteors
            fields["meteor"] = self._field(lambda cx, cy: np.min(
                [np.hypot(cx - x, cy - y) for x, y in met], axis=0) <= METEOR_REACH)
            for bid, bx, by, reach in self.blockers:
                lo, hi = reach + 40.0, THROW_RANGE - THROW_MARGIN
                fields["throw_%d" % bid] = self._field(self._throw_cells(bx, by, lo, hi))
            if cache:
                savez_atomic(cache, version=CACHE_VERSION, portals=PORTALS_VERSION,
                                    **{k + "_dist": v[0] for k, v in fields.items()},
                                    **{k + "_dir": v[1] for k, v in fields.items()})
        never = (1e18, 1e18, -1e18, -1e18)      # no "win" on an intermediate goal
        self.levels[GOAL_METEOR] = self._level_with(fields["meteor"], never)
        for bid, *_ in self.blockers:
            self.levels[(GOAL_THROW, bid)] = self._level_with(fields["throw_%d" % bid], never)
        if len(self.meteors) > 1 or len(self.blockers) > 1:
            self._warm()            # (fields will be asked for during the game: this meteor, the monsters still alive)

    def _setup_loop(self, md, index, loop, cache_dir):
        """One distance field per target of the loop (jumps included: after a death the hero starts again from the
        start and must jump again)."""
        lv = self.level
        cache = os.path.join(cache_dir, md.name, "level_%02d_loop.npz" % index) if cache_dir else None
        fields = None
        if cache and os.path.exists(cache):
            c = load_npz(cache)
            if c is not None and int(c["version"]) == LOOP_CACHE_VERSION and len(c.files) == 1 + 2 * len(loop):
                fields = [(c["dist_%d" % k], c["dir_%d" % k]) for k in range(len(loop))]
        if fields is None:
            from .level import level_jump_links
            links = level_jump_links(md, lv.codes, lv.raster_origin, lv.raster_res) if lv.relief is not None else []
            links = list(links) + list(getattr(lv, "lane_links", None) or [])
            fields = []
            for _, rect in loop:
                dist, direction, _, _ = geodesic_field(lv.codes, lv.raster_origin, lv.raster_res, rect,
                                                       cell=lv.grid_cell, links=links)
                fields.append((dist, direction))
            if cache:
                savez_atomic(cache, version=LOOP_CACHE_VERSION,
                                    **{"dist_%d" % k: f[0] for k, f in enumerate(fields)},
                                    **{"dir_%d" % k: f[1] for k, f in enumerate(fields)})
        self.loop = [(name, self._level_with(field, rect)) for (name, rect), field in zip(loop, fields)]

    def following(self):
        """The goal that will follow the current one (loop level), or None."""
        if not self.loop:
            return None
        return self.loop[(self.loop_index + 1) % len(self.loop)][1]

    THROW_STAND = 8.0           # units of walking ground around a cell of a throw zone. It was 24 ("stand well on it"):
                                # the platform of the meteor of monster 372 (The Slide Garden level 4) is in range only
                                # within 35 units of its edge: no throw cell at all, and the AIs that took that meteor
                                # wandered with it until they died (2026-11-21)

    def _walkable(self, cx, cy, m=None):
        """Cells (centres cx (1, gx), cy (gy, 1)) whose ground is walking ground, not ice, within m units (THROW_STAND)."""
        lv = self.level
        m = self.THROW_STAND if m is None else m
        ok = None
        for ox, oy in ((0, 0), (m, 0), (-m, 0), (0, m), (0, -m)):
            i = np.clip(np.round((cx + ox - lv.raster_origin[0]) / lv.raster_res).astype(int), 0, lv.codes.shape[1] - 1)
            j = np.clip(np.round((cy + oy - lv.raster_origin[1]) / lv.raster_res).astype(int), 0, lv.codes.shape[0] - 1)
            code = lv.codes[j, i]
            kind = lv.code_kind[code]
            w = ((kind == KIND_WALK) | (kind == KIND_NONE)) & (code != CODE_KILL)
            ok = w if ok is None else ok & w
        return ok

    _WARM_LOCK = threading.Lock()

    def _warm(self):
        """What every goal field of the level needs (the dilations of the ground: 0.7 s on a large level), computed once per
        level and shared by the AIs (they share the Level): each AI used to compute its own the first time a field was asked
        for in the game, in the middle of the piloting (Impossible Slide level 5, 2026-11-16: the three AIs unpiloted for 2.3
        to 4.5 s at the start of the level, one of them dead meanwhile). Done when the goals are made (in the background)."""
        if self._guide is not None:
            return
        lv = self.level
        with LevelGoals._WARM_LOCK:
            shared = lv.__dict__.get("_goal_warm")
            if shared is None:
                guide = without_small_kill(lv.codes, lv.raster_res)
                weights = np.where(lv.code_kind == KIND_WALK, EDGE_WEIGHT, np.where(lv.code_kind == KIND_SLIDE, EDGE_WEIGHT_ICE, 0.0))
                weights[CODE_NONE] = EDGE_WEIGHT
                gx = int(((lv.codes.shape[1] - 1) * lv.raster_res) // lv.grid_cell)
                gy = int(((lv.codes.shape[0] - 1) * lv.raster_res) // lv.grid_cell)
                edge = edge_penalty(guide, weights, lv.raster_origin, lv.raster_res, gx, gy, lv.grid_cell)
                room = _any_within(guide == CODE_KILL, int(round(TARGET_CLEAR / lv.raster_res)))
                from .level import level_jump_links
                jumps = level_jump_links(self._md, lv.codes, lv.raster_origin, lv.raster_res, lv.relief) if lv.relief is not None else []
                links = list(jumps) + list(getattr(lv, "lane_links", None) or [])
                shared = lv.__dict__["_goal_warm"] = (guide, edge, room, links)
            self._guide, self._edge, self._room, self._links = shared

    def _field(self, target, blockers=None, strict=False):
        """Distances to the target. The monsters to bring down are still alive during these goals: their
        deadly disc is a wall (else the shortest path would go through it, to the throw zone
        on the other side, and the hero would circle in front of the monster)."""
        lv = self.level
        self._warm()
        codes = self._guide.copy()
        back = getattr(lv, "back_walls", None)
        if back is not None and len(back):
            # (the portals that send the hero back are walls here as on the course: level.back_portal_walls)
            from .level import walled_codes
            codes = walled_codes(codes, lv.raster_origin, lv.raster_res, back)
        ny, nx = codes.shape
        xs = lv.raster_origin[0] + lv.raster_res * np.arange(nx)
        ys = lv.raster_origin[1] + lv.raster_res * np.arange(ny)
        for _, bx, by, reach in (self.blockers if blockers is None else blockers):
            codes[np.hypot(xs[None, :] - bx, ys[:, None] - by) <= reach + 20.0] = CODE_KILL
        near = self._room

        def roomy(cx, cy):
            """The target cells, those with some room around them if there are (a meteor is taken, a monster thrown at, from a
            point of the platform that is not at its edge: the hero approaches it keeping its distance from the deadly ground)."""
            m = target(cx, cy)
            ci = np.clip(np.round((cx - lv.raster_origin[0]) / lv.raster_res).astype(int), 0, codes.shape[1] - 1)
            cj = np.clip(np.round((cy - lv.raster_origin[1]) / lv.raster_res).astype(int), 0, codes.shape[0] - 1)
            free = m & ~near[cj, ci]
            return free if free.any() else m

        def field(c):
            d, dr, _, _ = geodesic_field(c, lv.raster_origin, lv.raster_res, lv.end_region, cell=lv.grid_cell,
                                         target=roomy, links=self._links or None, penalty=self._edge,
                                         extra=getattr(lv, "spawn_cost", None))
            return d, dr

        plain = field(codes)
        # The static monsters (bushes, statues...) are walls for the course to the meteor and to the throw zone as they are for the
        # course to the finish (level._course): the field went straight past a bush and the heroes, carrying a meteor, died on it
        # leaving the platform (Murloc v6.0 level 6). The widest margin that keeps the goal reachable from where it was.
        from .level import static_walls, walled_codes
        for margin in GOAL_WALL_MARGINS:
            walls = static_walls(self._md.levels[self._level_index], self._md.monster_types(), self._md.hero_collision_size(), margin)
            if not len(walls):
                break
            wf = field(walled_codes(codes, lv.raster_origin, lv.raster_res, walls))
            if all(self._finite_at(wf, c) == self._finite_at(plain, c) for c in self._probes()):
                return wf
        if strict:
            # (switches.py: a goal reached only THROUGH static monsters is not reached: their deadly discs at least are
            # walls. On Project Standy level 9 the way to switch B went through a fence of four bushes, whose discs
            # overlap; the switch A that opens the real way was never thought of)
            lj = self._md.levels[self._level_index]
            blocks = {int(b) for c in lj.get("clearMobs") or [] for b in c.get("blockMobsIds") or []}
            levers = getattr(self.level, "levers", None) or []
            blocks |= {int(self.level.mon_ids[k]) for lev in levers for k in lev[3]} | {int(lev[4]) for lev in levers}
            # (the blocks of the switches are not: the switch goals make walls of those that are on, `blockers`)
            walls = static_walls(lj, self._md.monster_types(), self._md.hero_collision_size(), 0.0, skip=blocks)
            if len(walls):
                return field(walled_codes(codes, lv.raster_origin, lv.raster_res, walls))
        return plain

    def _probes(self):
        """Places that must stay connected to the goal as they are in the plain field: the start of the level and the meteors."""
        r = self.level.start_rect
        return [(0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))] + [tuple(m) for m in self.meteors]

    def _finite_at(self, field, xy):
        return math.isfinite(self._level_with(field, (1e18, 1e18, -1e18, -1e18)).distance_to_end(float(xy[0]), float(xy[1])))

    def _level_with(self, field, end_region):
        lv = copy.copy(self.level)
        lv.dist, lv.path_dir = field
        lv.end_region = end_region
        return lv

    PRESENT_TOL = 60.0

    def set_present(self, positions):
        """The meteors lying on the ground, as the game reports them (line I of the state: (x, y) each). A meteor picked up
        (by a hero, thrown, or used) is no longer a place to go to: after the first throw on a level with several
        monsters and several meteors the AI went back to the empty place of the one it had taken (Murloc Slide v6.0
        level 2: three meteors for three monsters). An EMPTY list is an answer too: no meteor is left to fetch (Murloc
        v6.0 level 6, 2026-11-12: it was read as "not known" and the two AIs without a meteor circled for 45 s on the
        empty place of the one the third had taken). None: not known (older map): all of them, where they were made."""
        if positions is None or not len(self.meteors):
            self.present = self.present_xy = None
            return
        xy = np.array([(float(x), float(y)) for x, y in positions], dtype=np.float64).reshape(-1, 2)
        self.present_xy = xy                  # (a meteor dropped elsewhere than where it was made lies where it is)
        self.present = tuple(k for k, (mx, my) in enumerate(self.meteors)
                             if any(math.hypot(mx - x, my - y) <= self.PRESENT_TOL for x, y in xy))

    def _alive_walls(self, alive):
        """The blockers still alive: their deadly disc is a wall; a dead one is not (the throw zone of the second monster
        lies behind the first: with all the discs as walls it was unreachable once the first one had fallen)."""
        if alive is None:
            return None
        alive = set(alive)
        return [b for b in self.blockers if b[0] in alive]

    @staticmethod
    def _family(key):
        """The kind of a field, without the sets of meteors / monsters alive it depends on."""
        if key[0] == "meteor":
            return key[:1]
        return key[:3] if key[0] in ("meteor1", "spot") else key[:2]

    def _dynamic(self, key, make, fallback=None):
        """fallback: in real time, when no field of this kind was made yet, the one to go on with meanwhile (the field of
        the start of the level, every monster alive: made beforehand)."""
        sh = self._sh
        fam = self._family(key)
        with sh.lock:
            v = sh.fields.get(key)
            if v is not None:
                return v
            stale = (sh.last.get(fam) or fallback) if getattr(REALTIME, "on", False) else None
            ev = sh.building.get(key)
            mine = ev is None
            if mine:
                ev = sh.building[key] = threading.Event()
        if stale is not None:
            # real time: the last field of this kind meanwhile, the new one made in the background (if nobody makes it)
            if mine:
                def work():
                    try:
                        nv = self._level_with(make(), (1e18, 1e18, -1e18, -1e18))
                        with sh.lock:
                            sh.fields[key] = nv
                            sh.last[fam] = nv
                            while len(sh.fields) > 96:
                                del sh.fields[next(iter(sh.fields))]
                    finally:
                        with sh.lock:
                            sh.building.pop(key, None)
                        ev.set()
                threading.Thread(target=work, daemon=True).start()
            return stale
        if not mine:                    # another AI is making it: wait for it rather than make it again
            ev.wait(10.0)
            with sh.lock:
                v = sh.fields.get(key)
            if v is not None:
                return v
        try:
            v = self._level_with(make(), (1e18, 1e18, -1e18, -1e18))
            with sh.lock:
                sh.fields[key] = v
                sh.last[fam] = v
                while len(sh.fields) > 96:
                    del sh.fields[next(iter(sh.fields))]
        finally:
            if mine:
                with sh.lock:
                    sh.building.pop(key, None)
                ev.set()
        return v

    def _all_alive(self, alive):
        return alive is None or len(alive) == len(self.blockers)

    def _ahead_spot(self, xy, rest):
        x, y = float(xy[0]), float(xy[1])
        # (the same field as spot_field: one cache)
        return self.spot_field((x, y), rest)

    def _compute_ahead(self, alive, met):
        """{meteor: worth fetching}: from it a monster can be shot, and once that monster has fallen another meteor
        lying on the ground can still be reached from there (or it was the last monster). The Slide Garden level 2: the
        meteor nearest the AI after the first monster brought down the monster of a closed part of the level; with the
        two others alive no meteor could be reached from there any more, and the AI waited for minutes."""
        good = {}
        for m in met:
            ok = False
            for b in alive:
                if not math.isfinite(self.throw_level(b, alive).distance_to_end(m[0], m[1])):
                    continue
                rest = [a for a in alive if a != b]
                if not rest or any(math.isfinite(self._ahead_spot(m2, rest).distance_to_end(m[0], m[1]))
                                   for m2 in met if m2 != m):
                    ok = True
                    break
            good[m] = ok
        return good

    def prewarm(self, alive_next):
        """Makes, in a thread, the fields the AIs will ask for once a monster has fallen (`alive_next`: those left): a
        carrier is on its way to throw. Made when asked, they took the AIs' time just after the throw (The Slide Garden
        levels 2 and 4, 2026-11-21: 4 to 6 decisions a second for 3 s, two AIs dead on the ice each time)."""
        alive_next = tuple(sorted(alive_next))
        sh = self._sh
        with sh.lock:
            done = sh.__dict__.setdefault("prewarmed", set())
            if alive_next in done or not alive_next:
                return
            done.add(alive_next)

        def work():
            try:
                alive = list(alive_next)
                self.meteor_field(alive)
                for b in alive:
                    self.throw_level(b, alive)
                for m in self.present_meteors():
                    self.one_meteor_field(tuple(m), alive)
                self.good_meteors(alive, self.present_meteors())
                self.good_throw_targets(alive)
            except Exception as e:              # (a preparation: never kill the pilot for it)
                print("  goals prewarm: %s" % e)
        threading.Thread(target=work, daemon=True).start()

    def good_meteors(self, alive, met):
        """The meteors of `met` worth fetching (_compute_ahead); all of them until that is known (it is worked out in a
        thread: a few fields of 0.5 s each), or when none is (the AI does what it did before)."""
        met = [(float(m[0]), float(m[1])) for m in met]
        if len(met) < 2 or alive is None or len(alive) < 2:
            return met
        key = (tuple(sorted(alive)), tuple(sorted(met)))
        good = self._ahead.get(key)
        if good is None:
            with self._ahead_lock:
                if not self._sh.ahead_busy:
                    self._sh.ahead_busy = True

                    def work():
                        try:
                            self._ahead[key] = self._compute_ahead(list(alive), met)
                        except Exception as e:          # (never kill the pilot for a preference)
                            self._ahead[key] = {}
                            print("  meteors ahead: %s" % e)
                        finally:
                            self._sh.ahead_busy = False
                    threading.Thread(target=work, daemon=True).start()
            return met
        keep = [m for m in met if good.get(m, True)]
        return keep or met

    def meteor_field(self, alive=None):
        """Distance field to the meteors still on the ground (all of them where they were made if the game did not say),
        with the discs of the blockers still alive as walls. None: no meteor is left on the ground."""
        if self.present_xy is None:
            met, every = self.meteors, True
        else:
            met = self.present_xy
            every = len(met) == len(self.meteors) and len(self.present or ()) == len(self.meteors)
        if not len(met):
            return None
        kept = self.good_meteors(alive, met)
        if len(kept) < len(met):
            met, every = np.array(kept, dtype=np.float64).reshape(-1, 2), False
        if every and self._all_alive(alive):
            return self.levels[GOAL_METEOR]
        key = ("meteor", tuple(sorted((int(round(x / 8.0)), int(round(y / 8.0))) for x, y in met)),
               None if alive is None else tuple(sorted(alive)))
        return self._dynamic(key, lambda: self._field(lambda cx, cy: np.min(
            [np.hypot(cx - x, cy - y) for x, y in met], axis=0) <= METEOR_REACH, self._alive_walls(alive)),
            fallback=self.levels.get(GOAL_METEOR))

    def one_meteor_field(self, xy, alive=None):
        """Distance field to ONE meteor lying at `xy` (the one this AI was given). None: it is no longer on the ground."""
        met = self.present_meteors()
        if not len(met) or float(np.min(np.hypot(met[:, 0] - xy[0], met[:, 1] - xy[1]))) > self.PRESENT_TOL:
            return None
        x, y = float(xy[0]), float(xy[1])
        key = ("meteor1", int(round(x / 8.0)), int(round(y / 8.0)), None if alive is None else tuple(sorted(alive)))
        return self._dynamic(key, lambda: self._field(lambda cx, cy: np.hypot(cx - x, cy - y) <= METEOR_REACH,
                                                      self._alive_walls(alive)))

    def good_throw_targets(self, alive):
        """The monsters of `alive` whose meteor's place (live_spots: the meteor nearest to their throw zone) is worth
        going to (good_meteors, all of them until that is known)."""
        self.live_spots(alive)
        spots = {b: tuple(float(v) for v in m) for m, b in zip(self.meteors, self._spot_monster) if b is not None}
        mine = [spots[b] for b in alive if b in spots]
        good = set(self.good_meteors(alive, mine)) if len(mine) >= 2 else set(mine)
        return [b for b in alive if b not in spots or spots[b] in good]

    def live_spots(self, alive):
        """The places where the meteors lie at the start whose monster is still alive: each meteor's monster is the one
        whose throw zone is nearest to it (all monsters alive). A spot whose monster fell is no place to wait for a
        meteor (The Slide Garden level 2: the AIs went to the place of the meteor of the first monster)."""
        if getattr(self, "_spot_monster", None) is None:
            pair = []
            for m in self.meteors:
                d = [(self.levels[(GOAL_THROW, b[0])].distance_to_end(m[0], m[1]), b[0]) for b in self.blockers
                     if (GOAL_THROW, b[0]) in self.levels]
                d = [v for v in d if math.isfinite(v[0])]
                pair.append(min(d)[1] if d else None)
            self._spot_monster = pair
        alive = set(alive or ())
        return [tuple(float(v) for v in m) for m, b in zip(self.meteors, self._spot_monster) if b is None or b in alive]

    def spot_field(self, xy, alive=None):
        """Distance field to a place where a meteor lies at the start of the level, whether it is there now or not."""
        x, y = float(xy[0]), float(xy[1])
        key = ("spot", int(round(x / 8.0)), int(round(y / 8.0)), None if alive is None else tuple(sorted(alive)))
        return self._dynamic(key, lambda: self._field(lambda cx, cy: np.hypot(cx - x, cy - y) <= METEOR_REACH,
                                                      self._alive_walls(alive)))

    def throw_level(self, bid, alive=None):
        """Distance field to the throw zone of blocker `bid`, the discs of the other blockers still alive being walls."""
        if self._all_alive(alive):
            return self.levels[(GOAL_THROW, bid)]
        b = next(b for b in self.blockers if b[0] == bid)
        lo, hi = b[3] + 40.0, THROW_RANGE - THROW_MARGIN
        walls = self._alive_walls(set(alive) | {bid})
        return self._dynamic(("throw", bid, tuple(sorted(alive))), lambda: self._field(
            self._throw_cells(b[1], b[2], lo, hi), walls), fallback=self.levels.get((GOAL_THROW, bid)))

    SUB = ((0.0, 0.0), (10.0, 10.0), (-10.0, 10.0), (10.0, -10.0), (-10.0, -10.0), (14.0, 0.0), (-14.0, 0.0),
           (0.0, 14.0), (0.0, -14.0))

    def _throw_cells(self, bx, by, lo, hi):
        """Cells of the throw zone of a monster at (bx, by): a cell counts if a point of it (SUB) is in range, on walking
        ground. Taken at the centres only, a zone thinner than a cell had no cell at all (The Slide Garden level 4:
        monster 372 is in range only from a strip some 20 units wide at the edge of its meteor's platform; the model
        thought it could not be shot, and its meteor of no use). The last steps to a point in range: standing_point."""
        def cells(cx, cy):
            ok = None
            for ox, oy in self.SUB:
                d = np.hypot(cx + ox - bx, cy + oy - by)
                w = (d >= lo) & (d <= hi) & self._walkable(cx + ox, cy + oy)
                ok = w if ok is None else ok | w
            return ok
        return cells

    def standing_point(self, bid, x, y, radius=96.0):
        """The point nearest to (x, y), within `radius`, where a hero stands in range of monster `bid` on walking ground
        (None: none)."""
        b = next((b for b in self.blockers if b[0] == bid), None)
        if b is None:
            return None
        lo, hi = b[3] + 40.0, THROW_RANGE - THROW_MARGIN
        xs = np.arange(x - radius, x + radius + 1.0, 4.0)
        ys = np.arange(y - radius, y + radius + 1.0, 4.0)
        X, Y = np.meshgrid(xs, ys)
        d = np.hypot(X - b[1], Y - b[2])
        ring = (d >= lo) & (d <= hi)
        ok = None
        for m in (20.0, 14.0, 8.0):     # the farthest from the edge there is (the hero walks on a little after the throw)
            ok = ring & self._walkable(X, Y, m)
            if ok.any():
                break
        if not ok.any():
            return None
        dd = np.where(ok, np.hypot(X - x, Y - y), np.inf)
        j, i = np.unravel_index(int(np.argmin(dd)), dd.shape)
        return float(X[j, i]), float(Y[j, i])

    def present_meteors(self):
        """Positions (n, 2) of the meteors still on the ground (all, where they were made, if not known; may be empty)."""
        return self.meteors if self.present_xy is None else self.present_xy

    NEAR_STEPS = (32.0, 64.0, 96.0, 128.0)      # units: how far around a point a field may be looked at (_reaches)

    @classmethod
    def _reaches(cls, fld, x, y):
        """Does the distance field `fld` lead on from (x, y)? It is undefined on the cells the model counts as deadly, and a
        hero sliding over one (a thin strip of the ground, crossed in a moment: the hero is alive) is on its way all the
        same. Taken as lost, the goal "go and fetch the meteor" was dropped for "wait near the monster" at each such
        passage, the opposite way: the AI went back and forth over the strips instead of going (Impossible Slide level 4,
        demo of 2026-11-18, 9 % of the states of the heroes were on such cells there)."""
        if math.isfinite(fld.distance_to_end(x, y)):
            return True
        for r in cls.NEAR_STEPS:
            for k in range(8):
                a = k * math.pi / 4.0
                if math.isfinite(fld.distance_to_end(x + r * math.cos(a), y + r * math.sin(a))):
                    return True
        return False

    def choose(self, has_meteor, alive_blockers, x, y, team_meteor=False):
        """Current goal and its level (distance field): the finish if no blocker is alive. Loop
        level: the next target as soon as the hero is in the current one.
        team_meteor (co-op): a living teammate carries a meteor; without a meteor, the AI does not go back
        for one: it goes to the throw platform (on the way to the finish) and waits for the
        monster to fall (2026-11-08: AI 1, revived without a meteor, went back to fetch one)."""
        if self.loop:
            name, glv = self.loop[self.loop_index]
            if glv.in_end(x, y):
                self.loop_index = (self.loop_index + 1) % len(self.loop)
                if self.loop_index == 0:
                    self.laps += 1
                name, glv = self.loop[self.loop_index]
            return name, glv
        if not self.active or not alive_blockers:
            return GOAL_END, self.levels[GOAL_END]
        if has_meteor:
            self._on_meteor_field = None
        if self.job is not None:
            # the share of this AI in the work of the team (piloter.share_meteor_work): this meteor, or this monster
            kind, arg = self.job
            if kind == "meteor" and not has_meteor:
                fld = self.one_meteor_field(arg, alive_blockers)
                if fld is not None:
                    if self._reaches(fld, x, y):
                        self._on_meteor_field = arg
                        return GOAL_METEOR, fld
                    if self._on_meteor_field == arg:
                        return GOAL_METEOR, fld          # (off the field for a moment, see _reaches: the goal stays)
            elif kind == "goto" and not has_meteor:
                # a meteor platform with no meteor on it now (piloter.share_meteor_work): a teammate carries it but is not
                # past half of the way yet
                fld = self.spot_field(arg, alive_blockers)
                if fld is not None and self._reaches(fld, x, y):
                    return GOAL_METEOR, fld
            elif kind == "throw" and has_meteor and arg in alive_blockers:
                return GOAL_THROW, self.throw_level(arg, alive_blockers)
            elif kind == "wait":
                team_meteor = True
        if not has_meteor and not team_meteor:
            fld = self.meteor_field(alive_blockers)
            if fld is not None:
                if self._reaches(fld, x, y):
                    self._on_meteor_field = "any"
                    return GOAL_METEOR, fld
                if self._on_meteor_field == "any":
                    return GOAL_METEOR, fld
            # no meteor to go and fetch (none on the ground, or none that can be reached from here: a hero carries them
            # all, or one lies on ground nobody can reach): like with a teammate who carries one, go and wait at the
            # throw platform, on the way of the level
        # the nearest living blocker (in path distance), among those whose own meteor's place is no dead end once it has
        # fallen (_compute_ahead; The Slide Garden level 2: a meteor picked up again after a death, the nearest monster led
        # the AI into the part of the level it could not leave)
        cands = list(alive_blockers)
        if has_meteor and len(cands) > 1:
            ok = self.good_throw_targets(alive_blockers)
            reach = [b for b in ok if math.isfinite(self.throw_level(b, alive_blockers).distance_to_end(x, y))]
            if reach:
                cands = reach
        best = min(cands, key=lambda b: self.throw_level(b, alive_blockers).distance_to_end(x, y))
        if has_meteor and not any(self._reaches(self.throw_level(b, alive_blockers), x, y) for b in alive_blockers):
            # no throw zone can be reached from here (a meteor picked up on the way, where no monster can be shot from:
            # The Slide Garden level 4, the AIs wandered with it until they died): the course of the level
            return GOAL_END, self.levels[GOAL_END]
        return (GOAL_THROW if has_meteor else GOAL_WAIT_THROW), self.throw_level(best, alive_blockers)
