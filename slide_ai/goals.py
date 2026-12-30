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
from .lava import LAVA_VERSION, wrong_way
from .mapdata import KIND_NONE, KIND_SLIDE, KIND_WALK, load_map
from .portals import PORTALS_VERSION
from .terrain import (CODE_KILL, CODE_NONE, EDGE_MARGIN, EDGE_WEIGHT, EDGE_WEIGHT_ICE, SMALL_KILL, _any_within, edge_penalty, geodesic_field,
                      without_small_kill)

THROW_RANGE = 600.0         # range of the spell A002 (Storm Bolt, not changed by the map)
THROW_MARGIN = 15.0         # aimed a little nearer than the range (control.lua throws at range - 10)
# A meteor is thrown only walking (not sliding): the throw zone is made of the cells of ground where
# one walks (the "intermediate platform"), within range of the monster.
GOAL_WALL_MARGINS = (40.0, 15.0)     # the static monsters' margin in the goal fields, widest first
TARGET_CLEAR = 36.0         # units of room the target cells of a goal (meteor, throw zone) are chosen to have, when there are such cells
CACHE_VERSION = 32           # 32: the way back from the throw zones stays open (_probes); 31: the levels' rasters of level.CACHE_VERSION 20; 29: the fields pay for the band where spawned monsters appear (spawners.spawn_cost);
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
        self.order, self.order_lock = None, threading.Lock()
        self.last = {}                  # family of a field (its key without the sets it depends on) -> the last one made


class LevelGoals:
    """The distance fields of each goal, and the choice of the current goal."""

    def __init__(self, level, map_path, index, cache_dir=None):
        self.level = level
        level_index = index         # (`index` is reused below for the monsters)
        self._level_index = index
        self._guide = self._edge = self._room = None
        self._probe_list, self._zone_cache = None, {}
        self.order = {}             # which meteor at which monster, when it matters (order.py)
        self.carriers, self.carried = 0, {}     # the heroes that carry a meteor; hero -> number of its meteor (None: not known)
        self._carry_seen = None
        md = load_map(map_path, cache_dir)
        self._md = md
        self._links = None
        lj = md.levels[index]
        types = md.monster_types()
        self.meteors = np.array([(m["x"], m["y"]) for m in lj.get("meteors") or []], dtype=np.float64).reshape(-1, 2)
        hero = level.hero_radius
        self.blockers = []          # (id, x, y, portee de contact)
        self.deliveries = {}        # id -> region where a meteor is carried, for those not thrown at (killers.deliveries)
        self.hits = {}              # id -> meteors it takes to bring the monster down (nbMeteorsToKill)
        self._on_meteor_field = None    # the meteor (or "any") whose field this hero was last on (choose: hysteresis)
        self._aim = None            # the monster the meteor in hand is for (choose: kept in the air)
        self.job = None             # co-op: ("meteor", (x, y)) / ("throw", id) / ("wait", None): this AI's share (see choose)
        if len(self.meteors):
            from .level import monster_id, to_bring_down
            for index, m in enumerate(lj["monsters"]):
                mt = types.get(m.get("monsterTypeLabel"), {})
                if m.get("monsterClassName") == "MonsterNoMove" and to_bring_down(m, mt):
                    self.blockers.append((monster_id(m, index), float(m["x"]), float(m["y"]),
                                          float(mt.get("immolationRadius", 0)) + hero))
                    self.hits[self.blockers[-1][0]] = max(1, int(mt.get("nbMeteorsToKill", 1) or 1))
                    if m.get("_delivery"):
                        self.deliveries[self.blockers[-1][0]] = [float(v) for v in m["_delivery"]]
        self.home, self.moved, self._look = list(self.blockers), {}, {}     # (where the level puts them; see place)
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
                          or ("portals" in c.files and int(c["portals"]) == getattr(level, "portals_v", PORTALS_VERSION))) if c is not None else False
            # (what the triggers of the map open: as when the fields were made)
            portals_ok = portals_ok and (int(c["terrain"]) if "terrain" in c.files else 0) == getattr(level, "terrain_sig", 0)
            portals_ok = portals_ok and (int(c["dead"]) if "dead" in c.files else 0) == getattr(level, "dead_sig", 0)      # (level.close_dead_ends)
            portals_ok = portals_ok and (level_index not in md.hidden or "repainted" in c.files)      # (hidden.py)
            portals_ok = portals_ok and (getattr(level, "lava", None) is None or ("lava" in c.files and int(c["lava"]) == LAVA_VERSION))
            if c is not None and int(c["version"]) == CACHE_VERSION and c["meteor_dist"].shape == level.dist.shape                     and portals_ok:         # (the box of the level and its portal links: as when the fields were made)
                fields = {k: (c[k + "_dist"], c[k + "_dir"]) for k in ["meteor"] + ["throw_%d" % b[0] for b in self.blockers]}
        if fields is None:
            fields = {}
            met = self.meteors
            fields["meteor"] = self._field(lambda cx, cy: np.min(
                [np.hypot(cx - x, cy - y) for x, y in met], axis=0) <= METEOR_REACH)
            for bid, bx, by, reach in self.blockers:
                lo, hi = reach + 40.0, THROW_RANGE - THROW_MARGIN
                fields["throw_%d" % bid] = self._field(self._throw_cells(bx, by, lo, hi, bid))
            if cache:
                savez_atomic(cache, version=CACHE_VERSION, portals=getattr(level, "portals_v", PORTALS_VERSION),
                                    terrain=getattr(level, "terrain_sig", 0), lava=LAVA_VERSION, dead=getattr(level, "dead_sig", 0), **({"repainted": 1} if level_index in md.hidden else {}),
                                    **{k + "_dist": v[0] for k, v in fields.items()},
                                    **{k + "_dir": v[1] for k, v in fields.items()})
        if getattr(level, "lava", None) is not None and wrong_way(level, level) is not None:
            x0, y0, x1, y1 = level.end_region       # (the way to the finish too)
            self.levels[GOAL_END] = self._level_with(self._field(
                lambda cx, cy: (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1), ()), level.end_region)
        never = (1e18, 1e18, -1e18, -1e18)      # no "win" on an intermediate goal
        self.levels[GOAL_METEOR] = self._level_with(fields["meteor"], never)
        for bid, *_ in self.blockers:
            self.levels[(GOAL_THROW, bid)] = self._level_with(fields["throw_%d" % bid], never)
        if len(self.meteors) > 1 or len(self.blockers) > 1:
            self._warm()            # (fields will be asked for during the game: this meteor, the monsters still alive)
        if len(self.blockers) > 1:
            from .order import order_table
            sig = [CACHE_VERSION, LAVA_VERSION, int(getattr(level, "terrain_sig", 0)), int(getattr(level, "portals_v", PORTALS_VERSION)),
                   list(level.dist.shape), [[int(b[0]), int(self.hits[b[0]])] for b in self.blockers], self.meteors.tolist()]
            if getattr(level, "dead_sig", 0):
                sig.append(level.dead_sig)
            with self._sh.order_lock:       # (made once for the AIs of the level)
                if self._sh.order is None or self._sh.order[0] != sig:
                    self._sh.order = (sig, order_table(
                        self, os.path.join(cache_dir, md.name, "level_%02d_order.json" % level_index) if cache_dir else None, sig))
                self.order = self._sh.order[1]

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
                weights = self._edge_weights()
                gx = int(((lv.codes.shape[1] - 1) * lv.raster_res) // lv.grid_cell)
                gy = int(((lv.codes.shape[0] - 1) * lv.raster_res) // lv.grid_cell)
                edge = edge_penalty(guide, weights, lv.raster_origin, lv.raster_res, gx, gy, lv.grid_cell)
                room = _any_within(guide == CODE_KILL, int(round(TARGET_CLEAR / lv.raster_res)))
                from .level import level_jump_links
                jumps = level_jump_links(self._md, lv.codes, lv.raster_origin, lv.raster_res, lv.relief) if lv.relief is not None else []
                links = list(jumps) + list(getattr(lv, "lane_links", None) or [])
                shared = lv.__dict__["_goal_warm"] = (guide, edge, room, links)
            self._guide, self._edge, self._room, self._links = shared

    def _edge_weights(self):
        kinds = self.level.code_kind
        weights = np.where(kinds == KIND_WALK, EDGE_WEIGHT, np.where(kinds == KIND_SLIDE, EDGE_WEIGHT_ICE, 0.0))
        weights[CODE_NONE] = EDGE_WEIGHT
        return weights

    def ground_now(self, gates):
        """(guide, edge, room, links) of the ground with the gates as they are (triggers.TriggerRun), for the ways to what opens them.
        _warm's is the ground of when the goals were made, and stays so: the ways to the circles went through the gates that were
        closed (SlideProject level 12: the AI in front of one for good, 2026-12-23). Only the ground around the gates that changed is
        looked at again."""
        self._warm()
        lv = self.level
        with LevelGoals._WARM_LOCK:
            got = lv.__dict__.get("_gate_ground")
            if got is None:
                got = lv.__dict__["_gate_ground"] = {"shown": [None] * len(gates.patches), "guide": self._guide.copy(),
                                                     "edge": self._edge.copy(), "room": self._room.copy()}
            shown = list(gates.shown)
            for k in range(len(shown)):
                w = gates.window(k) if shown[k] != got["shown"][k] else None
                if w is not None:
                    self._ground_around(got, *w)
            got["shown"] = shown
            return got["guide"], got["edge"], got["room"], self._links

    def _ground_around(self, got, i0, j0, i1, j1):
        lv = self.level
        res, cell, (ox, oy) = lv.raster_res, lv.grid_cell, lv.raster_origin
        per, (ny, nx) = int(round(cell / res)), lv.codes.shape
        # (what is written around the gate, and the margin it is worked out from: whole cells of the grid)
        near = int(math.ceil((EDGE_MARGIN + TARGET_CLEAR + SMALL_KILL * 4.0) / cell))
        a0, b0 = max(i0 // per - near, 0), max(j0 // per - near, 0)
        a1, b1 = min(i1 // per + near + 1, got["edge"].shape[1]), min(j1 // per + near + 1, got["edge"].shape[0])
        c0, d0, c1, d1 = max(a0 - near, 0), max(b0 - near, 0), min(a1 + near, nx // per + 1), min(b1 + near, ny // per + 1)
        part = without_small_kill(lv.codes[d0 * per:d1 * per + 1, c0 * per:c1 * per + 1], res)
        jj, ii = (b0 - d0) * per, (a0 - c0) * per
        hj, hi = (b1 - b0) * per + 1, (a1 - a0) * per + 1
        into = (slice(b0 * per, min(b0 * per + hj, ny)), slice(a0 * per, min(a0 * per + hi, nx)))
        size = (slice(jj, jj + into[0].stop - into[0].start), slice(ii, ii + into[1].stop - into[1].start))
        got["guide"][into] = part[size]
        got["room"][into] = _any_within(part == CODE_KILL, int(round(TARGET_CLEAR / res)))[size]
        edge = edge_penalty(part, self._edge_weights(), (ox + cell * c0, oy + cell * d0), res, a1 - c0, b1 - d0, cell)
        got["edge"][b0:b1, a0:a1] = edge[b0 - d0:, a0 - c0:]

    def _field(self, target, blockers=None, strict=False, ground=None):
        """_plain_field; on a level where lava spreads, the corridors that its waves come up on the way to this goal cost a lot: the
        way goes round them where it can (lava.wrong_way)."""
        got = self._plain_field(target, blockers, strict, None, ground)
        if getattr(self.level, "lava", None) is None:
            return got
        cost, box = None, (1e18, 1e18, -1e18, -1e18)
        for _ in range(3):
            more = wrong_way(self.level, self._level_with(got, box))
            if more is None or (cost is not None and not (more > cost).any()):
                break
            cost = more if cost is None else np.maximum(cost, more)
            got = self._plain_field(target, blockers, strict, cost, ground)
        return got

    def _plain_field(self, target, blockers=None, strict=False, cost=None, ground=None):
        """_field_with. A portal that sends back on the way to the finish may be the way to a meteor (Alpha Slide level 3: the second
        one; the start was cut off from it, 2026-12-24): then these portals are no walls. Not for the switches (strict), whose blocks cut
        the start off as a rule: every field was made twice, and the AI of Penguin level 11 waited 45 s longer in a game."""
        got = self._field_with(target, blockers, strict, cost, ground)
        back = getattr(self.level, "back_walls", None)
        if not strict and back is not None and len(back) and not self._finite_at(got, self._probes()[0]):
            more = self._field_with(target, blockers, strict, cost, ground, back=False)
            if self._finite_at(more, self._probes()[0]):
                return more
        return got

    def _field_with(self, target, blockers=None, strict=False, cost=None, ground=None, back=True):
        """Distances to the target. The monsters to bring down are still alive during these goals: their
        deadly disc is a wall (else the shortest path would go through it, to the throw zone
        on the other side, and the hero would circle in front of the monster)."""
        lv = self.level
        self._warm()
        guide, edge, near, links = ground or (self._guide, self._edge, self._room, self._links)
        codes = guide.copy()
        back = getattr(lv, "back_walls", None) if back else None
        if back is not None and len(back):
            # (the portals that send the hero back are walls here as on the course: level.back_portal_walls)
            from .level import walled_codes
            codes = walled_codes(codes, lv.raster_origin, lv.raster_res, back)
        ny, nx = codes.shape
        xs = lv.raster_origin[0] + lv.raster_res * np.arange(nx)
        ys = lv.raster_origin[1] + lv.raster_res * np.arange(ny)
        for _, bx, by, reach in (self.blockers if blockers is None else blockers):
            codes[np.hypot(xs[None, :] - bx, ys[:, None] - by) <= reach + 20.0] = CODE_KILL

        def roomy(cx, cy):
            """The target cells, those with some room around them if there are (a meteor is taken, a monster thrown at, from a
            point of the platform that is not at its edge: the hero approaches it keeping its distance from the deadly ground)."""
            m = target(cx, cy)
            ci = np.clip(np.round((cx - lv.raster_origin[0]) / lv.raster_res).astype(int), 0, codes.shape[1] - 1)
            cj = np.clip(np.round((cy - lv.raster_origin[1]) / lv.raster_res).astype(int), 0, codes.shape[0] - 1)
            free = m & ~near[cj, ci]
            return free if free.any() else m

        dear = getattr(lv, "spawn_cost", None)
        if cost is not None:
            spawn = dear
            dear = (lambda cx, cy: cost) if spawn is None else (lambda cx, cy: cost + spawn(cx, cy))

        def field(c):
            d, dr, _, _ = geodesic_field(c, lv.raster_origin, lv.raster_res, lv.end_region, cell=lv.grid_cell,
                                         target=roomy, links=links or None, penalty=edge,
                                         extra=dear)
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
        """Places that must stay connected to the goal as they are in the plain field: the start of the level, the meteors, and where
        the meteors are thrown from (Doodad Slide level 5: three meteors for one monster; the way back from it goes between four traps,
        closed at the widest margin: the AI knew no way back, 2026-12-24)."""
        if self._probe_list is None:
            r = self.level.start_rect
            self._probe_list = [(0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))] + [tuple(m) for m in self.meteors]
            if sum(self.hits.values()) > 1:
                self._probe_list += [xy for b in self.blockers for xy in self.zone_points(b[0])]
        return self._probe_list

    def _zones(self, bid):
        """The throw zone of a monster cut in pieces that do not touch: (label of each cell, 0: none; one point of each piece, on the
        roomiest ground there is)."""
        got = self._zone_cache.get(bid)
        if got is None:
            from .level import static_walls
            from .order import components
            self._warm()
            lv = self.level
            gx, gy = int(((lv.codes.shape[1] - 1) * lv.raster_res) // lv.grid_cell), int(((lv.codes.shape[0] - 1) * lv.raster_res) // lv.grid_cell)
            cx = lv.raster_origin[0] + lv.grid_cell * (np.arange(gx) + 0.5)
            cy = lv.raster_origin[1] + lv.grid_cell * (np.arange(gy) + 0.5)
            b = next(q for q in self.blockers if q[0] == bid)
            mask = np.broadcast_to(self._throw_cells(b[1], b[2], b[3] + 40.0, THROW_RANGE - THROW_MARGIN, bid)(cx[None, :], cy[:, None]), (gy, gx))
            ci = np.clip(np.round((cx - lv.raster_origin[0]) / lv.raster_res).astype(int), 0, lv.codes.shape[1] - 1)
            cj = np.clip(np.round((cy - lv.raster_origin[1]) / lv.raster_res).astype(int), 0, lv.codes.shape[0] - 1)
            mask = mask & (self._guide[cj[:, None], ci[None, :]] != CODE_KILL)
            tight = self._room[cj[:, None], ci[None, :]].copy()
            walls = static_walls(self._md.levels[self._level_index], self._md.monster_types(), self._md.hero_collision_size(), GOAL_WALL_MARGINS[0])
            for x, y, r in walls:
                tight |= np.hypot(cx[None, :] - x, cy[:, None] - y) <= r
            label, points = np.zeros((gy, gx), dtype=np.int32), []
            for q, (j, i) in enumerate(components(mask)):
                label[j, i] = q + 1
                far = np.hypot(cx[i] - cx[i].mean(), cy[j] - cy[j].mean()) + 1e6 * tight[j, i]
                k = int(np.argmin(far))
                points.append((float(cx[i[k]]), float(cy[j[k]])))
            got = self._zone_cache[bid] = (label, points)
        return got

    def zone_points(self, bid):
        return self._zones(bid)[1]

    def zone_cells(self, bid, q):
        """The target (see _field) made of one piece of a throw zone."""
        label = self._zones(bid)[0]
        return lambda cx, cy: label == q + 1

    def field_level(self, target, alive):
        """A goal field with these monsters alive, not kept (order.py)."""
        return self._level_with(self._field(target, self._alive_walls(alive)), (1e18, 1e18, -1e18, -1e18))

    def _finite_at(self, field, xy):
        return math.isfinite(self._level_with(field, (1e18, 1e18, -1e18, -1e18)).distance_to_end(float(xy[0]), float(xy[1])))

    def _level_with(self, field, end_region):
        lv = copy.copy(self.level)
        lv.dist, lv.path_dir = field
        lv.end_region = end_region
        # (the way to this goal goes through portals that send back from the finish: _plain_field, fast_planner.set_goal)
        back = getattr(lv, "back_walls", None)
        lv.through_back = back is not None and any(math.isfinite(lv.distance_to_end(float(b[0]), float(b[1]))) for b in back)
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

    def carry(self, team):
        """Which meteor each hero carries: the one that left the ground next to it. team: (hero, x, y, carries one) of the heroes alive
        on the level, this one included."""
        self.carriers = sum(1 for h in team if h[3])
        if not self.order:
            return
        ground = set(range(len(self.meteors))) if self.present is None else set(self.present)
        gone = (self._carry_seen if self._carry_seen is not None else ground) - ground
        self._carry_seen = ground
        self.carried = {n: k for n, k in self.carried.items() if any(h[0] == n and h[3] for h in team) and k not in ground}
        for n, x, y, has in team:
            if has and self.carried.get(n) is None:
                near = [(math.hypot(self.meteors[k][0] - x, self.meteors[k][1] - y), k) for k in gone if k not in self.carried.values()]
                self.carried[n] = min(near)[1] if near and min(near)[0] < 500.0 else None

    def order_now(self, alive, hero=None):
        """What order.py says now: (meteors to fetch, monsters to throw at for `hero`, meteors each monster still takes), None: nothing
        (the order does not matter, or the level can no longer be finished that way: what the AI did before)."""
        if not self.order or alive is None:
            return None
        there = frozenset(range(len(self.meteors))) if self.present is None else frozenset(self.present)
        if self.present_xy is not None and len(self.present_xy) != len(there):
            return None                 # (a meteor lies somewhere else)
        mine = self.carried.get(hero)
        key = (frozenset(alive), there, self.carriers, hero if hero in self.carried else None, mine)
        memo = self.__dict__.setdefault("_order_memo", {})
        if key not in memo:
            memo[key] = self._order_now(key[0], there, mine)
        return memo[key]

    def _order_now(self, alive, there, mine):
        ids = [b[0] for b in self.blockers]
        # (the meteors neither on the ground nor thrown: carried, or on their way back to their place: as few as can be)
        fit = [(len(ground), left, ground) for left, ground in self.order
               if there <= set(ground) and len(ground) - len(there) >= self.carriers and (mine is None or mine in ground)
               and frozenset(b for b, n in zip(ids, left) if n > 0) == alive]
        if not fit:
            return None
        least = min(q[0] for q in fit)
        fit = [q[1:] for q in fit if q[0] == least]
        fetch, throw, todo, seen = set(), set(), list(fit), set()
        while todo:                     # (these states, and those once the meteors carried are thrown)
            state = todo.pop()
            if state in seen or state not in self.order:
                continue
            seen.add(state)
            left, ground = state
            for k, good in self.order[state].items():
                if k in there:
                    fetch.add(k)
                    continue
                if mine is None or k == mine:
                    throw.update(good)
                for b in good:
                    q = ids.index(b)
                    todo.append((left[:q] + (left[q] - 1,) + left[q + 1:], tuple(m for m in ground if m != k)))
        return fetch, throw & alive, {b: max(left[q] for left, _ in fit) for q, b in enumerate(ids) if b in alive}

    MOVED_TOL, STOOD_TOL, STOOD_FOR = 4.0, 1.0, 0.3

    def place(self, bid, x, y, t):
        """Where monster `bid` stands at t (line B). One that survives a meteor goes about 95 units straight away from the thrower and
        stays there (measured in the logs of 23 and 24 December 2026): the goals follow it once it has stood within STOOD_TOL for
        STOOD_FOR s, MOVED_TOL from where they had it. The AI went on throwing from around its first place, out of range."""
        at = self._look.get(bid)
        if at is None or max(abs(x - at[0]), abs(y - at[1])) > self.STOOD_TOL or t < at[2]:
            self._look[bid] = at = (x, y, t if at is not None else t - self.STOOD_FOR)
        if t - at[2] < self.STOOD_FOR or bid in self.deliveries:
            return
        q = next((q for q, b in enumerate(self.home) if b[0] == bid), None)
        if q is None:
            return
        h, b = self.home[q], self.blockers[q]
        back = max(abs(x - h[1]), abs(y - h[2])) <= self.MOVED_TOL
        if (b == h) if back else max(abs(x - b[1]), abs(y - b[2])) <= self.MOVED_TOL:
            return
        # (new list, new entry: the fields being made in a thread keep those they began with)
        self.blockers = [((h if back else (bid, float(x), float(y), h[3])) if k == q else v) for k, v in enumerate(self.blockers)]
        self.moved = {v[0]: (v[0], int(round(v[1])), int(round(v[2]))) for v, w in zip(self.blockers, self.home) if v != w}

    def _alive_key(self, alive):
        """The monsters alive, and the places of those that have moved, for the key of a field."""
        ids = tuple(sorted(b[0] for b in self.blockers) if alive is None and self.moved else sorted(alive or ()))
        if alive is None and not self.moved:
            return None
        return ids + tuple(self.moved[b] for b in ids if b in self.moved)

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
        return not self.moved and (alive is None or len(alive) == len(self.blockers))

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
        now = self.order_now(alive)
        if now is not None:
            return [m for m in met if any(math.hypot(self.meteors[k][0] - m[0], self.meteors[k][1] - m[1]) <= self.PRESENT_TOL for k in now[0])]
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
        if not kept:
            return None
        if len(kept) < len(met):
            met, every = np.array(kept, dtype=np.float64).reshape(-1, 2), False
        if every and self._all_alive(alive):
            return self.levels[GOAL_METEOR]
        key = ("meteor", tuple(sorted((int(round(x / 8.0)), int(round(y / 8.0))) for x, y in met)),
               self._alive_key(alive))
        walls = self._alive_walls(alive)
        return self._dynamic(key, lambda: self._field(lambda cx, cy: np.min(
            [np.hypot(cx - x, cy - y) for x, y in met], axis=0) <= METEOR_REACH, walls),
            fallback=self.levels.get(GOAL_METEOR))

    def one_meteor_field(self, xy, alive=None):
        """Distance field to ONE meteor lying at `xy` (the one this AI was given). None: it is no longer on the ground."""
        met = self.present_meteors()
        if not len(met) or float(np.min(np.hypot(met[:, 0] - xy[0], met[:, 1] - xy[1]))) > self.PRESENT_TOL:
            return None
        x, y = float(xy[0]), float(xy[1])
        key = ("meteor1", int(round(x / 8.0)), int(round(y / 8.0)), self._alive_key(alive))
        walls = self._alive_walls(alive)
        return self._dynamic(key, lambda: self._field(lambda cx, cy: np.hypot(cx - x, cy - y) <= METEOR_REACH, walls))

    def good_throw_targets(self, alive, hero=None):
        """The monsters of `alive` whose meteor's place (live_spots: the meteor nearest to their throw zone) is worth
        going to (good_meteors, all of them until that is known)."""
        now = self.order_now(alive, hero)
        if now is not None and now[1]:
            return [b for b in alive if b in now[1]]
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
        key = ("spot", int(round(x / 8.0)), int(round(y / 8.0)), self._alive_key(alive))
        walls = self._alive_walls(alive)
        return self._dynamic(key, lambda: self._field(lambda cx, cy: np.hypot(cx - x, cy - y) <= METEOR_REACH, walls))

    def throw_level(self, bid, alive=None):
        """Distance field to the throw zone of blocker `bid`, the discs of the other blockers still alive being walls."""
        if self._all_alive(alive):
            return self.levels[(GOAL_THROW, bid)]
        b = next(b for b in self.blockers if b[0] == bid)
        lo, hi = b[3] + 40.0, THROW_RANGE - THROW_MARGIN
        walls = self._alive_walls(set(alive if alive is not None else [v[0] for v in self.blockers]) | {bid})
        if alive is None:
            alive = [v[0] for v in self.blockers]
        first, moved = self.levels.get((GOAL_THROW, bid)), bid in self.moved

        def make():
            got = self._field(self._throw_cells(b[1], b[2], lo, hi, bid), walls)
            if moved and first is not None:
                # (it went where no meteor's place leads within range of it any more, Slideme4 level 7: the hero waits where it was
                # thrown at from before, it wandered on the ice with its meteor until it died)
                now = self._level_with(got, (1e18, 1e18, -1e18, -1e18))
                if not any(self._reaches(now, float(m[0]), float(m[1])) for m in self.meteors):
                    return first.dist, first.path_dir
            return got
        return self._dynamic(("throw", bid, self._alive_key(alive)), make, fallback=first)

    SUB = ((0.0, 0.0), (10.0, 10.0), (-10.0, 10.0), (10.0, -10.0), (-10.0, -10.0), (14.0, 0.0), (-14.0, 0.0),
           (0.0, 14.0), (0.0, -14.0))

    def _throw_cells(self, bx, by, lo, hi, bid=None):
        """Cells of the throw zone of a monster at (bx, by): a cell counts if a point of it (SUB) is in range, on walking
        ground. Taken at the centres only, a zone thinner than a cell had no cell at all (The Slide Garden level 4:
        monster 372 is in range only from a strip some 20 units wide at the edge of its meteor's platform; the model
        thought it could not be shot, and its meteor of no use). The last steps to a point in range: standing_point."""
        if bid in self.deliveries:
            x0, y0, x1, y1 = self.deliveries[bid]
            return lambda cx, cy: (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)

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
        if bid in self.deliveries:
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

    def choose(self, has_meteor, alive_blockers, x, y, team_meteor=False, hero=None, flying=False):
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
        else:
            self._aim = None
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
            ok = self.good_throw_targets(alive_blockers, hero)
            now = self.order_now(alive_blockers, hero)
            reach = ok if now is not None and now[1] else [b for b in ok if math.isfinite(self.throw_level(b, alive_blockers).distance_to_end(x, y))]
            if reach:
                cands = reach
        best = min(cands, key=lambda b: self.throw_level(b, alive_blockers).distance_to_end(x, y))
        if has_meteor and not any(self._reaches(self.throw_level(b, alive_blockers), x, y) for b in alive_blockers):
            # no throw zone can be reached from here (a meteor picked up on the way, where no monster can be shot from:
            # The Slide Garden level 4, the AIs wandered with it until they died): the course of the level
            if flying and self._aim in alive_blockers:
                # (in the air, over ground that leads nowhere: the goal of the take-off stays. It became the finish for the time of
                # the jump, whose field may lead back to the ramp: Doodad Slide level 5, turned round in the air, 2026-12-25)
                return GOAL_THROW, self.throw_level(self._aim, alive_blockers)
            self._aim = None
            return GOAL_END, self.levels[GOAL_END]
        if has_meteor:
            self._aim = best
        if not has_meteor and not self._reaches(self.throw_level(best, alive_blockers), x, y) and self._reaches(self.levels[GOAL_END], x, y):
            # (no meteor to fetch, nowhere to wait near a monster from here, but a way to the finish: Slideme15 level 4, the AI alone
            # "waited for a teammate" 160 units from it, 2026-12-24)
            return GOAL_END, self.levels[GOAL_END]
        return (GOAL_THROW if has_meteor else GOAL_WAIT_THROW), self.throw_level(best, alive_blockers)
