"""A level ready for the simulation: effective terrain, monsters, start, finish, distances.

The heavy computations (terrain raster, distance field) are cached in data/<map>/; that folder is
emptied when the content of the map changes (mapdata.load_map).
"""
from __future__ import annotations

import math
import os
import warnings
import zlib
from dataclasses import dataclass

import numpy as np

from . import load_npz, savez_atomic
from .mapdata import KIND_NONE, KIND_SLIDE, KIND_WALK, MapData, load_map
from .pathmobs import is_path_monster, loops_of_level
from .portals import PortalMovers, harmless_ids, jump_pad_ids, jump_pads, portal_links, portal_pairs, portal_table, portals_version
from .physics import max_turn_per_period, SLIDE_PERIOD
from .relief import Relief, has_relief, jump_links, pad_links
from .slides import StaticSlides
from .terrain import CODE_KILL, CODE_NONE, TerrainQuery, build_effective_raster, geodesic_field, without_small_kill
from .triggers import LevelTriggers, portal_rows, region_links, watch_text


def walk_lookup(md) -> np.ndarray:
    """(256,) weights of the edge penalty by code (terrain.edge_penalty)."""
    from .terrain import EDGE_WEIGHT, EDGE_WEIGHT_ICE
    w = np.zeros(256)
    for ti, tt in enumerate(md.terrain_types):
        w[ti] = EDGE_WEIGHT if tt.kind == KIND_WALK else (EDGE_WEIGHT_ICE if tt.kind == KIND_SLIDE else 0.0)
    w[CODE_NONE] = EDGE_WEIGHT
    return w


RASTER_RES = 4.0
LEVEL_MARGIN = 800.0
# The island the AIs go to when the end the map declares is not where the level is won (rects: minX, minY, maxX, maxY).
# Impossible Slide 7: the declared end is the start of level 8; the level is won by the teleporter on the island at
# (1300, 15270), reached from the east. Level 10: the island where the end trigger lies (it restarts the game); the AI
# stops on touching it. Taken from a recorded run, 2026-11-10.
# From the author's runs of 2026-12-23: Rocky Road 2, the teleporter to the second half of the level is missing in the map: the last
# platform that can be reached. slideme14 10 and slideme15 10 have no finish in the data: the final platform (slideme14: the region of
# its script there, Region_001; slideme15: where it is reached, after the portal).
END_OVERRIDES = {
    ("Rocky_Road_M2_20261002--v2.3.1", 2): (-3760.0, 1616.0, -3640.0, 1984.0),
    ("slideme14_v1.1_M2_20261002--v2.3.1", 10): (10752.0, -16032.0, 10784.0, -15648.0),
    ("slideme15_v1.1_M2_20261002--v2.3.1", 10): (11640.0, -1240.0, 11960.0, -880.0),
    ("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 7): (1320.0, 15110.0, 1350.0, 15400.0),
    ("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 10): (-8810.0, 1444.0, -8690.0, 1480.0),
}
# Levels where reaching the end island must not trigger anything: the AIs wait there, even when the player is done.
HOLD_AT_END = {("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 7), ("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 10),
               ("Rocky_Road_M2_20261002--v2.3.1", 2), ("slideme14_v1.1_M2_20261002--v2.3.1", 10),
               ("slideme15_v1.1_M2_20261002--v2.3.1", 10)}
SPAWN_COST_VERSION = 2      # levels with spawners: the course pays for the band where their monsters appear
CACHE_VERSION = 20           # 20: false cracks in deadly strips closed (terrain.without_small_kill); 19: no deadly line on the ice side of a band of snow with tolerance (terrain.build_effective_raster); 18: the finish is touched only from where it is not across deadly ground (terrain.geodesic_field); 4: the course goes round the static monsters and closes the narrow gaps between them (static_walls)
WALL_MARGINS = (40.0, 25.0, 15.0, 10.0, 5.0, 0.0)   # hard walls: units added to the deadly disc, widest first
WALL_BAND = 40.0             # units added to the deadly radius of a static monster for the neighbourhood the course avoids
WALL_PENALTY = 1500.0        # cost of one grid cell inside it, in units of distance (a detour of a few thousand units is preferred)
GAP_HALF = 8.0               # ... where the room between the monsters is twice this (less room costs more, more room less)
WALL_MARGIN = 6.0
RELIEF_VERSION = 2           # 2: jumps from backward ice;  levels with relief (jumps) or without a finish: version of these computations as well
END_SIZE = 96.0              # level without a finish: square aimed at around the point furthest from the start


def region_of_rect(r) -> tuple:
    """A Warcraft region covers the 32 x 32 cells the rectangle touches. A rectangle of no thickness on the grid (the end
    of level 5 of Impossible Slide: minY = maxY = 6656) touches the cells on both sides of the line: widened by one cell
    each side, otherwise the finish was a line the hero practically never hit exactly (in the bench, the hero circled in
    front of it for ever)."""
    x0, y0 = math.floor(r["minX"] / 32) * 32, math.floor(r["minY"] / 32) * 32
    x1, y1 = math.ceil(r["maxX"] / 32) * 32, math.ceil(r["maxY"] / 32) * 32
    if x1 <= x0:
        x0, x1 = x0 - 32, x1 + 32
    if y1 <= y0:
        y0, y1 = y0 - 32, y1 + 32
    return (x0, y0, x1, y1)


@dataclass
class Level:
    map_name: str
    index: int
    codes: np.ndarray            # raster du terrain effectif (uint8)
    raster_origin: tuple
    raster_res: float
    code_kind: np.ndarray        # (256,) KIND_* per code; CODE_KILL -> -1
    code_slide_move: np.ndarray  # (256,) distance per slide step
    code_max_turn: np.ndarray    # (256,) max degrees per step
    code_inertia: np.ndarray
    code_walk_speed: np.ndarray
    dist: np.ndarray             # geodesic distance to the finish
    path_dir: np.ndarray         # direction du chemin (gy, gx, 2)
    grid_origin: tuple
    grid_cell: float
    start_rect: tuple            # (minX, minY, maxX, maxY)
    end_region: tuple
    bbox: tuple
    mon_a: np.ndarray
    mon_b: np.ndarray
    mon_speed: np.ndarray
    mon_reach: np.ndarray        # immolation radius of the monster (without the hero)
    hero_radius: float
    path_length: float           # distance from the start to the finish
    _starts: np.ndarray = None   # (n, 3) x, y, angle of the path: random starts on the ice (on demand)

    @property
    def start_samples(self) -> np.ndarray:
        """Starts in the middle of the level (benches, tests). Computed on demand: 0.8 s per level, which the
        companion paid for every level when loading it, without ever using them."""
        if self._starts is None:
            self._starts = _start_samples(self)
        return self._starts

    # -- requetes rapides (scalaires) --
    def code_at(self, x: float, y: float) -> int:
        i = int((x - self.raster_origin[0]) / self.raster_res + 0.5)
        j = int((y - self.raster_origin[1]) / self.raster_res + 0.5)
        if 0 <= i < self.codes.shape[1] and 0 <= j < self.codes.shape[0] and x >= self.raster_origin[0] and y >= self.raster_origin[1]:
            return int(self.codes[j, i])
        return CODE_KILL

    def _grid_index(self, x: float, y: float):
        i = int(math.floor((x - self.grid_origin[0]) / self.grid_cell))
        j = int(math.floor((y - self.grid_origin[1]) / self.grid_cell))
        return j, i

    def distance_to_end(self, x: float, y: float) -> float:
        """Distance geodesique interpolee ; inf hors du chemin."""
        gx = (x - self.grid_origin[0]) / self.grid_cell - 0.5
        gy = (y - self.grid_origin[1]) / self.grid_cell - 0.5
        i0, j0 = int(math.floor(gx)), int(math.floor(gy))
        fx, fy = gx - i0, gy - j0
        h, w = self.dist.shape
        vals, weights = [], []
        for dj, di, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            j, i = j0 + dj, i0 + di
            if 0 <= j < h and 0 <= i < w and math.isfinite(self.dist[j, i]):
                vals.append(self.dist[j, i])
                weights.append(wgt)
        if not vals:
            return math.inf
        total = sum(weights)
        if total < 1e-6:
            return min(vals)
        return sum(v * w for v, w in zip(vals, weights)) / total

    def path_direction(self, x: float, y: float):
        j, i = self._grid_index(x, y)
        h, w = self.dist.shape
        if 0 <= j < h and 0 <= i < w:
            return float(self.path_dir[j, i, 0]), float(self.path_dir[j, i, 1])
        return 0.0, 0.0

    def in_end(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.end_region
        return x0 <= x <= x1 and y0 <= y <= y1


SYNTHETIC_ID = 50_000_000     # ids of the game stay below 2^18; the monsters of the older data format have none


def monster_id(m: dict, index: int) -> int:
    """Identifier of a monster of the level data: its own, or (older maps, e.g. Fullskill Renewal and Continental Slide)
    a made-up one that no game id can equal. The companion then pairs the ids of the game with the monsters by position
    (live.MonsterTracker)."""
    return int(m["id"]) if "id" in m else SYNTHETIC_ID + index


def ids_known(level_json: dict) -> bool:
    return all("id" in m for m in level_json["monsters"])


def static_walls(level_json: dict, monster_types: dict, hero_radius: float, margin: float = WALL_MARGIN,
                 skip=()) -> np.ndarray:
    """(n, 3) x, y, radius of the monsters that never move and are not to be killed: where a hero cannot pass. The
    shortest path used to go straight through them (Murloc Slide v6.0 level 7: a column of nine bushes, 96 apart with
    a deadly radius of 80, across the way the AIs took; the player goes round it). Clickable monsters are left out
    (the meteor goals handle them: they are walls until they are dead), and so are the ends of portals and switches."""
    harmless = harmless_ids(level_json)
    out = []
    for index, m in enumerate(level_json["monsters"]):
        if is_path_monster(m) or m.get("_wander") or monster_id(m, index) in harmless or monster_id(m, index) in skip:
            continue
        mt = monster_types.get(m.get("monsterTypeLabel"))
        if mt is None or to_bring_down(m, mt):
            continue
        cls = m["monsterClassName"]
        if cls in ("MonsterNoMove", "Caster"):
            p = (m["x"], m["y"])
        elif cls == "MonsterMultiplePatrols" and len(m.get("xArr") or []) == 1:
            p = (m["xArr"][0], m["yArr"][0])
        elif cls == "MonsterSimplePatrol" and (m["x1"], m["y1"]) == (m["x2"], m["y2"]):
            p = (m["x1"], m["y1"])
        else:
            continue
        r = float(mt.get("immolationRadius", 0)) + hero_radius + margin
        if r > hero_radius + margin:
            out.append((float(p[0]), float(p[1]), r))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def walled_codes(codes: np.ndarray, origin, res: float, walls: np.ndarray) -> np.ndarray:
    """Copy of the terrain codes with the disc of each wall made deadly."""
    if not len(walls):
        return codes
    out = codes.copy()
    for x, y, r in walls:
        i0, i1 = int((x - r - origin[0]) / res), int((x + r - origin[0]) / res) + 2
        j0, j1 = int((y - r - origin[1]) / res), int((y + r - origin[1]) / res) + 2
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, out.shape[1]), min(j1, out.shape[0])
        if i0 >= i1 or j0 >= j1:
            continue
        xs = origin[0] + res * np.arange(i0, i1)
        ys = origin[1] + res * np.arange(j0, j1)
        out[j0:j1, i0:i1][np.hypot(xs[None, :] - x, ys[:, None] - y) <= r] = CODE_KILL
    return out


def _monsters(level_json: dict, monster_types: dict):
    a, b, speed, reach, ids, unsupported = [], [], [], [], [], {}
    harmless = harmless_ids(level_json)     # portal ends, switch triggers: they do not kill (portals.py)
    for index, m in enumerate(level_json["monsters"]):
        if is_path_monster(m):          # polylines: followed by pathmobs.PathTracker, not by two-point patrols
            continue
        if m.get("_wander") or m["monsterClassName"] == "MonsterTeleport":       # (mobs.py)
            continue
        if monster_id(m, index) in harmless:
            continue
        mt = monster_types.get(m.get("monsterTypeLabel"))
        if mt is None:
            unsupported["type " + str(m.get("monsterTypeLabel"))] = unsupported.get("type", 0) + 1
            continue
        if float(mt.get("immolationRadius", 0) or 0) <= 0.0 and not to_bring_down(m, mt):
            # MEC (ContactCheck.registerMonsterInChunks): a monster without immolation is "untouchable", no contact to
            # find. Alpha Slide's markers of the mortars' targets stand in the middle of the corridor of rocks of level 2:
            # counted as deadly (the hero's radius), they closed it, and two AIs of three went round its mouth for minutes
            continue
        cls = m["monsterClassName"]
        if cls == "MonsterSimplePatrol":
            p1, p2 = (m["x1"], m["y1"]), (m["x2"], m["y2"])
        elif cls == "MonsterMultiplePatrols" and not m.get("xArr"):
            continue                    # patrol without a point: the monster does not exist
        elif cls == "MonsterMultiplePatrols" and len(m["xArr"]) == 1:
            p1 = p2 = (m["xArr"][0], m["yArr"][0])      # un seul point : immobile
        elif cls == "MonsterMultiplePatrols" and m.get("mode") == "string":
            # Long patrol cut by the game into aligned points: back and forth from the first to the last.
            p1, p2 = (m["xArr"][0], m["yArr"][0]), (m["xArr"][-1], m["yArr"][-1])
        elif cls in ("MonsterNoMove", "Caster"):
            p1 = p2 = (m["x"], m["y"])
        else:
            unsupported[cls] = unsupported.get(cls, 0) + 1
            continue
        a.append(p1)
        b.append(p2)
        speed.append(float(mt["speed"]))
        reach.append(float(mt.get("immolationRadius", 0)))
        ids.append(monster_id(m, index))
    for key in ("monsterSpawns", "meteors", "circleMobs", "clearMobs", "keyAndDoors"):
        if level_json.get(key):
            unsupported[key] = len(level_json[key])
    return (np.array(a, dtype=np.float64).reshape(-1, 2), np.array(b, dtype=np.float64).reshape(-1, 2),
            np.array(speed), np.array(reach), np.array(ids, dtype=np.int64), unsupported)


# a portal whose landing is this much further from the finish (course) than its trigger sends back: the furbolgs of Penguin
# Slide 11 send several thousand units back; at 300, a teleporter of Zergling Slide (levels 6 and 14) at the end of a corridor
# (738 back, as measured across a thin strip of deadly ground; it is the way on) was a wall, and the levels never finished
BACK_PORTAL_GAIN = 1500.0
BACK_PORTAL_GAIN_HUB = 300.0  # ... or this much, when the landing is that of BACK_HUB portals or more (a "start of the letter")
BACK_HUB = 3


def back_portal_walls(level_json: dict, md: MapData, dist_at) -> np.ndarray:
    """(n, 3) x, y, radius of the monsters of portals that send the hero BACK (their landing is further from the finish,
    along the course, than they are): the "to the start of the letter" furbolgs of Penguin Slide level 11, the many
    monsters of level 10 that send to its start. The course went straight through them (a portal is no wall), and the
    AIs threw themselves at them again and again, sent back each time (2026-11-26). They are walls of the course and of
    the goals' fields. The blocks of a switch are not (switches.py: walls while the switch is off, open while it is on).
    dist_at(x, y): distance to the finish of the course without them."""
    from .portals import _effective, _position
    mt = md.monster_types()
    hero = md.hero_collision_size()
    blocks = {int(b) for c in level_json.get("clearMobs") or [] for b in c.get("blockMobsIds") or []}
    eff = _effective(level_json, mt)
    senders = {}                    # landing -> how many portals send there ("the start of the letter": several)
    for m, d, _ in eff:
        pb = _position(d)
        if pb:
            key = (int(round(pb[0])), int(round(pb[1])))
            senders[key] = senders.get(key, 0) + 1
    out = []
    for m, d, _ in eff:
        if int(m.get("id", -1)) in blocks:
            continue
        pa, pb = _position(m), _position(d)
        if not (pa and pb):
            continue
        r = float((mt.get(m.get("monsterTypeLabel")) or {}).get("immolationRadius", 0) or 0) + hero
        # the trigger's own place may be off the course (a monster in the middle of the grass): its neighbourhood
        da = min([dist_at(pa[0] + r * math.cos(a), pa[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
                 + [dist_at(pa[0], pa[1])])
        db = dist_at(pb[0], pb[1])
        hub = senders.get((int(round(pb[0])), int(round(pb[1]))), 0) >= BACK_HUB
        gain = BACK_PORTAL_GAIN_HUB if hub else BACK_PORTAL_GAIN
        if math.isfinite(da) and (not math.isfinite(db) or db > da + gain):
            out.append((float(pa[0]), float(pa[1]), r + WALL_MARGIN))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def _grid_sampler(field):
    d, _, org, c = field
    gy, gx = d.shape

    def at(x, y):
        i, j = int((x - org[0]) // c), int((y - org[1]) // c)
        return float(d[j, i]) if 0 <= j < gy and 0 <= i < gx else math.inf
    return at


def _spawn_extra(lv, md):
    """The cost of the band where the monsters of the level's spawners appear (spawners.spawn_cost), or None."""
    from .spawners import level_spawners, spawn_cost
    return spawn_cost(level_spawners(lv, md.monster_types(), md.hero_collision_size()))


def _course(codes, r_origin, r_res, end_found, links, lv, md, sx, sy, index, start_rect, back_out=None):
    """(back_out: a list given receives the walls of the portals that send back, back_portal_walls)"""
    hero = md.hero_collision_size()
    codes = without_small_kill(codes, r_res)
    walk = walk_lookup(md)
    if lv.get("portalMobs"):
        first = geodesic_field(codes, r_origin, r_res, end_found, links=links, walk=walk, extra=_spawn_extra(lv, md))
        back = back_portal_walls(lv, md, _grid_sampler(first))
        if len(back):
            walled = walled_codes(codes, r_origin, r_res, back)
            d_, _, org_, c_ = geodesic_field(walled, r_origin, r_res, end_found, links=links, walk=walk,
                                             extra=_spawn_extra(lv, md))
            gi, gj = int((sx - org_[0]) // c_), int((sy - org_[1]) // c_)
            if 0 <= gj < d_.shape[0] and 0 <= gi < d_.shape[1] and math.isfinite(d_[gj, gi]):
                codes = walled                     # (kept only if the start still reaches the finish)
                if back_out is not None:
                    back_out.extend(back.tolist())
    return _course_inner(codes, r_origin, r_res, end_found, links, lv, md, sx, sy, index, start_rect)


def _narrowness(codes, r_origin, r_res, discs, cx, cy, cell):
    """Factor on WALL_PENALTY of the cells of centres (cx, cy): GAP_HALF / (half the room there is at the best point of the
    cell, between the deadly discs (x, y, r) and the deadly ground), 8 at most, where nothing passes. At the same price
    everywhere, the course crossed a row of monsters anywhere, even where a gap of 27 units stood beside gaps of 4 to 14
    and the AI turned round in front of the wrong ones (2026-12-23)."""
    out = np.empty(len(cx))
    sub = (np.arange(8) + 0.5) / 8.0 * cell - cell / 2.0
    ox, oy = [v.ravel() for v in np.meshgrid(sub, sub)]
    a = np.arange(16) * math.pi / 8.0
    rings = (4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0)

    def deadly(x, y):
        gi = np.clip(((x - r_origin[0]) // r_res).astype(np.int64), 0, codes.shape[1] - 1)
        gj = np.clip(((y - r_origin[1]) // r_res).astype(np.int64), 0, codes.shape[0] - 1)
        return codes[gj, gi] == CODE_KILL

    for s in range(0, len(cx), 256):
        x, y = cx[s:s + 256, None] + ox, cy[s:s + 256, None] + oy
        near = discs[(discs[:, 0] + discs[:, 2] > x.min() - WALL_BAND) & (discs[:, 0] - discs[:, 2] < x.max() + WALL_BAND)
                     & (discs[:, 1] + discs[:, 2] > y.min() - WALL_BAND) & (discs[:, 1] - discs[:, 2] < y.max() + WALL_BAND)]
        room = np.full(x.shape, WALL_BAND)
        for dx, dy, r in near:
            room = np.minimum(room, np.hypot(x - dx, y - dy) - r)
        for d in reversed(rings):
            hit = deadly(x[..., None] + d * np.cos(a), y[..., None] + d * np.sin(a)).any(axis=-1)
            room = np.where(hit, np.minimum(room, d), room)
        room = np.where(deadly(x, y), 0.0, room)
        out[s:s + 256] = np.minimum(GAP_HALF / np.maximum(room.max(axis=1), 1.0), 8.0)
    return out


def _course_inner(codes, r_origin, r_res, end_found, links, lv, md, sx, sy, index, start_rect):
    """Distance field to the finish that goes round the static monsters instead of squeezing between them.
    A course that hugs the deadly discs cannot be followed with 16 directions and the turning inertia, and some gaps are
    not made to be crossed (Murloc Slide v6.0 level 8: a diagonal gate of bushes with a gap of 35 units; the way is the
    long detour). The neighbourhood of a static monster (its deadly disc and WALL_BAND units more) is not a wall but
    costs WALL_PENALTY per cell of the grid: the course takes any detour there is rather than cross it, and crosses it
    only where there is no other way (a gap narrower than the grid, which the player and the planner do get through:
    hard walls cut Murloc v6 level 8 in two)."""
    hero = md.hero_collision_size()
    codes = without_small_kill(codes, r_res)        # (the tips of tile diagonals that poke out are not walls of the course)
    walk = walk_lookup(md)
    sx_ = _spawn_extra(lv, md)
    plain = geodesic_field(codes, r_origin, r_res, end_found, links=links, walk=walk, extra=sx_)
    # First choice: the static monsters are WALLS (deadly disc + the widest margin of WALL_MARGINS that keeps the start
    # connected to the finish). Murloc v6.0 level 8: two columns of bushes close a corridor (the way is the long detour to
    # the east, as the player went); with the right terrain a margin of 10 units closes it and the level stays connected.
    for margin in WALL_MARGINS:
        walls = static_walls(lv, md.monster_types(), hero, margin)
        if not len(walls):
            return plain
        out = geodesic_field(walled_codes(codes, r_origin, r_res, walls), r_origin, r_res, end_found, links=links, walk=walk,
                             extra=sx_)
        d_, _, org_, c_ = out
        gi, gj = int((sx - org_[0]) // c_), int((sy - org_[1]) // c_)
        if 0 <= gj < d_.shape[0] and 0 <= gi < d_.shape[1] and math.isfinite(d_[gj, gi]):
            return out
    # Last resort (no margin keeps the level connected: a gap narrower than the distance grid that the player does get
    # through): the neighbourhood of a static monster is not a wall but costs WALL_PENALTY per grid cell.
    walls = static_walls(lv, md.monster_types(), hero, WALL_BAND)
    if not len(walls):
        return plain
    d0, _, org, c = plain
    gy, gx = d0.shape
    cx = org[0] + c * (np.arange(gx) + 0.5)
    cy = org[1] + c * (np.arange(gy) + 0.5)
    pen = np.zeros((gy, gx))
    for x, y, r in walls:
        i0, i1 = max(int((x - r - org[0]) // c), 0), min(int((x + r - org[0]) // c) + 2, gx)
        j0, j1 = max(int((y - r - org[1]) // c), 0), min(int((y + r - org[1]) // c) + 2, gy)
        if i0 < i1 and j0 < j1:
            hit = np.hypot(cx[None, i0:i1] - x, cy[j0:j1, None] - y) <= r
            pen[j0:j1, i0:i1][hit] = WALL_PENALTY
    j, i = np.nonzero(pen)
    pen[j, i] *= _narrowness(codes, r_origin, r_res, walls - np.array([0.0, 0.0, WALL_BAND]), cx[i], cy[j], c)
    return geodesic_field(codes, r_origin, r_res, end_found, links=links, penalty=pen, walk=walk, extra=sx_)


def to_bring_down(m: dict, mt: dict) -> bool:
    """A monster a meteor brings down: thrown at it (MEC's clickable types), or carried to a region (killers.deliveries)."""
    return bool(mt.get("isClickable") or m.get("_delivery"))


def meteors_in_play(level_json: dict, monster_types: dict):
    """(n, 2) meteors the hero must be able to reach: the level has a monster that meteors bring down, and the meteor lies
    in the level's visible area (any meteor, if the level gives none). The box of the level was made of the start, the
    finish and the monsters only: on level 7 of Project Standy the meteors lie 5000 units south of that, down a field of
    spawners, and the AI waited at the start for the whole game. Meteors of a level without such a monster, far from
    it, are leftovers of the map (Northrend Slide level 3, Impossible Slide Vtest level 0) and stay out."""
    met = [(float(m["x"]), float(m["y"])) for m in level_json.get("meteors") or []]
    if not met or not any(m.get("monsterClassName") == "MonsterNoMove"
                          and to_bring_down(m, monster_types.get(m.get("monsterTypeLabel"), {}))
                          for m in level_json.get("monsters") or []):
        return np.zeros((0, 2))
    vis = level_json.get("visibilities") or []
    if vis:
        met = [(x, y) for x, y in met if any(min(v["x1"], v["x2"]) <= x <= max(v["x1"], v["x2"])
                                             and min(v["y1"], v["y2"]) <= y <= max(v["y1"], v["y2"]) for v in vis)]
    return np.array(met, dtype=np.float64).reshape(-1, 2)


def build_level(md: MapData, index: int, cache_dir: str | None = None) -> Level:
    lv = md.levels[index]
    mon_a, mon_b, mon_speed, mon_reach, mon_ids, unsupported = _monsters(lv, md.monster_types())
    if unsupported:
        warnings.warn("level %d: elements not simulated: %s" % (index, unsupported))
    s, e = lv.get("start"), lv.get("end")
    if s is None:
        # A level with no start (the first level of Fullskill Renewal: the hero is put where the map script says, not
        # in a rectangle): the end rectangle stands in, the planner only needs a place to measure the course from.
        s = e or {"minX": 0, "minY": 0, "maxX": 128, "maxY": 128}
    start_rect = (s["minX"], s["minY"], s["maxX"], s["maxY"])
    end_region = END_OVERRIDES.get((md.name, index)) or (region_of_rect(e) if e else None)
    victory = [t for t in md.scripted if t["victory"]]
    if end_region is None and len(victory) == 1:
        # no finish in MEC's data, a trigger of the map's own script wins the game: that is the finish (scripted.py)
        v = victory[0]["rect"]
        end_region = region_of_rect({"minX": v[0], "minY": v[1], "maxX": v[2], "maxY": v[3]})
    corners = [[start_rect[0], start_rect[1]], [start_rect[2], start_rect[3]]]
    if end_region is not None:
        corners += [[end_region[0], end_region[1]], [end_region[2], end_region[3]]]
    loops = loops_of_level(lv, md.monster_types(), md.hero_collision_size())
    pts = np.concatenate([mon_a, mon_b, corners] + [lp.v for lp in loops])
    slides = StaticSlides.from_level_json(lv)         # lanes that carry the hero (staticSlides)
    if slides is not None:
        pts = np.concatenate([pts, slides.points()])
    if end_region is None:              # no finish: the whole visible area of the level
        for v in lv.get("visibilities") or []:
            pts = np.concatenate([pts, [[v["x1"], v["y1"]], [v["x2"], v["y2"]]]])
    met = meteors_in_play(lv, md.monster_types())
    if len(met):
        pts = np.concatenate([pts, met])
    lo, hi = _box_of(pts)
    bbox = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    relief = Relief(md)
    jumps = has_relief(relief, bbox)
    portals = portal_pairs(lv, md.monster_types())
    repainted = index in md.hidden                       # a level that has its own terrain (slide_ai/hidden.py)
    # triggers of the map's script that repaint some tiles when a hero enters a region of this level (scripted.py): the level
    # is computed on the terrain AFTER them (the course goes through what they open); scripted_patches puts the tiles back
    # until a hero has entered the region
    # (those that triggers.py knows are left to it: it has also run what comes later, "back after 15 s", and the circles that count)
    known = {tuple(v) for g in (md.triggers or {}).get("paints") or [] for v in g["vertices"]}
    from .scripted import painted_vertices
    paint_trigs = [t for t in md.scripted if t["paints"]
                   and not any(v in known for p in t["paints"] for v in painted_vertices(p, md.origin, md.tex.shape))
                   and bbox[0] <= 0.5 * (t["rect"][0] + t["rect"][2]) <= bbox[2]
                   and bbox[1] <= 0.5 * (t["rect"][1] + t["rect"][3]) <= bbox[3]]
    md_level = md.for_level(index)
    if paint_trigs:
        from .scripted import painted_tex
        import dataclasses
        tex = painted_tex(md_level.tex, md.origin, md.ground_tiles, [p for t in paint_trigs for p in t["paints"]])
        if tex is None:
            paint_trigs = []
        else:
            md_level = dataclasses.replace(md_level, tex=tex, hidden={})
    # ... and all the others (triggers.py): regions that teleport or kill, gates that circles open, ground on a timer
    md_plain = md_level

    def own_triggers(box):
        """(the triggers of the map that concern this box, the map with every way they open open)"""
        t = LevelTriggers(md, box, end_region)
        tex_ = t.course_tex(md_plain.tex)
        if tex_ is md_plain.tex:
            return t, md_plain
        import dataclasses
        return t, dataclasses.replace(md_plain, tex=tex_, hidden={})

    trig, md_level = own_triggers(bbox)
    import json as _json
    import zlib as _zlib

    def signature(t):
        if not (paint_trigs or victory or t):
            return 0
        return _zlib.crc32(_json.dumps([paint_trigs, victory if end_region is not None else []] + t.signature()).encode())
    scripted_sig = signature(trig)
    # (jump pads are no longer walls of the course since 2026-11-18: the levels with some are computed again)
    has_pads = any(m.get("jumpPad") for m in lv.get("monsters") or [])
    # (lanes at an angle: entries and exits along their segment since 2026-11-26, slides._diagonal_boxes)
    diag = any(float(sd.get("angle", 0)) % 90 != 0 for sd in lv.get("staticSlides") or [])
    # (the course keeps a little away from where spawned monsters appear since 2026-11-27: spawners.spawn_cost)
    has_spawn = bool(lv.get("monsterSpawns"))
    extra = jumps or end_region is None or slides is not None or bool(portals) or repainted or bool(scripted_sig)

    cache_file = None
    if cache_dir:
        os.makedirs(os.path.join(cache_dir, md.name), exist_ok=True)
        cache_file = os.path.join(cache_dir, md.name, "level_%02d.npz" % index)
    codes = None
    usual = bbox
    pads_used = wide = False            # (the flights of the jump pads are links; a larger box: only when there is no other way)
    if cache_file and os.path.exists(cache_file):
        c = load_npz(cache_file)
        if c is not None and "wide" in c.files and [float(v) for v in c["wide"]] == list(bbox):
            # (no way inside the usual box: computed on a larger one)
            bbox = tuple(float(v) for v in c["box"])
            trig, md_level = own_triggers(bbox)
            scripted_sig, wide = signature(trig), True
        if c is not None and int(c["version"]) == CACHE_VERSION and (not repainted or "repainted" in c.files) \
                and (not has_pads or "pads" in c.files) and (not diag or "diag" in c.files)                 and (not has_spawn or ("spawn" in c.files and int(c["spawn"]) == SPAWN_COST_VERSION)) and (not extra or ("relief" in c.files
                                                                   and int(c["relief"]) == RELIEF_VERSION)) \
                and (not scripted_sig or ("scripted" in c.files and int(c["scripted"]) == scripted_sig)) \
                and tuple(float(v) for v in c["r_origin"]) == (bbox[0], bbox[1]) \
                and (not portals or ("portals" in c.files and int(c["portals"]) == portals_version(lv, md.monster_types()))):
            # (the box grew: meteors_in_play; the portals: where each monster really sends the hero, portals._effective)
            codes, r_origin, r_res = c["codes"], tuple(c["r_origin"]), float(c["r_res"])
            dist, path_dir, g_origin, g_cell = c["dist"], c["path_dir"], tuple(c["g_origin"]), float(c["g_cell"])
            back = c["back"].tolist() if "back" in c.files else []
            pads_used = "pads_used" in c.files
            if end_region is None:
                end_region = tuple(float(v) for v in c["end_region"])
            elif (int(c["way"]) if "way" in c.files else 0) != WAY_VERSION and not _reached(dist, g_origin, g_cell, start_rect):
                codes = None                         # (no way when it was computed: other ones are looked for since)
        if codes is None and wide:
            bbox, wide = usual, False
            trig, md_level = own_triggers(bbox)
            scripted_sig = signature(trig)
    if codes is None:
        sx, sy = (start_rect[0] + start_rect[2]) / 2, (start_rect[1] + start_rect[3]) / 2
        jump_rows = jump_pads(lv, md.monster_types(), md.hero_collision_size())

        def compute(box, trig, md_level, with_pads):
            """Raster and course in this box: (codes, origin, res, finish, walls of the portals that send back, distances, directions,
            origin and cell of their grid, does the start reach the finish)"""
            codes, r_origin, r_res = build_effective_raster(TerrainQuery(md_level), box, RASTER_RES)
            for r in trig.static_kills():
                i0, j0 = max(int(math.ceil((r[0] - r_origin[0]) / r_res)), 0), max(int(math.ceil((r[1] - r_origin[1]) / r_res)), 0)
                i1, j1 = int(math.ceil((r[2] - r_origin[0]) / r_res)), int(math.ceil((r[3] - r_origin[1]) / r_res))
                codes[j0:max(j1, 0), i0:max(i1, 0)] = CODE_KILL
            links = level_jump_links(md, codes, r_origin, r_res, relief) if jumps else []
            gy_, gx_ = int(((codes.shape[0] - 1) * r_res) // 32.0), int(((codes.shape[1] - 1) * r_res) // 32.0)
            if slides is not None:                   # a lane is a straight link from its entry to its exit
                links = list(links) + slides.links(r_origin, 32.0, gx_, gy_, _deadly_at(codes, r_origin, r_res), trig.ways())
            if portals:                              # a portal links the cells around one end to the other end
                links = list(links) + portal_links(portals, r_origin, 32.0, gx_, gy_)
            if trig.teleports:                       # ... and so does a region that teleports
                links = list(links) + region_links(trig.ways(), r_origin, 32.0, gx_, gy_)
            if with_pads:
                links = list(links) + _pad_links(md, codes, r_origin, r_res, relief, jump_rows)
            end_found = end_region if end_region is not None else _farthest_region(codes, r_origin, r_res, start_rect, links)
            back = []
            dist, path_dir, g_origin, g_cell = _course(codes, r_origin, r_res, end_found, links, lv, md, sx, sy, index, start_rect, back_out=back)
            return codes, r_origin, r_res, end_found, back, dist, path_dir, g_origin, g_cell, _reached(dist, g_origin, g_cell, start_rect)

        got = compute(bbox, trig, md_level, False)
        if not got[-1] and end_region is not None and len(jump_rows):
            more_ = compute(bbox, trig, md_level, True)              # (a gap the hero flies over from a jump pad)
            if more_[-1]:
                got, pads_used = more_, True
        if not got[-1] and end_region is not None:
            # (Widening the box 2x / 4x whatever the map did not connect level 7 of Impossible Slide: 11 minutes for nothing. The way is
            # looked for first on the whole map, coarsely: the box then holds that way, wherever it goes)
            way = _way_on_the_map(md, md_plain, lv, start_rect, end_region, slides, portals, jump_rows, relief, own_triggers)
            if way is not None:
                lo, hi = _box_of(np.concatenate([pts, way]))
                big = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
                trig_, md_ = own_triggers(big)
                more_ = compute(big, trig_, md_, bool(len(jump_rows)))
                if more_[-1]:
                    got, pads_used, wide, bbox, trig, md_level, scripted_sig = more_, bool(len(jump_rows)), True, big, trig_, md_, signature(trig_)
        codes, r_origin, r_res, end_found, back, dist, path_dir, g_origin, g_cell, _ = got
        end_region = end_found
        if cache_file:
            more = {"relief": RELIEF_VERSION, "end_region": np.array(end_region)} if extra else {}
            if repainted:
                more["repainted"] = 1
            if scripted_sig:
                more["scripted"] = scripted_sig
            more["way"] = WAY_VERSION
            if pads_used:
                more["pads_used"] = 1
            if wide:
                more["wide"], more["box"] = np.array(usual), np.array(bbox)
                more.setdefault("relief", RELIEF_VERSION)
                more.setdefault("end_region", np.array(end_region))
            if portals:
                more["back"] = np.array(back, dtype=np.float64).reshape(-1, 3)
            if has_pads:
                more["pads"] = 1
            if has_spawn:
                more["spawn"] = SPAWN_COST_VERSION
            if diag:
                more["diag"] = 1
            if portals:
                more["portals"] = portals_version(lv, md.monster_types())
            savez_atomic(cache_file, version=CACHE_VERSION, codes=codes, r_origin=np.array(r_origin),
                                r_res=r_res, dist=dist, path_dir=path_dir, g_origin=np.array(g_origin), g_cell=g_cell,
                                **more)

    bbox = (float(r_origin[0]), float(r_origin[1]), float(r_origin[0] + codes.shape[1] * r_res),
            float(r_origin[1] + codes.shape[0] * r_res))        # (the box actually rasterised, possibly widened)

    n_types = len(md.terrain_types)
    code_kind = np.full(256, KIND_WALK, dtype=np.int16)
    code_slide_move = np.zeros(256)
    code_max_turn = np.zeros(256)
    code_inertia = np.ones(256)
    code_walk_speed = np.full(256, 522.0)
    for ti, tt in enumerate(md.terrain_types[:n_types]):
        code_kind[ti] = tt.kind if tt.kind in (KIND_SLIDE, KIND_WALK) else KIND_NONE
        code_slide_move[ti] = tt.slide_speed * SLIDE_PERIOD
        code_max_turn[ti] = max_turn_per_period(tt.rotation_speed) if tt.can_turn else 0.0
        code_inertia[ti] = tt.slide_inertia
        if tt.kind == KIND_WALK:
            code_walk_speed[ti] = tt.walk_speed
    code_kind[CODE_NONE] = KIND_NONE
    code_kind[CODE_KILL] = -1

    level = Level(md.name, index, codes, r_origin, r_res, code_kind, code_slide_move, code_max_turn,
                  code_inertia, code_walk_speed, dist, path_dir, g_origin, g_cell, start_rect, end_region,
                  bbox, mon_a, mon_b, mon_speed, mon_reach, md.hero_collision_size(), 0.0)
    sx, sy = (start_rect[0] + start_rect[2]) / 2, (start_rect[1] + start_rect[3]) / 2
    level.repainted = repainted
    level.mon_ids = mon_ids
    level.ids_known = ids_known(lv)
    level.path_loops = loops                      # monsters on polylines (pathmobs.py)
    segs = [(lp.v, np.roll(lp.v, -1, axis=0)) for lp in loops]
    level.haz_a = np.concatenate([mon_a] + [a for a, _ in segs]) if segs else mon_a
    level.haz_b = np.concatenate([mon_b] + [b for _, b in segs]) if segs else mon_b
    level.haz_reach = np.concatenate([mon_reach] + [np.full(len(a), lp.reach - md.hero_collision_size())
                                                    for (a, _), lp in zip(segs, loops)]) if segs else mon_reach
    level.path_length = level.distance_to_end(sx, sy)
    if not math.isfinite(level.path_length):
        warnings.warn("level %d: no path found from the start to the finish" % index)
    # jump pads (portals.jump_pads): touching one makes the hero fly over the monsters (Troll Slide's line of trolls): the
    # flight of relief.py is then simulated even on flat ground
    level.jump_pads = jump_pads(lv, md.monster_types(), md.hero_collision_size())
    level.jump_pad_ids = jump_pad_ids(lv)       # (a pad may be a monster of a turning ring: CircleTracker.pad_positions)
    level.portal_table = portal_table(lv, md.monster_types(), md.hero_collision_size())   # (teleports: planner, world)
    level.portals_v, level.terrain_sig = portals_version(lv, md.monster_types()), scripted_sig if trig else 0     # (goals: their caches)
    level.n_portals = len(level.portal_table)      # (the rows after these: the regions of the map's script that teleport)
    ways = level.trigger_ways = trig.ways()        # [(region, x, y, delay)]
    if ways:
        level.portal_table = np.concatenate([level.portal_table, portal_rows(ways)])
    level.portal_movers = PortalMovers(lv, md.monster_types())     # (ends carried by a patrolling monster)
    level.relief = relief if (jumps or len(level.jump_pads)) else None    # None: flat ground, no flight
    level.has_jumps = bool(jumps)               # the ground of the level itself has relief (not only jump pads)
    level.slides = slides                       # None : pas de couloir
    # Links of the lanes on the distance grid (32-unit cells): EVERY field of distances to a goal of this level (meteors,
    # throw platform, corpse of a teammate, teammate to join) must use them, or the part of the level that is only
    # reached by a lane has an infinite distance (2026-11-09: on level 5 of Impossible Slide the meteors lie beyond
    # lanes; the AIs had no direction and wandered the other way)
    level.lane_links = []
    gy_, gx_ = int(((codes.shape[0] - 1) * r_res) // 32.0), int(((codes.shape[1] - 1) * r_res) // 32.0)
    if slides is not None:
        level.lane_links = slides.links(r_origin, 32.0, gx_, gy_, _deadly_at(codes, r_origin, r_res), ways)
    if portals:
        level.lane_links = list(level.lane_links) + portal_links(portals, r_origin, 32.0, gx_, gy_)
    if ways:
        level.lane_links = list(level.lane_links) + region_links(ways, r_origin, 32.0, gx_, gy_)
    if pads_used:
        level.lane_links = list(level.lane_links) + _pad_links(md, codes, r_origin, r_res, relief, level.jump_pads)
    from .switches import effective_switches, lever_switches
    level.switches = effective_switches(lv, md.monster_types(), level)    # (clearMobs: switches.py)
    level.levers = lever_switches(lv, level)                               # (Alpha Slide's levers: switches.py)
    if jumps and (paint_trigs or trig):                                    # (level_course: does it go over a gate?)
        level._jump_links = level_jump_links(md, codes, r_origin, r_res, relief)
    level.scripted = scripted_patches(level, md.for_level(index), md_plain, paint_trigs) if paint_trigs else []
    level.triggers = trig.patches(level, md_plain, md_level) if trig else []         # (triggers.TriggerRun)
    level.trigger_crc = watch_text(md)[1] if level.triggers else 0
    level.trigger_md, level.trigger_plain, level.trigger_kills = md_level, md_plain.tex, trig.static_kills()
    level.back_walls = np.array(back, dtype=np.float64).reshape(-1, 3)     # (back_portal_walls: for the goals' fields)
    return level


def _reached(dist, g_origin, g_cell, start_rect) -> bool:
    """The middle of the start has a finite distance to the finish."""
    i = int((0.5 * (start_rect[0] + start_rect[2]) - g_origin[0]) // g_cell)
    j = int((0.5 * (start_rect[1] + start_rect[3]) - g_origin[1]) // g_cell)
    return 0 <= j < dist.shape[0] and 0 <= i < dist.shape[1] and math.isfinite(dist[j, i])


def _deadly_at(codes, origin, res):
    """Is the ground of this raster deadly at (x, y)? (as a function)"""
    ny, nx = codes.shape

    def deadly(x, y):
        i, j = int(round((x - origin[0]) / res)), int(round((y - origin[1]) / res))
        return not (0 <= i < nx and 0 <= j < ny) or codes[j, i] == CODE_KILL
    return deadly


def _box_of(pts):
    """The box of a level around these points, on the tiles: (lowest x and y, highest x and y)."""
    return (np.floor((pts.min(axis=0) - LEVEL_MARGIN) / 128) * 128, np.ceil((pts.max(axis=0) + LEVEL_MARGIN) / 128) * 128)


def _pad_links(md, codes, r_origin, r_res, relief, pads):
    """The flights from the jump pads (relief.pad_links) on the distance grid."""
    speed = np.zeros(256)
    for ti, tt in enumerate(md.terrain_types):
        if tt.kind == KIND_SLIDE:
            speed[ti] = tt.slide_speed * SLIDE_PERIOD
    return pad_links(codes, r_origin, r_res, CODE_KILL, speed, pads, relief)


WAY_VERSION = 1              # the ways looked for when there is none in the level's box (the levels without one are computed again)
MAP_RES = 16.0               # raster of the whole map when a level has no way inside its own box


def _way_on_the_map(md, md_plain, lv, start_rect, end_region, slides, portals, pads, relief, own_triggers):
    """(n, 2) places of the way from the start of a level to its finish looked for on the WHOLE map, on a coarse raster (portals,
    lanes, teleports of the script and jump pads included), or None. slideme8 level 12 and the planets of Slideme4: teleported to
    the other side of the map; MurlocSlide2 level 6: a detour far out of the box of the monsters."""
    h, w = md.tex.shape
    x0, y0 = md.origin
    box = (float(x0), float(y0), float(x0 + 128.0 * (w - 1)), float(y0 + 128.0 * (h - 1)))
    trig, md_c = own_triggers(box)
    codes, org, res = build_effective_raster(TerrainQuery(md_c), box, MAP_RES)
    gy, gx = int(((codes.shape[0] - 1) * res) // 32.0), int(((codes.shape[1] - 1) * res) // 32.0)
    links = region_links(trig.ways(), org, 32.0, gx, gy)
    if slides is not None:
        links = links + slides.links(org, 32.0, gx, gy, _deadly_at(codes, org, res), trig.ways())
    if portals:
        links = links + portal_links(portals, org, 32.0, gx, gy)
    if len(pads):
        links = links + _pad_links(md, codes, org, res, relief, pads)
    dist, _, g_org, cell = geodesic_field(codes, org, res, end_region, links=links)
    j0, j1 = max(int((start_rect[1] - g_org[1]) // cell), 0), min(int((start_rect[3] - g_org[1]) // cell), gy - 1)
    i0, i1 = max(int((start_rect[0] - g_org[0]) // cell), 0), min(int((start_rect[2] - g_org[0]) // cell), gx - 1)
    if j1 < j0 or i1 < i0 or not np.isfinite(dist[j0:j1 + 1, i0:i1 + 1]).any():
        return None
    k = np.unravel_index(int(np.argmin(dist[j0:j1 + 1, i0:i1 + 1])), (j1 - j0 + 1, i1 - i0 + 1))
    cells = _walk_down(dist, links, (int(k[0]) + j0, int(k[1]) + i0))
    return np.array([(g_org[0] + cell * (i + 0.5), g_org[1] + cell * (j + 0.5)) for j, i in cells])


def _walk_down(dist, links, start) -> list:
    """The cells (j, i) from `start` down a field of distances, links included, to its lowest cell."""
    at = {}
    for a, b, _ in links or []:
        at.setdefault(tuple(a), []).append(tuple(b))
    h, w = dist.shape
    out, (j, i) = [start], start
    for _ in range(h * w):
        best = None
        for c in [(j + dj, i + di) for dj in (-1, 0, 1) for di in (-1, 0, 1) if dj or di] + at.get((j, i), []):
            if 0 <= c[0] < h and 0 <= c[1] < w and dist[c] < dist[j, i] - 1e-6 and (best is None or dist[c] < dist[best]):
                best = c
        if best is None:
            break
        j, i = best
        out.append(best)
    return out


SCRIPTED_WINDOW = 256.0      # units around the painted tiles where the terrain before / after the trigger is compared


def scripted_patches(level, md_before, md_after, trigs) -> list:
    """Per trigger that repaints this level: {"name", "rect", "cells" (flat indices in level.codes), "before", "after"
    (codes)}: the cells whose code differs before the trigger (the file's terrain) and after (that of the level)."""
    q0, q1 = TerrainQuery(md_before), TerrainQuery(md_after)
    ny, nx = level.codes.shape
    ox, oy = level.raster_origin
    res = level.raster_res
    out = []
    for t in trigs:
        xs = [p[0] for p in t["paints"]]
        ys = [p[1] for p in t["paints"]]
        reach = 128.0 * max(max(int(p[3]) for p in t["paints"]), 1) + SCRIPTED_WINDOW
        i0, i1 = max(int((min(xs) - reach - ox) // res), 0), min(int((max(xs) + reach - ox) // res) + 1, nx - 1)
        j0, j1 = max(int((min(ys) - reach - oy) // res), 0), min(int((max(ys) + reach - oy) // res) + 1, ny - 1)
        if i0 >= i1 or j0 >= j1:
            continue
        box = (ox + res * i0, oy + res * j0, ox + res * i1, oy + res * j1)
        before = build_effective_raster(q0, box, res)[0]
        after = build_effective_raster(q1, box, res)[0]
        h, w = min(before.shape[0], j1 - j0 + 1), min(before.shape[1], i1 - i0 + 1)
        jj, ii = np.nonzero(before[:h, :w] != after[:h, :w])
        cells = (jj + j0) * nx + (ii + i0)
        b = before[jj, ii].astype(np.uint8)
        a = level.codes.ravel()[cells].copy()
        opened = cells[(b == CODE_KILL) & (a != CODE_KILL)]
        out.append({"name": t["name"], "rect": tuple(t["rect"]), "cells": cells.astype(np.int64), "before": b, "after": a,
                    "needed": _course_crosses(level, opened) is not None})
    return out


def level_course(level) -> list:
    """The cells (j, i) of the course, from the middle of the start to the finish, links and jumps included (kept in the level)."""
    got = level.__dict__.get("_course_cells")
    if got is None:
        r = level.start_rect
        j, i = level._grid_index(0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))
        h, w = level.dist.shape
        got = []
        if 0 <= j < h and 0 <= i < w and math.isfinite(level.dist[j, i]):
            links = list(getattr(level, "lane_links", None) or [])
            if getattr(level, "has_jumps", False):
                links += level.__dict__.get("_jump_links") or []
            got = _walk_down(level.dist, links, (j, i))
        level.__dict__["_course_cells"] = got
    return got


def _course_crosses(level, cells):
    """Does the course of the level, from the start to the finish, go over one of these raster cells (flat indices)? The distance to the
    finish of the first place where it does, or None.
    (A trigger whose tiles the course does not need is not a goal: the heroes do not go out of their way for it.)"""
    if not len(cells):
        return None
    hit = np.zeros(level.codes.shape, dtype=bool)
    hit.ravel()[cells] = True
    per = int(round(level.grid_cell / level.raster_res))
    for j, i in level_course(level):
        ri = int((level.grid_origin[0] + level.grid_cell * i - level.raster_origin[0]) / level.raster_res)
        rj = int((level.grid_origin[1] + level.grid_cell * j - level.raster_origin[1]) / level.raster_res)
        if hit[max(rj, 0):max(rj + per + 1, 0), max(ri, 0):max(ri + per + 1, 0)].any():
            return float(level.dist[j, i])
    return None


ONEWAY_BACK = 6000.0         # a way back this much longer than the passage: nobody comes back that way in time


HOLD_BEFORE, HOLD_FAR, HOLD_ROOM = 600.0, 3000.0, 150.0


def oneway_passages(level) -> list:
    """The passages of the course nobody comes back through (lanes, portals), from the start of the level to its finish: [(distance to
    the finish of its start, of its landing, length of the way back or 0.0: none, x, y of the last place, HOLD_BEFORE to HOLD_FAR before it,
    where an AI has the room to turn back, or None)]. A teammate dead before one is out of reach of the AIs that have gone through it (who goes back for whom:
    2026-12-22)."""
    from .terrain import _any_within
    links = getattr(level, "lane_links", None) or []
    if not links:
        return []
    d = np.asarray(level.dist, dtype=np.float64)
    found = []
    for a, b, n in links:                                      # (those the course goes through)
        a, b = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
        if all(0 <= c[0] < d.shape[0] and 0 <= c[1] < d.shape[1] and math.isfinite(d[c]) for c in (a, b)) and abs(d[a] - d[b] - n) < 80.0:
            found.append((float(d[a]), float(d[b]), a, b))
    found.sort(reverse=True)
    groups = []
    for f in found:                                            # (one passage: links side by side, or its entries one behind the other)
        for g in groups:
            if abs(f[1] - g[0][1]) < 250.0 and f[0] > g[0][1] and g[0][0] > f[1]:
                g.append(f)
                break
        else:
            groups.append([f])

    def centre(c):
        return level.grid_origin[0] + level.grid_cell * (c[1] + 0.5), level.grid_origin[1] + level.grid_cell * (c[0] + 0.5)
    from .refuges import turning_radius
    out, before, kill, turn = [], math.inf, level.codes == CODE_KILL, turning_radius(level)
    for g in groups:
        back = math.inf
        for f in (g[0], g[len(g) // 2], g[-1]):                # (from its landing to its start)
            x, y = centre(f[2])
            way, _, _, _ = geodesic_field(level.codes, level.raster_origin, level.raster_res, (x - 60.0, y - 60.0, x + 60.0, y + 60.0),
                                          cell=level.grid_cell, links=links)
            back = min(back, float(way[f[3]]))
        gs, gl = min(f[0] for f in g), max(f[1] for f in g)
        if not (gs > gl > 60.0 and back > gs - gl + ONEWAY_BACK):             # (gl: not the finish itself)
            continue
        # where to wait: as near as there is the room of a turn (narrow before Alpha Slide 2's portal: the AI could only go through);
        # after the landing of the passage before
        hold = None
        far = min(HOLD_FAR, before - HOLD_ROOM - gs)
        if far >= 0.5 * HOLD_BEFORE:
            near = min(HOLD_BEFORE, far)
            cells = [(float(d[tuple(c)]) - gs,) + centre(c) for c in np.argwhere((d >= gs + near - 64.0) & (d <= gs + far) & (way <= far + 200.0))]
            for share in (1.0, 0.75, 0.5, 0.25):
                tight = _any_within(kill, int((share * turn + 32.0) / level.raster_res))
                ok = []
                for g_, x, y in cells:
                    j, i = (int(round((v - o) / level.raster_res)) for v, o in ((y, level.raster_origin[1]), (x, level.raster_origin[0])))
                    if 0 <= j < tight.shape[0] and 0 <= i < tight.shape[1] and not tight[j, i]:
                        ok.append((g_, x, y))
                if ok:
                    hold = min(ok)[1:]
                    break
        before = gl
        out.append((gs, gl, back if math.isfinite(back) else 0.0) + (hold or (None, None)))
    return out


def level_jump_links(md: MapData, codes, r_origin, r_res, relief=None):
    """Jumps of the level (relief.jump_links) on the distance grid."""
    relief = relief or Relief(md)
    slide_move = np.zeros(256)
    is_slide = np.zeros(256, dtype=bool)
    for ti, tt in enumerate(md.terrain_types):
        if tt.kind == KIND_SLIDE:
            slide_move[ti], is_slide[ti] = tt.slide_speed * SLIDE_PERIOD, True
    return jump_links(codes, r_origin, r_res, CODE_KILL, slide_move, is_slide, relief)


def _farthest_region(codes, r_origin, r_res, start_rect, links, cell=32.0):
    """Level without a finish (the map never ends it): the target is the reachable point furthest from the
    start, in path distance (jumps included)."""
    x0, y0, x1, y1 = start_rect
    # (a start with no thickness, slideme15 level 10, holds the centre of no cell: nothing was in reach, and the target a corner)
    x0, y0, x1, y1 = min(x0, x1 - cell), min(y0, y1 - cell), max(x1, x0 + cell), max(y1, y0 + cell)
    start_rect = (x0, y0, x1, y1)
    forward = [(b, a, length) for a, b, length in links]       # distances from the start: jumps reversed
    dist, _, g_origin, g_cell = geodesic_field(
        codes, r_origin, r_res, start_rect, cell=cell, links=forward,
        target=lambda cx, cy: (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1))
    finite = np.where(np.isfinite(dist), dist, -1.0)
    j, i = np.unravel_index(int(np.argmax(finite)), finite.shape)
    cx = g_origin[0] + g_cell * (i + 0.5)
    cy = g_origin[1] + g_cell * (j + 0.5)
    h = END_SIZE / 2
    return (cx - h, cy - h, cx + h, cy + h)


def _start_samples(level: Level, clearance: float = 56.0) -> np.ndarray:
    """Ice points on the path, far enough from the edges, for starts in the middle of the level."""
    gy, gx = level.dist.shape
    out = []
    ring = [(clearance * math.cos(a), clearance * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    for j in range(gy):
        for i in range(gx):
            if not math.isfinite(level.dist[j, i]):
                continue
            x = level.grid_origin[0] + level.grid_cell * (i + 0.5)
            y = level.grid_origin[1] + level.grid_cell * (j + 0.5)
            if level.code_kind[level.code_at(x, y)] != KIND_SLIDE:
                continue
            if any(level.code_at(x + dx, y + dy) == CODE_KILL for dx, dy in ring):
                continue
            ux, uy = level.path_dir[j, i]
            if ux == 0 and uy == 0:
                continue
            out.append((x, y, math.degrees(math.atan2(uy, ux))))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def load_level(map_path: str, index: int, cache_dir: str | None = None) -> Level:
    md = load_map(map_path, cache_dir)
    level = build_level(md, index, cache_dir)
    from .mobs import level_casters, level_hoppers, level_wander
    from .mortars import mortar_table
    level.mortars = mortar_table(md.levels[index], md.monster_types(), map_path)     # (mortars.py)
    more = (md.levels[index], md.game_data, md.monster_types(), md.hero_collision_size())
    level.casters, level.wander = level_casters(*more), level_wander(*more, index)     # (mobs.py)
    level.hoppers = level_hoppers(more[0], *more[2:])
    from .killers import level_pulses
    b = level.bbox
    level.killers = getattr(md, "killers", None) or {}
    level.lava = None
    if any(t.get("kind") == "burn" for t in md.game_data.get("terrainTypesMec") or []):             # (lava.py)
        from .triggers import _watch_index, level_lavas, watch_text
        level.lava, level.lava_origin = level_lavas(md)[index], tuple(md.origin)
        if level.lava is not None:
            level.lava_watch = (watch_text(md)[1], _watch_index(md, level.lava.watch))      # (its digit in line C of the game)
    level.pulses = level_pulses(level.killers, (b[0], b[1], b[2], b[3]), level.hero_radius)     # (killers.py)
    level.mon_z = monster_fly_heights(md.levels[index], md.monster_types(), map_path, level.mon_ids)
    level.spawn_cost = _spawn_extra(md.levels[index], md)     # (the goals' fields pay for it as the course does)
    close_dead_ends(level, md, index, cache_dir)
    return level


DEAD_ENDS_VERSION = 2            # (2: the jump pads)


def close_dead_ends(level, md: MapData, index: int, cache_dir: str | None = None) -> None:
    """The islands a jump of this level may land on and from which nothing can be reached any more are made deadly ground. Doodad Slide
    level 5: the ramp throws the hero over an island; a jump taken askew came down on it, and the AI stood there for the rest of the game
    (2026-12-24). As deadly ground, the plans that land there are refused; a hero that is there all the same walks off and starts again.
    The map's own ground is kept in level.open_codes (the bench's world: such an island does not kill).
    Only where all the ways are known: no gate, switch, lever nor lava on the level; not an island with a meteor, an end of a portal, a
    lane or a jump pad, nor one from which a monster can be shot."""
    lv = level
    if not getattr(lv, "has_jumps", False) or lv.relief is None or lv.scripted or lv.triggers or lv.switches or getattr(lv, "levers", None) or lv.lava:
        return
    sig = zlib.crc32(lv.codes.tobytes())
    cache = os.path.join(cache_dir, md.name, "level_%02d_deadends.npz" % index) if cache_dir else None
    c = load_npz(cache) if cache and os.path.exists(cache) else None
    if c is not None and int(c["version"]) == DEAD_ENDS_VERSION and int(c["sig"]) == sig:
        cells = c["cells"]
    else:
        cells = _dead_ends(lv, md, index)
        if cache:
            savez_atomic(cache, version=DEAD_ENDS_VERSION, sig=sig, cells=cells)
    if not len(cells):
        return
    # (the points of the raster around these cells, not around a cell with a way out)
    gy, gx = lv.dist.shape
    dead, out = np.zeros((gy + 2, gx + 2), dtype=bool), np.zeros((gy + 2, gx + 2), dtype=bool)
    dead[cells[:, 0] + 1, cells[:, 1] + 1] = True
    out[1:-1, 1:-1] = np.isfinite(lv.dist)
    wide = lambda m: np.max([np.roll(np.roll(m, a, 0), q, 1) for a in (-1, 0, 1) for q in (-1, 0, 1)], axis=0)
    dead = (wide(dead) & ~wide(out))[1:-1, 1:-1]
    ny, nx = lv.codes.shape
    gi = np.clip((np.arange(nx) * lv.raster_res // lv.grid_cell).astype(int), 0, gx - 1)
    gj = np.clip((np.arange(ny) * lv.raster_res // lv.grid_cell).astype(int), 0, gy - 1)
    codes = lv.codes.copy()
    codes[dead[gj[:, None], gi[None, :]]] = CODE_KILL
    lv.open_codes, lv.codes = lv.codes, codes
    lv.dead_sig = zlib.crc32(cells.tobytes()) or 1          # (the fields made with them: goals.py, refuges.py)


def _dead_ends(lv, md: MapData, index: int) -> np.ndarray:
    """The cells (j, i) of the islands of close_dead_ends."""
    from .order import components
    gy, gx = lv.dist.shape
    cx = lv.raster_origin[0] + lv.grid_cell * (np.arange(gx) + 0.5)
    cy = lv.raster_origin[1] + lv.grid_cell * (np.arange(gy) + 0.5)
    ci = np.clip(np.round((cx - lv.raster_origin[0]) / lv.raster_res).astype(int), 0, lv.codes.shape[1] - 1)
    cj = np.clip(np.round((cy - lv.raster_origin[1]) / lv.raster_res).astype(int), 0, lv.codes.shape[0] - 1)
    safe = lv.codes[cj[:, None], ci[None, :]] != CODE_KILL
    lj, r = md.levels[index], lv.start_rect
    keep = [(0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]), 200.0)] + [(float(m["x"]), float(m["y"]), 200.0) for m in lj.get("meteors") or []]
    types = md.monster_types()
    keep += [(float(m["x"]), float(m["y"]), 700.0) for m in lj["monsters"] if "x" in m and to_bring_down(m, types.get(m.get("monsterTypeLabel"), {}))]
    for rows, cols in ((lv.portal_table, (0, 2)), (getattr(lv, "jump_pads", None), (0,))):
        for q in (rows if rows is not None else ()):
            keep += [(float(q[k]), float(q[k + 1]), 200.0) for k in cols]
    if getattr(lv, "slides", None) is not None and lv.slides.n:
        return np.zeros((0, 2), dtype=np.int32)         # (lanes: not worked out)
    links = level_jump_links(md, lv.codes, lv.raster_origin, lv.raster_res, lv.relief)
    if len(getattr(lv, "jump_pads", ())):               # (and the flights from the pads: Zergling Slide levels 5 and 13)
        links = list(links) + _pad_links(md, lv.codes, lv.raster_origin, lv.raster_res, lv.relief, lv.jump_pads)
    ends = np.zeros((gy, gx), dtype=bool)               # (where a jump from the course lands)
    for a, b, _ in links:
        if math.isfinite(lv.dist[int(a[0]), int(a[1])]):
            ends[int(b[0]), int(b[1])] = True
    got = []
    for j, i in components(safe & ~np.isfinite(lv.dist)):
        if ends[j, i].any() and not any((np.hypot(cx[i] - x, cy[j] - y) < d).any() for x, y, d in keep):
            got.append(np.stack([j, i], axis=1))
    return np.concatenate(got).astype(np.int32) if got else np.zeros((0, 2), dtype=np.int32)


# Flight height of the flying units of Warcraft (their default, when the map does not change it): MEC's contact is
# |hero's height - monster's height| < 100 (TAILLE_UNITE), so a monster flying this high touches only a hero in the air.
# The game sends the real height of the flying monsters it sees (line V), which replaces these.
DEFAULT_FLY_HEIGHT = {"otbr": 250.0}
# a unit the map makes flying (umvt "fly") without a height of its own keeps its base unit's height: 0 for one that does
# not fly (the flying movement type serves to pass over the pathing, the height stays). It was 250: on slideme13 level 11
# the invisible killer under a barrel (type "shadow", unit hpea made "fly") was taken for a flyer that touches only heroes in
# the air, the planner drove through it, and the AIs died on the barrel game after game (2026-11-27). The game's line V,
# which gives the real heights, only covers the monsters it sends (the moving ones): a still one kept the 250.
FLY_FALLBACK = 0.0


def monster_fly_heights(level_json: dict, monster_types: dict, map_path: str, mon_ids) -> np.ndarray:
    """Flight height of each monster of the level's table (0: on the ground): the monster type's own (MEC sets it when it is
    not -1), else that of its Warcraft unit (the map's object data, else Warcraft's default)."""
    from .mortars import _parse_w3u
    from .mpq import MPQArchive
    try:
        raw = MPQArchive(map_path).read_file("war3map.w3u")
        units = _parse_w3u(raw) if raw else {}
    except Exception:
        units = {}
    from .level import monster_id as _mid
    label = {_mid(m, k): m.get("monsterTypeLabel") for k, m in enumerate(level_json.get("monsters") or [])}
    cache = {}

    def height(lab):
        if lab in cache:
            return cache[lab]
        mt = monster_types.get(lab, {}) or {}
        h = float(mt.get("height", -1) if mt.get("height") is not None else -1)
        if h == -1:
            uid = str(mt.get("unitTypeId") or "")
            base, mods = units.get(uid, (uid, {}))
            if "umvh" in mods:
                h = float(mods["umvh"])
            elif mods.get("umvt") not in (None, "fly"):
                h = 0.0                                           # (made a ground unit by the map)
            elif uid in DEFAULT_FLY_HEIGHT or base in DEFAULT_FLY_HEIGHT:
                h = DEFAULT_FLY_HEIGHT.get(uid, DEFAULT_FLY_HEIGHT.get(base))
            elif mods.get("umvt") == "fly":
                h = FLY_FALLBACK
            else:
                h = 0.0
        cache[lab] = max(h, 0.0)
        return cache[lab]

    return np.array([height(label.get(int(i))) for i in np.asarray(mon_ids).tolist()], dtype=np.float64)
