"""A level ready for the simulation: effective terrain, monsters, start, finish, distances.

The heavy computations (terrain raster, distance field) are cached in data/<map>/; that folder is
emptied when the content of the map changes (mapdata.load_map).
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass

import numpy as np

from . import load_npz, savez_atomic
from .mapdata import KIND_NONE, KIND_SLIDE, KIND_WALK, MapData, load_map
from .pathmobs import is_path_monster, loops_of_level
from .portals import PORTALS_VERSION, PortalMovers, harmless_ids, jump_pad_ids, jump_pads, portal_links, portal_pairs, portal_table
from .physics import max_turn_per_period, SLIDE_PERIOD
from .relief import Relief, has_relief, jump_links
from .slides import StaticSlides
from .terrain import CODE_KILL, CODE_NONE, TerrainQuery, build_effective_raster, geodesic_field, without_small_kill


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
END_OVERRIDES = {
    ("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 7): (1320.0, 15110.0, 1350.0, 15400.0),
    ("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 10): (-8810.0, 1444.0, -8690.0, 1480.0),
}
# Levels where reaching the end island must not trigger anything: the AIs wait there, even when the player is done.
HOLD_AT_END = {("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 7), ("Impossible_Slide_Vtest_M2_20261002--v2.3.1", 10)}
SPAWN_COST_VERSION = 2      # levels with spawners: the course pays for the band where their monsters appear
CACHE_VERSION = 19           # 19: no deadly line on the ice side of a band of snow with tolerance (terrain.build_effective_raster); 18: the finish is touched only from where it is not across deadly ground (terrain.geodesic_field); 4: the course goes round the static monsters and closes the narrow gaps between them (static_walls)
WALL_MARGINS = (40.0, 25.0, 15.0, 10.0, 5.0, 0.0)   # hard walls: units added to the deadly disc, widest first
WALL_BAND = 40.0             # units added to the deadly radius of a static monster for the neighbourhood the course avoids
WALL_PENALTY = 1500.0        # cost of one grid cell inside it, in units of distance (a detour of a few thousand units is preferred)
WALL_MARGIN = 6.0
RELIEF_VERSION = 1           # levels with relief (jumps) or without a finish: version of these computations as well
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
        if is_path_monster(m) or monster_id(m, index) in harmless or monster_id(m, index) in skip:
            continue
        mt = monster_types.get(m.get("monsterTypeLabel"))
        if mt is None or mt.get("isClickable"):
            continue
        cls = m["monsterClassName"]
        if cls == "MonsterNoMove":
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
        if monster_id(m, index) in harmless:
            continue
        mt = monster_types.get(m.get("monsterTypeLabel"))
        if mt is None:
            unsupported["type " + str(m.get("monsterTypeLabel"))] = unsupported.get("type", 0) + 1
            continue
        if float(mt.get("immolationRadius", 0) or 0) <= 0.0 and not mt.get("isClickable"):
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
        elif cls == "MonsterNoMove":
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
    return geodesic_field(codes, r_origin, r_res, end_found, links=links, penalty=pen, walk=walk, extra=sx_)


def meteors_in_play(level_json: dict, monster_types: dict):
    """(n, 2) meteors the hero must be able to reach: the level has a monster that meteors bring down, and the meteor lies
    in the level's visible area (any meteor, if the level gives none). The box of the level was made of the start, the
    finish and the monsters only: on level 7 of Project Standy the meteors lie 5000 units south of that, down a field of
    spawners, and the AI waited at the start for the whole game. Meteors of a level without such a monster, far from
    it, are leftovers of the map (Northrend Slide level 3, Impossible Slide Vtest level 0) and stay out."""
    met = [(float(m["x"]), float(m["y"])) for m in level_json.get("meteors") or []]
    if not met or not any(m.get("monsterClassName") == "MonsterNoMove"
                          and monster_types.get(m.get("monsterTypeLabel"), {}).get("isClickable")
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
    lo = np.floor((pts.min(axis=0) - LEVEL_MARGIN) / 128) * 128
    hi = np.ceil((pts.max(axis=0) + LEVEL_MARGIN) / 128) * 128
    bbox = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    relief = Relief(md)
    jumps = has_relief(relief, bbox)
    portals = portal_pairs(lv, md.monster_types())
    repainted = index in md.hidden                       # a level that has its own terrain (slide_ai/hidden.py)
    # triggers of the map's script that repaint some tiles when a hero enters a region of this level (scripted.py): the level
    # is computed on the terrain AFTER them (the course goes through what they open); scripted_patches puts the tiles back
    # until a hero has entered the region
    paint_trigs = [t for t in md.scripted if t["paints"]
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
    import json as _json
    import zlib as _zlib
    scripted_sig = _zlib.crc32(_json.dumps([paint_trigs, victory if end_region is not None else []]).encode())         if (paint_trigs or victory) else 0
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
    if cache_file and os.path.exists(cache_file):
        c = load_npz(cache_file)
        if c is not None and int(c["version"]) == CACHE_VERSION and (not repainted or "repainted" in c.files) \
                and (not has_pads or "pads" in c.files) and (not diag or "diag" in c.files)                 and (not has_spawn or ("spawn" in c.files and int(c["spawn"]) == SPAWN_COST_VERSION)) and (not extra or ("relief" in c.files
                                                                   and int(c["relief"]) == RELIEF_VERSION)) \
                and (not scripted_sig or ("scripted" in c.files and int(c["scripted"]) == scripted_sig)) \
                and tuple(float(v) for v in c["r_origin"]) == (bbox[0], bbox[1]) \
                and (not portals or ("portals" in c.files and int(c["portals"]) == PORTALS_VERSION)):
            # (the box grew: meteors_in_play; the portals: where each monster really sends the hero, portals._effective)
            codes, r_origin, r_res = c["codes"], tuple(c["r_origin"]), float(c["r_res"])
            dist, path_dir, g_origin, g_cell = c["dist"], c["path_dir"], tuple(c["g_origin"]), float(c["g_cell"])
            back = c["back"].tolist() if "back" in c.files else []
            if end_region is None:
                end_region = tuple(float(v) for v in c["end_region"])
    if codes is None:
        q = TerrainQuery(md_level)                        # (the terrain of this level: some are painted by the map script)
        sx, sy = (start_rect[0] + start_rect[2]) / 2, (start_rect[1] + start_rect[3]) / 2
        # (Widening the box 2x / 4x when the start has no path to the end was tried on level 7 of Impossible Slide: it
        # did not connect the end platform, 11 minutes of computation for nothing; the loop is kept for one pass.)
        for widen in (1.0,):
            lo_w = np.floor((pts.min(axis=0) - LEVEL_MARGIN * widen) / 128) * 128
            hi_w = np.ceil((pts.max(axis=0) + LEVEL_MARGIN * widen) / 128) * 128
            bbox = (float(lo_w[0]), float(lo_w[1]), float(hi_w[0]), float(hi_w[1]))
            codes, r_origin, r_res = build_effective_raster(q, bbox, RASTER_RES)
            links = level_jump_links(md, codes, r_origin, r_res, relief) if jumps else []
            gy_, gx_ = int(((codes.shape[0] - 1) * r_res) // 32.0), int(((codes.shape[1] - 1) * r_res) // 32.0)
            if slides is not None:                   # a lane is a straight link from its entry to its exit
                links = list(links) + slides.links(r_origin, 32.0, gx_, gy_)
            if portals:                              # a portal links the cells around one end to the other end
                links = list(links) + portal_links(portals, r_origin, 32.0, gx_, gy_)
            end_found = end_region if end_region is not None else _farthest_region(codes, r_origin, r_res, start_rect,
                                                                                    links)
            back = []
            dist, path_dir, g_origin, g_cell = _course(codes, r_origin, r_res, end_found, links, lv, md, sx, sy, index,
                                                      start_rect, back_out=back)
            gi = int((sx - g_origin[0]) // g_cell)
            gj = int((sy - g_origin[1]) // g_cell)
            ok = 0 <= gj < dist.shape[0] and 0 <= gi < dist.shape[1] and math.isfinite(dist[gj, gi])
            if ok or end_region is None:
                break
        end_region = end_found
        if cache_file:
            more = {"relief": RELIEF_VERSION, "end_region": np.array(end_region)} if extra else {}
            if repainted:
                more["repainted"] = 1
            if scripted_sig:
                more["scripted"] = scripted_sig
            if portals:
                more["back"] = np.array(back, dtype=np.float64).reshape(-1, 3)
            if has_pads:
                more["pads"] = 1
            if has_spawn:
                more["spawn"] = SPAWN_COST_VERSION
            if diag:
                more["diag"] = 1
            if portals:
                more["portals"] = PORTALS_VERSION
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
        level.lane_links = slides.links(r_origin, 32.0, gx_, gy_)
    if portals:
        level.lane_links = list(level.lane_links) + portal_links(portals, r_origin, 32.0, gx_, gy_)
    from .switches import effective_switches, lever_switches
    level.switches = effective_switches(lv, md.monster_types(), level)    # (clearMobs: switches.py)
    level.levers = lever_switches(lv, level)                               # (Alpha Slide's levers: switches.py)
    level.scripted = scripted_patches(level, md.for_level(index), md_level, paint_trigs) if paint_trigs else []
    level.back_walls = np.array(back, dtype=np.float64).reshape(-1, 3)     # (back_portal_walls: for the goals' fields)
    return level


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
                    "needed": _course_crosses(level, opened)})
    return out


def _course_crosses(level, cells) -> bool:
    """Does the course of the level, from the start to the finish, go over one of these raster cells (flat indices)?
    (A trigger whose tiles the course does not need is not a goal: the heroes do not go out of their way for it.)"""
    if not len(cells):
        return False
    ny, nx = level.codes.shape
    hit = np.zeros(level.codes.shape, dtype=bool)
    hit.ravel()[cells] = True
    D = level.dist
    gh, gw = D.shape
    links = {}
    for a, b, _ in getattr(level, "lane_links", None) or []:
        links.setdefault(tuple(a), []).append(tuple(b))
    r = level.start_rect
    j, i = level._grid_index(0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))
    if not (0 <= j < gh and 0 <= i < gw and math.isfinite(D[j, i])):
        return False
    per = int(round(level.grid_cell / level.raster_res))
    for _ in range(gh * gw):
        x0 = level.grid_origin[0] + level.grid_cell * i
        y0 = level.grid_origin[1] + level.grid_cell * j
        ri = int((x0 - level.raster_origin[0]) / level.raster_res)
        rj = int((y0 - level.raster_origin[1]) / level.raster_res)
        if hit[max(rj, 0):max(rj + per + 1, 0), max(ri, 0):max(ri + per + 1, 0)].any():
            return True
        best = None
        for c in [(j + dj, i + di) for dj in (-1, 0, 1) for di in (-1, 0, 1) if dj or di] + links.get((j, i), []):
            if 0 <= c[0] < gh and 0 <= c[1] < gw and D[c] < D[j, i] - 1e-6 and (best is None or D[c] < D[best]):
                best = c
        if best is None:
            return False
        j, i = best
    return False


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
    from .mortars import mortar_table
    level.mortars = mortar_table(md.levels[index], md.monster_types(), map_path)     # (mortars.py)
    level.mon_z = monster_fly_heights(md.levels[index], md.monster_types(), map_path, level.mon_ids)
    level.spawn_cost = _spawn_extra(md.levels[index], md)     # (the goals' fields pay for it as the course does)
    return level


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
