"""Slide AI companion: pilots the AI heroes of a "... AI" map of Warcraft III.

    python piloter.py        (started by AI_slide.bat; it waits for the requests typed in the game chat: -ai ...)

The game writes its state to Documents/Warcraft III/CustomMapData/slide_ai/ and receives the commands as key presses
(slide_ai/live.py); the levels are read from the map itself (slide_ai/level.py) and each AI decides with the compiled
planner (slide_ai/fast_planner.py).
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from collections import OrderedDict

from slide_ai import BRIDGE_DATA, CACHE_DIR, DEFAULT_MAP, LOG_DIR, MAPS_ROOT
from slide_ai import find_map as find_map_file
from slide_ai.env import EnvConfig, SlideEnv
from slide_ai.level import load_level
from slide_ai.fast_planner import FastPlanner, paint_kill_disc, refresh_padded_window
from slide_ai import profiles, versions
from slide_ai.switches import GOAL_SWITCH, SwitchGoals
from slide_ai.goals import THROW_RANGE
import slide_ai.goals as goals_mod
from slide_ai.mortars import MortarModel
from slide_ai.physics import MAX_ORDER_TURN, SWITCH_HOLD, bounded_turn
MORTAR_SPAN = 4.0           # s of impacts to come given to the planner (its horizon and the lanes after it)
from slide_ai.goals import GOAL_END, GOAL_METEOR, GOAL_THROW, GOAL_WAIT_THROW, LevelGoals
from slide_ai.fast_planner import SURVIVE
from slide_ai.live import TICK, Bridge, CircleTracker, KeyBridge, MonsterTracker, MoverTracker, icon_file_text
from slide_ai.mapdata import load_map
from slide_ai.physics import SLIDE_PERIOD, angles_diff
from slide_ai.mapdata import KIND_SLIDE, KIND_WALK
from slide_ai.slides import ALIGNED_TOLERANCE
from slide_ai.pathmobs import DynamicPatrols, PathTracker
from slide_ai.spawners import SpawnerModel, level_spawners, spawn_kinds, spawn_rects
from slide_ai.planner import Planner
from slide_ai.terrain import CODE_KILL


GRID_TICKS = 9          # 0.09 s: one decision step of the planner (12 x 7.5 ms)
MONSTER_MARGIN = 12.0   # the planner sees the monsters 12 units bigger (model errors, delay)
WALL_MARGIN = 8.0       # and the walls 8 units thicker
SMOOTH_COST = 6.0       # cost (units of progress) per 22.5 deg of direction change: fewer zigzags


def spawn_regions(map_path, index):
    """Rectangular areas of the level's monster spawners (the monsters vanish leaving them), in
    both shapes of the map data (slide_ai/spawners.py)."""
    return spawn_rects(load_map(map_path, CACHE_DIR).levels[index])


EDGE_STOP = os.environ.get("SLIDE_AI_EDGE_STOP", "1") != "0"     # (0: the projection of a walking hero as before 2026-11-16)
LEVEL_LOCK = float(os.environ.get("SLIDE_AI_LEVEL_LOCK", "1.15"))   # s an AI's hero is held at the start of a level (0: not modelled)
LEVEL_LOCK_MAX = 3.0            # s: a hold seen to go on (the hero neither moves nor turns) is followed up to this long
INVUL_SLACK = float(os.environ.get("SLIDE_AI_INVUL_SLACK", "0"))   # (tried with fast_planner.FREEZE_ON_FOOT_FIX: 0.6, no gain)
RESCUE_GATE = os.environ.get("SLIDE_AI_RESCUE_GATE", "1") != "0"  # (0: a rescue is taken up at once, as before 2026-11-16)
_SHARE_LOCK = threading.Lock()
METEOR_MISSION_AT_ONCE = os.environ.get("SLIDE_AI_METEOR_LEASH", "0") != "1"
SHARE_STICKY = 300.0            # units: a share already given is kept unless another is nearer by more than this


def share_meteor_work(heroes, blockers, hits, meteors, throw_dist, sticky=None, counts=None, spots=()):
    """Who does what on a level with monsters to bring down (co-op). heroes: (number, x, y, carries a meteor, is an AI) of
    the heroes alive on the level, the player included; blockers: ids of the monsters still alive; hits: id -> meteors it
    takes; meteors: (x, y) of those lying on the ground; throw_dist(id, x, y): path distance to the throw zone of a monster;
    sticky: the shares of the last call (number -> share).
    Returns number -> ("throw", id) | ("meteor", (x, y)) | ("spare", (x, y)) | ("wait", None) for the AIs:
      - a carrier (the player too: he takes a monster off the list) goes for the nearest monster that still needs a meteor;
      - while monsters still need meteors nobody carries, the AIs without one take one meteor each, the nearest pairs first;
      - the AIs left over take a spare meteor each if some are left on the ground ("spare"), else wait at the throw platform.
    A monster that takes several meteors (nbMeteorsToKill) is the share of as many carriers.
    counts(number): does this carrier count for its monster yet? (the player's rule, 2026-11-19: no one is trusted with a
    meteor before he is past half of the way from the meteors to the throw platform; until then the others go for a meteor
    too.) spots: where the meteors of the level lie at the start: an AI left without a meteor while a monster has no
    carrier that counts goes there ("goto"), the AIs spread over the spots, instead of waiting at the throw platform."""
    sticky = sticky or {}
    need = {b: int(hits.get(b, 1)) for b in blockers}
    jobs = {}
    pairs = []
    for n, x, y, has, ai in heroes:
        if has:
            for b in blockers:
                # (a carrier counts wherever it is: where the distance is not defined (in a lane, in the air, on a cell the
                # field does not reach) it was no longer one, the monster looked free again and another AI turned back for a
                # meteor, then the carrier was back: goals "meteor" / "wait" by turns, Impossible Slide level 5, 2026-11-16)
                d = throw_dist(b, x, y)
                d = d if math.isfinite(d) else 1e8
                pairs.append((d - (SHARE_STICKY if sticky.get(n) == ("throw", b) else 0.0), n, b))
    taken = set()
    for d, n, b in sorted(pairs):
        if n in taken or need[b] <= 0:
            continue
        taken.add(n)
        if counts is None or counts(n):
            need[b] -= 1
        jobs[n] = ("throw", b)
    for d, n, b in sorted(pairs):              # more carriers than monsters need: the nearest monster all the same
        if n not in taken:
            taken.add(n)
            jobs[n] = ("throw", b)
    left = sum(v for v in need.values() if v > 0)
    open_need = left                # (monsters with no carrier that counts: nobody fetching is trusted either)
    pairs = []
    for n, x, y, has, ai in heroes:
        if ai and not has:
            for m in meteors:
                pairs.append((math.hypot(m[0] - x, m[1] - y) - (SHARE_STICKY if sticky.get(n) in (("meteor", m), ("spare", m)) else 0.0), n, m))
    used = set()
    for d, n, m in sorted(pairs):
        if n in jobs or m in used:
            continue
        used.add(m)
        # (no monster is left without a carrier: a spare meteor, fetched under the older rule: unless a carrier is past
        # half of the way to the throw platform)
        jobs[n] = ("meteor", m) if left > 0 else ("spare", m)
        left -= 1
    spot_used = {}
    for n, x, y, has, ai in sorted(heroes, key=lambda h: h[0]):
        if ai and n not in jobs and open_need > 0 and len(spots):
            # (a monster has no carrier that counts yet and no meteor is left for this AI: to a meteor platform, the least
            # used, then the nearest; there it is on the way of a meteor that falls with its carrier, or comes back)
            sp = min(spots, key=lambda m: (spot_used.get(tuple(m), 0), math.hypot(m[0] - x, m[1] - y)))
            spot_used[tuple(sp)] = spot_used.get(tuple(sp), 0) + 1
            jobs[n] = ("goto", (float(sp[0]), float(sp[1])))
    for n, x, y, has, ai in heroes:
        if ai and n not in jobs:
            jobs[n] = ("wait", None)
    return {n: j for n, j in jobs.items() if any(h[0] == n and h[4] for h in heroes)}


STALE_STATE_AGE = 3.0          # s: a state file older than this is not from a running game
REVIVE_INVUL_EXTRA = 0.6       # MEC (COOP_REVIVE_INVUL_EXTRA_DURATION): safe 0.6 s more after the freeze


_LEVELS = {}
_LEVELS_LOCK = threading.Lock()


def shared_level(map_path, index):
    """The Level of a map level, read once: the AIs of a team each have their own LevelBrain (monster tracking,
    planner state) but share the level data, which nobody modifies (3 AIs used to read every level 3 times: 0.5 s of
    each 0.85 s brain, about 35 s before the AIs could start)."""
    key = (map_path, index)
    with _LEVELS_LOCK:                  # (several AIs ask for the same level at the same time: read once)
        if key not in _LEVELS:
            _LEVELS[key] = load_level(map_path, index, CACHE_DIR)
        return _LEVELS[key]


class LoopCourse:
    """Position of a hero along a loop level (goals.LOOPS: no finish, targets visited in turn for ever).

    On such a level the distance to "the end" says nothing about who is ahead: on the way back it grows. The course is
    cut in legs, leg k going to target k; a hero's position is (lap, leg, distance left to the target of its leg)."""

    def __init__(self, goals):
        self.fields = [glv for _, glv in goals.loop]
        n = len(self.fields)
        self.length = []                # leg k: path distance from the previous target to target k
        for k in range(n):
            x0, y0, x1, y1 = self.fields[(k - 1) % n].end_region
            d = self.fields[k].distance_to_end((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            self.length.append(d if math.isfinite(d) else 0.0)
        self.lap = sum(self.length)

    def advance(self, pos, x, y):
        """pos = [leg, lap] of a hero seen at (x, y): next leg when it is in the target of its leg."""
        if self.fields[pos[0]].in_end(x, y):
            pos[0] = (pos[0] + 1) % len(self.fields)
            if pos[0] == 0:
                pos[1] += 1

    def progress(self, leg, lap, x, y):
        """Path units travelled along the course (None off the course)."""
        d = self.fields[leg].distance_to_end(x, y)
        if not math.isfinite(d):
            return None
        return lap * self.lap + sum(self.length[:leg]) + self.length[leg] - d


# Cells the heroes found deadly although the terrain model says they are not: (map, level) -> [(x, y, radius)], shared by
# the heroes of a session (the model of the death terrain is not exact: Continental Slide level 0, 2026-11-12, AI 1 died twice
# on the same spot and the three AIs on another one, each standing there until the terrain killed it).
LEARNED = {}
LEARN_RADIUS = 32.0
_LEARN_PAINT_LOCK = threading.Lock()

# Triggers of the map's own script that repaint the terrain (slide_ai/scripted.py) fired in this game: (map, session of the
# game) -> names. The terrain stays repainted for the rest of the game, whoever entered the region.
SCRIPTED_FIRED = {}
_SCRIPTED_LOCK = threading.Lock()
GOAL_TRIGGER = "enter the trigger region"


class LevelBrain:
    def __init__(self, map_path, index, planner=versions.DEFAULT):
        self.level = shared_level(map_path, index)
        self._learn_key = (os.path.basename(map_path), index)
        self._learned_n = 0
        self.version = versions.resolve(planner)
        self.verbose = True
        cfg = EnvConfig(domain_randomization=False, **versions.env_options(self.version))
        self.env = SlideEnv(self.level, cfg)
        self.env.reset(seed=0, options={"random_start": False})
        self.env.patrols.randomize(None)            # ends of the patrols, measured average pause
        self._map_path, self._index = map_path, index
        self.lock = threading.Lock()
        self.planner = versions.make_planner(self.version, self.level, cfg)
        lv = self.level
        md = load_map(map_path, CACHE_DIR)
        self._md = md
        self._tq = None                 # TerrainQuery, built when first needed (revivable)
        self._revivable = {}
        self._clock_t = 0.0
        self._make_trackers()
        # intermediate goals (meteor, monster to bring down): only with the compiled planner
        self.goals = LevelGoals(lv, map_path, index, CACHE_DIR)
        self.blocker_alive = {b[0]: True for b in (self.goals.blockers if self.goals else [])}
        # switches (clearMobs, switches.py): the fields are made in the background (a few seconds on a large level)
        self.switches = (SwitchGoals(lv, self.goals, lv.switches or [], getattr(lv, "levers", None) or [])
                         if (getattr(lv, "switches", None) or getattr(lv, "levers", None)) else None)
        if self.switches is not None:
            threading.Thread(target=self.switches.warm, daemon=True).start()
        # mortars (mortars.py): the impacts to come, once each mortar has been seen to fire (line W of the state)
        self.mortars = MortarModel(getattr(lv, "mortars", np.zeros((0, 6))))
        self.blocker_unseen = {b: 0 for b in self.blocker_alive}
        self._blocker_alias = {}        # id of the game -> id of the level data (maps without ids in their data)
        self.goal = GOAL_END
        self.goal_level = lv
        self.override = None            # (name, goal level) imposed by the pilot: waiting, rescue
        self.team_meteor = False        # co-op: a living teammate carries a meteor
        self._refuge_level = None
        self._rescue = {}               # cell of the body -> goal level (None: being computed)
        self._rev_seen = None           # (time, on backward ice) of the last state loaded
        self._scripted_goal = None      # (name, goal level) while a trigger of the map's script must be entered first
        self._scripted_gen = 0          # generation of the level's terrain the caches of this brain were made on
        self._switch_t = -1e9           # when backward ice last turned the hero half a turn (load_state)
        self._pad_touch = None          # game time of the hero's last contact with each jump pad (load_state)
        self._pad_prev = None
        self._follow = OrderedDict()    # teammate's cell -> goal level "go back to it" (the last 8)
        self.course = LoopCourse(self.goals) if self.goals is not None and self.goals.loop else None
        if getattr(lv, "scripted", None):
            # triggers of the map's script (scripted.py): the terrain before them, and the course to the first one, made
            # now (the level is prepared during the one before: a few seconds of background work on a large level)
            self.sync_scripted([], None)

    def _make_trackers(self):
        """The followers of the monsters seen in the states (patrols, spawned monsters, circles, polylines, monsters made
        by the map's script, spawner sequences). They live on the game's clock (st.t): made again when it restarts."""
        lv, md, index = self.level, self._md, self._index
        # the tracking has its own copy of the patrols, updated at each state (reading thread)
        self.tracker = MonsterTracker(self.level, copy.deepcopy(self.env.patrols))
        speed = float(np.median(lv.mon_speed)) if len(lv.mon_speed) else 375.0
        reach = float(np.median(lv.mon_reach) + lv.hero_radius) if len(lv.mon_reach) else 40.0
        # (speed, reach: for a spawned monster outside every spawner rectangle; inside one, those of the spawner's type)
        self.movers = MoverTracker(spawn_regions(self._map_path, index), speed, reach,
                                   kinds=spawn_kinds(md.levels[index], md.monster_types(), lv.hero_radius))
        # monsters in a circle: taken out of the patrols (the map stores them standing elsewhere)
        self.circles = CircleTracker.from_map(md.levels[index], md.monster_types(), lv.hero_radius)
        # monsters on a polyline (loop, or back and forth with bends): followed after their positions
        self.paths = PathTracker(lv.path_loops) if lv.path_loops else None
        # monsters the map's script creates during the game (numbers unknown to the data): followed after their
        # positions (slide_ai/pathmobs.py DynamicPatrols)
        self.dynamic = None
        if getattr(lv, "ids_known", True):
            known = getattr(md, "_all_ids", None)
            if known is None:
                known = md._all_ids = {int(m["id"]) for l in md.levels for m in l["monsters"] if "id" in m}
            reach = (float(np.percentile(lv.mon_reach, 75)) if len(lv.mon_reach) else 40.0) + lv.hero_radius
            self.dynamic = DynamicPatrols(known, reach, float(np.median(lv.mon_speed)) if len(lv.mon_speed) else 400.0)
        # spawners with a fixed sequence: the monsters to come are predicted (slide_ai/spawners.py)
        self.spawn_model = SpawnerModel(level_spawners(md.levels[index], md.monster_types(), lv.hero_radius))
        if self.circles is not None:
            for mid in self.circles.all_ids():
                k = self.tracker.index.get(mid)
                if k is not None:
                    self.tracker.ignore(k)

    def _check_clock(self, t):
        """The game's clock went back (the map was started again, the brain is kept from the previous game): everything the
        followers learned belongs to the old game. Kept as it was, the tracker of the spawned monsters forgot every
        monster at each state (its time stayed at the end of the previous game): the AIs slid through the ogres of
        the spawners without seeing them (Insane Slide 2 level 0, 12 and 14 deaths on the second start, 2026-11-17).
        Called with self.lock held."""
        if t < self._clock_t - 1.0:
            self._make_trackers()
        self._clock_t = t

    def _goal_copy(self, dist, path_dir, end_region):
        lv = copy.copy(self.level)
        lv.dist, lv.path_dir, lv.end_region = dist, path_dir, end_region
        return lv

    def refuge_level(self, wait=False):
        """Goal "wait" on ice: go to the nearest refuge and circle there (slide_ai/refuges.py).
        Never computed in the pilot's thread: it took more than a second the first time on a level, without
        any command meanwhile (the AI slid into the grass, 2026-11-08). None while it is not ready
        (wait=True: wait, for the preloading)."""
        if self._refuge_level is None and not getattr(self, "_refuge_busy", False):
            self._refuge_busy = True

            def work():
                from slide_ai.refuges import load
                dist, direction, _ = load(self.level, CACHE_DIR)
                self._refuge_level = self._goal_copy(dist, direction, (1e18, 1e18, -1e18, -1e18))
            self._refuge_thread = threading.Thread(target=work, daemon=True)
            self._refuge_thread.start()
        if wait and self._refuge_level is None and getattr(self, "_refuge_thread", None) is not None:
            self._refuge_thread.join()
        return self._refuge_level

    def rescue_level(self, x, y):
        """Goals "go onto the teammate's body" (MEC's revive circle, 60 units): (rescue,
        approach). Compiled, 2 to 6 ms, done at once: before (pure Python, ~0.2 s in a thread, which
        kept the lock of Python), no AI was piloted any more meanwhile, and the pilot played without
        a rescue goal (on the platform: towards the next level). Two deaths and a hesitant rescue
        on 2026-11-08."""
        key = (int(round(x / 48.0)), int(round(y / 48.0)))
        if key not in self._rescue:
            from slide_ai.terrain import geodesic_field
            lv = self.level
            rect = (x - 40.0, y - 40.0, x + 40.0, y + 40.0)
            dist, direction, _, _ = geodesic_field(lv.codes, lv.raster_origin, lv.raster_res, rect,
                                                   cell=lv.grid_cell, links=getattr(lv, "lane_links", None) or None)
            # (rescue: touch the body; approach: get near the body without the touch counting, while
            # waiting for the revive circle)
            self._rescue[key] = (self._goal_copy(dist, direction, rect),
                                 self._goal_copy(dist, direction, (1e18, 1e18, -1e18, -1e18)))
            if len(self._rescue) > 64:
                del self._rescue[next(iter(self._rescue))]
        return self._rescue[key]

    REVIVE_REACH = 56.0         # MEC revives a hero when a living one is within 60 units of its body (4 of slack)

    def revivable(self, x, y, mec_moves_out=False):
        """Can a hero lying at (x, y) be revived by a teammate?
        1. a rescuer must be able to stand within REVIVE_REACH of the body without touching death terrain: some ground of
           the level that does not kill within that distance (the body of a hero that slid deep into a death area, or
           beside it, has none: 2026-11-09, the rusher died 120 units from the nearest ground and the guardian died
           going for it);
        2. mec_moves_out (the player's hero): MEC revives the hero where it lies after looking for a way out of the death
           terrain, 60 units around, every 5 degrees; with none the hero dies again 0.3 s after the revive. (The AIs'
           heroes are put back on safe ground by control.lua, so this second test is not asked for them.)"""
        key = (int(round(x / 8.0)), int(round(y / 8.0)), bool(mec_moves_out))
        if key in self._revivable:
            return self._revivable[key]
        lv = self.level
        res = lv.raster_res
        k = int(self.REVIVE_REACH / res)
        i0 = int((x - lv.raster_origin[0]) / res + 0.5)
        j0 = int((y - lv.raster_origin[1]) / res + 0.5)
        jj, ii = np.mgrid[-k:k + 1, -k:k + 1]
        disc = (jj * jj + ii * ii) * res * res <= self.REVIVE_REACH ** 2
        ok = False
        for dj, di in zip(jj[disc], ii[disc]):
            j, i = j0 + int(dj), i0 + int(di)
            if 0 <= j < lv.codes.shape[0] and 0 <= i < lv.codes.shape[1] and lv.codes[j, i] != CODE_KILL:
                ok = True
                break
        if ok and mec_moves_out:
            from slide_ai.mapdata import KIND_DEATH
            from slide_ai.terrain import TerrainQuery
            if self._tq is None:
                self._tq = TerrainQuery(self._md.for_level(self.level.index))

            def death(px, py):
                return int(self._tq.kind_of_type(self._tq.type_at(np.array([px]), np.array([py])))[0]) == KIND_DEATH

            if death(x, y):
                ok = any(not death(x + 60.0 * math.cos(math.radians(a)), y + 60.0 * math.sin(math.radians(a)))
                         for a in range(0, 360, 5))
        self._revivable[key] = ok
        return ok

    def ground_near(self, x, y, radius, kind):
        """Is there ground of this kind within `radius` of the place?"""
        lv = self.level
        res = lv.raster_res
        k = int(radius / res)
        i0 = int((x - lv.raster_origin[0]) / res + 0.5)
        j0 = int((y - lv.raster_origin[1]) / res + 0.5)
        win = lv.codes[max(j0 - k, 0):j0 + k + 1, max(i0 - k, 0):i0 + k + 1]
        return bool(win.size and (lv.code_kind[win] == kind).any())

    def learn_deadly(self, x, y, radius=LEARN_RADIUS):
        """This place killed a hero the model thought safe: it is deadly from now on, for every hero of the level."""
        marks = LEARNED.setdefault(self._learn_key, [])
        if any(math.hypot(x - mx, y - my) < 0.5 * radius for mx, my, _ in marks):
            return False
        marks.append((float(x), float(y), float(radius)))
        return True

    def sync_scripted(self, positions, session):
        """Triggers of the map's script that repaint this level (scripted.py): a hero inside the region of one fires it (for
        the rest of the game). The terrain of the level is then the one after it, else the one before, with, as long as
        one is not fired, the goal of entering its region first (the course of the level goes through what it opens)."""
        lv = self.level
        trigs = getattr(lv, "scripted", None)
        if not trigs:
            return
        from slide_ai.scripted import inside
        fired = SCRIPTED_FIRED.setdefault((self._learn_key[0], session), set())
        for t in trigs:
            if t["name"] not in fired and any(inside(t["rect"], x, y) for x, y in positions):
                fired.add(t["name"])
                if self.verbose:
                    print("  trigger of the map: %s entered, the terrain is repainted" % t["name"])
        with _SCRIPTED_LOCK:
            on = lv.__dict__.setdefault("_scripted_on", {t["name"]: True for t in trigs})   # (built after them)
            for t in trigs:
                want = t["name"] in fired
                if on[t["name"]] != want:
                    flat = lv.codes.reshape(-1)
                    flat[t["cells"]] = t["after"] if want else t["before"]
                    if len(t["cells"]):
                        jj, ii = np.divmod(t["cells"], lv.codes.shape[1])
                        refresh_padded_window(lv, int(jj.min()), int(jj.max()), int(ii.min()), int(ii.max()))
                    on[t["name"]] = want
                    lv.__dict__.pop("_goal_warm", None)          # (LevelGoals: made again on the new terrain)
                    lv.__dict__["_terrain_gen"] = lv.__dict__.get("_terrain_gen", 0) + 1
        gen = lv.__dict__.get("_terrain_gen", 0)
        if gen != self._scripted_gen:
            self._scripted_gen = gen
            self._rescue.clear()
            self._revivable.clear()
            self.planner.refresh_terrain()
        # (only a trigger the course needs is a goal: one whose tiles it goes over; the others are repainted when fired)
        todo = [t for t in trigs if t["name"] not in fired and t.get("needed", True)]
        self._scripted_goal = self._trigger_goal(todo[0]) if todo else None

    def _trigger_goal(self, t):
        """(name, goal level): go into the region of trigger t, on the terrain before it (made once per level, in the
        background: about a second on a large level; None meanwhile)."""
        lv = self.level
        cache = lv.__dict__.setdefault("_trigger_fields", {})
        got = cache.get(t["name"])
        if got is None:
            cache[t["name"]] = False                  # (being made)
            x0, y0, x1, y1 = t["rect"]
            m = 0.5 * lv.grid_cell                    # (a strip thinner than a cell: the cells it touches)
            goals = self.goals

            def make():
                try:
                    field = goals._field(lambda cx, cy: (cx >= x0 - m) & (cx <= x1 + m) & (cy >= y0 - m) & (cy <= y1 + m))
                    if not np.isfinite(field[0]).any():
                        raise ValueError("no cell reaches it")
                    cache[t["name"]] = (GOAL_TRIGGER, goals._level_with(field, (1e18, 1e18, -1e18, -1e18)))
                except Exception as e:                # (never stops the pilot: the normal goal then)
                    print("  trigger of the map: no course to %s (%s)" % (t["name"], e))

            threading.Thread(target=make, daemon=True).start()
            return None
        return got or None

    def sync_learned(self):
        """Applies the cells learned by any hero (by this one or another) to the terrain of the level and to the planner."""
        marks = LEARNED.get(self._learn_key, ())
        if len(marks) == self._learned_n:
            return
        lv = self.level
        # The level is shared by the AIs (shared_level): the first brain that sees a mark paints it, once, in the codes and in
        # the copies the planners read (paint_kill_disc: a few cells, not the whole level again)
        with _LEARN_PAINT_LOCK:
            done = lv.__dict__.get("_learned_painted", 0)
            for x, y, r in marks[done:]:
                paint_kill_disc(lv, x, y, r)
            lv.__dict__["_learned_painted"] = max(done, len(marks))
        self._learned_n = len(marks)
        self.planner.refresh_terrain()

    ESCAPE_REACH = 320.0       # units: how far the way out of deadly ground is looked for

    def escape_angle(self, x, y):
        """Heading (degrees) of the nearest way out of the deadly ground a hero stands on, or None (not on deadly ground, or
        no way out within reach). Looked for in 24 directions, ring after ring; the cell reached must have some ground
        beyond it too (not a sliver)."""
        lv = self.level
        if lv.code_at(x, y) != CODE_KILL:
            return None
        for r in range(8, int(self.ESCAPE_REACH) + 1, 8):
            ok = []
            for k in range(24):
                a = math.radians(k * 15.0)
                c, s_ = math.cos(a), math.sin(a)
                if lv.code_at(x + r * c, y + r * s_) != CODE_KILL and lv.code_at(x + (r + 24.0) * c, y + (r + 24.0) * s_) != CODE_KILL:
                    ok.append(k * 15.0)
            if ok:
                return ok[len(ok) // 2]
        return None

    def safe_spot(self, x, y, margin=100.0):
        """Stopping here is safe: no monster patrol passes within (reach + margin). A stopped hero
        is no longer piloted: it cannot dodge (death of the AI, 2026-11-08: stopped on foot waiting for the
        revive circle, a monster came to it)."""
        lv = self.level
        # nor at the edge of deadly ground: the game kills by the terrain under the nearest vertex of its grid, and a hero
        # left standing there dies when the time is up (Murloc v6.0 level 6, 2026-11-12: AI 2 held at the platform's edge,
        # x = 200.22, died 3.7 s later)
        res = lv.raster_res
        k = int(self.EDGE / res)
        i0 = int((x - lv.raster_origin[0]) / res + 0.5)
        j0 = int((y - lv.raster_origin[1]) / res + 0.5)
        win = lv.codes[max(j0 - k, 0):j0 + k + 1, max(i0 - k, 0):i0 + k + 1]
        if win.size and bool((win == CODE_KILL).any()):
            return False
        if not len(lv.haz_a):
            return True
        from slide_ai.refuges import _seg_dist
        reach = float(np.max(lv.haz_reach) + lv.hero_radius)
        d = _seg_dist(np.array([float(x)]), np.array([float(y)]), lv.haz_a, lv.haz_b)[0]
        return d > reach + margin

    FOLLOW_KEEP = 8
    EDGE = 70.0                # units: standing this close to deadly ground is not safe (safe_spot)

    def follow_level(self, x, y):
        """Goal "go back to the teammate" (co-op, too far ahead): distance field to its
        position, computed again when it has moved more than 256 units (compiled, 2 to 6 ms, done at once:
        see rescue_level)."""
        key = (int(round(x / 256.0)), int(round(y / 256.0)))
        cache = self._follow
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        from slide_ai.terrain import geodesic_field
        lv = self.level
        rect = (x - 150.0, y - 150.0, x + 150.0, y + 150.0)
        dist, direction, _, _ = geodesic_field(lv.codes, lv.raster_origin, lv.raster_res, rect,
                                               cell=lv.grid_cell, links=getattr(lv, "lane_links", None) or None)
        # the last FOLLOW_KEEP fields are kept: a teammate moving back and forth across a cell border (every 256
        # units) made the field be computed again at each crossing, and each new field resets the planner
        cache[key] = self._goal_copy(dist, direction, rect)
        if len(cache) > self.FOLLOW_KEEP:
            cache.popitem(last=False)
        return cache[key]

    def observe(self, st):
        with self.lock:
            self._check_clock(st.t)
            mons = st.monsters
            if self.paths is not None:
                self.paths.update(st.t, mons)
                mons = self.paths.others(mons)          # (the polyline monsters are not patrols)
            self.tracker.update(st.t, mons)
            self.movers.update(st.t, st.spawned)
            if self.circles is not None:
                self.circles.update(st.t, mons)
            if self.dynamic is not None:
                self.dynamic.update(st.t, st.monsters)
            self._update_blockers(st)

    def _update_meteors(self, st):
        if self.goals is not None and st.meteors is not None:
            self.goals.set_present(st.meteors)

    def _update_blockers(self, st):
        """A blocker (monster to bring down) missing from the states while the hero is very near: it is dead."""
        if not self.blocker_alive:
            return
        if st.blockers is not None:
            # the game says which clickable monsters are alive (line B of the state): nothing to guess. A monster the
            # line does not list belongs to a level no hero is on: nothing is known about it.
            for bid, alive in self._blocker_states(st):
                if bid not in self.blocker_alive:
                    continue
                if alive and not self.blocker_alive[bid]:
                    print("  monster to kill %d: alive again" % bid)
                    self.blocker_alive[bid] = True
                    self.blocker_revived(bid)
                elif not alive:
                    self.blocker_dead(bid)
                self.blocker_unseen[bid] = 0
            return
        # older map (no line B): a blocker missing from the states while the hero is close is dead
        seen = {m[0] for m in st.monsters}
        for bid, bx, by, _ in self.goals.blockers:
            if bid in seen:
                if not self.blocker_alive[bid]:
                    print("  monster to kill %d: alive again" % bid)
                self.blocker_alive[bid] = True
                self.blocker_unseen[bid] = 0
            elif abs(bx - st.x) < 1800 and abs(by - st.y) < 1800 and self.blocker_alive[bid]:
                self.blocker_unseen[bid] += 1
                if self.blocker_unseen[bid] >= 3:
                    self.blocker_dead(bid)

    def _blocker_states(self, st):
        """(id in the level data, alive) of the clickable monsters of line B. On the maps whose data has no monster ids
        (older format) the ids of the game are paired with the blockers by position, once."""
        if getattr(self.level, "ids_known", True):
            return list(st.blockers.items())
        out = []
        for gid, alive in st.blockers.items():
            if gid not in self._blocker_alias:
                pos = st.blocker_pos.get(gid)
                if pos is None or pos == (0.0, 0.0):
                    continue
                best = min(((math.hypot(bx - pos[0], by - pos[1]), b) for b, bx, by, _ in self.goals.blockers
                            if b not in self._blocker_alias.values()), default=None)
                if best is None or best[0] > 60.0:
                    continue
                self._blocker_alias[gid] = best[1]
            out.append((self._blocker_alias[gid], alive))
        return out

    def blocker_revived(self, bid):
        """The level was started again: the monster is back, and avoided again (the tracker had dropped it)."""
        k = self.tracker.index.get(bid)
        if k is not None:
            self.tracker.restore(k)

    def blocker_dead(self, bid, why=""):
        """Monster to bring down fallen (seen by this hero, or by another: why)."""
        if not self.blocker_alive.get(bid, False):
            return
        self.blocker_alive[bid] = False
        k = self.tracker.index.get(bid)
        if k is not None:          # the planner avoids it no more, and an old sighting does not bring it back
            self.tracker.ignore(k)
        print("  monster to kill %d: killed%s" % (bid, why))

    @staticmethod
    def _advance_walking_safely(env, ticks):
        """env.advance for the projection of the state to the moment the next command applies. A WALKING hero whose orders
        in flight would take it into deadly ground did not go there: the engine stops it at the edge (Murloc v6.0 level 2,
        2026-11-12: AI 1 stuck at the corner of a platform while the model, which had let it go on and erased the death,
        thought it was on the ice beyond). It is left where it was, standing."""
        if env.sliding:
            env.advance(ticks)
            return
        lock = getattr(env, "lock_until", None)
        if lock is not None and env.t < lock:
            n = min(ticks, int(math.ceil((lock - env.t) / SLIDE_PERIOD)))     # held by the game: time passes, it stays
            env.t += n * SLIDE_PERIOD
            env.next_check = env.t + 0.02
            ticks -= n
            if ticks <= 0:
                return
        if not EDGE_STOP:
            x, y, facing = env.x, env.y, env.facing
            env.advance(ticks)
            if env.dead:
                env.x, env.y, env.facing, env.walk_angle = x, y, facing, None
                env.check_x, env.check_y = x, y
                env.dead = None
                if env.level.code_kind[env.level.code_at(x, y)] == KIND_SLIDE:
                    env._apply_terrain(env.level.code_at(x, y))
            return
        # It stops at the last point it reached alive, not where it was at the state (2026-11-16, Impossible Slide: the hero walked
        # on for 0.24 s towards the edge, the projection put it back 100 units behind, standing and safe, and the planner chose from
        # there; 2.4 % of the walking decisions, several of them in the last second before a death on foot).
        x, y, facing, cx, cy = env.x, env.y, env.facing, env.check_x, env.check_y
        for k in range(ticks):
            env.advance(1)
            if env.dead:
                env.x, env.y, env.facing, env.walk_angle = x, y, facing, None
                env.check_x, env.check_y = cx, cy
                env.dead = None
                if env.level.code_kind[env.level.code_at(x, y)] == KIND_SLIDE:
                    env._apply_terrain(env.level.code_at(x, y))
                return
            if env.sliding:
                if ticks - k - 1 > 0:
                    env.advance(ticks - k - 1)       # it reached the ice: the slide goes on as before
                return
            x, y, facing, cx, cy = env.x, env.y, env.facing, env.check_x, env.check_y

    def load_state(self, st, inflight, walk_angle, t_target, freeze_end=None, lock_until=None, portal_freeze_end=None):
        """State of the game at time st.t, then projected to t_target (when the next command
        applies), playing again the commands already sent: inflight = [(moment of application, angle)].
        freeze_end: end of the freeze after a revival in co-op (the hero turns in place until then)."""
        env, lv = self.env, self.level
        self.sync_learned()
        env.lock_until = lock_until         # (held at the start of the level until then: _advance_walking_safely)
        env.freeze = max(0.0, freeze_end - st.t) if freeze_end is not None else 0.0
        env.pcool = 0.0
        if portal_freeze_end is not None:      # held by a portal it has just taken (HeroPilot.feedback)
            env.freeze = max(env.freeze, portal_freeze_end - st.t)
            env.pcool = max(0.0, portal_freeze_end + 0.5 - st.t)     # (then 0.5 s before a portal takes it again)
        # (INVUL_SLACK: the planner counts on the invulnerability for this much less than the game gives)
        env.invul = max(0.0, freeze_end + REVIVE_INVUL_EXTRA - INVUL_SLACK - st.t) if freeze_end is not None else 0.0
        with self.lock:
            self._check_clock(st.t)
            mons = st.monsters
            if self.paths is not None:
                self.paths.update(st.t, mons)
                mons = self.paths.others(mons)          # (the polyline monsters are not patrols)
            self.tracker.update(st.t, mons)
            self.movers.update(st.t, st.spawned)
            if st.fly_heights and getattr(lv, "mon_z", None) is not None:
                # the flight height of the flying monsters, as the game has it (line V): it replaces Warcraft's default
                idx = lv.__dict__.get("_id_index")
                if idx is None:
                    idx = lv.__dict__["_id_index"] = {int(i): k for k, i in enumerate(np.asarray(lv.mon_ids).tolist())}
                for mid, h in st.fly_heights.items():
                    k = idx.get(int(mid))
                    if k is not None:
                        lv.mon_z[k] = h
            self._update_blockers(st)
            self._update_meteors(st)
            pmv = getattr(lv, "portal_movers", None)
            if pmv is not None and len(pmv):
                # ends of portals carried by a patrolling monster (Alpha Slide level 3: the snowmen): where they will be
                pmv.update(st.t, st.monsters)
                env.portal_phase = dict(pmv.phase)
            else:
                env.portal_phase = {}
            env.movers = self.movers.predict()
            if self.spawn_model.spawners:
                self.spawn_model.update(self.movers.units)
                coming = self.spawn_model.predict(st.t)
                if len(coming):
                    env.movers = np.concatenate([np.asarray(env.movers, dtype=np.float64).reshape(-1, 7), coming])
            if self.paths is not None:
                self.paths.update(st.t, st.monsters)
                rows = self.paths.predict(st.t)
                if len(rows):
                    env.movers = np.concatenate([np.asarray(env.movers, dtype=np.float64).reshape(-1, 7), rows])
            if self.dynamic is not None:
                self.dynamic.update(st.t, st.monsters)
                rows = self.dynamic.predict(st.t)
                if len(rows):
                    env.movers = np.concatenate([np.asarray(env.movers, dtype=np.float64).reshape(-1, 7), rows])
            if self.circles is not None:
                self.circles.update(st.t, st.monsters)
                rows = self.circles.predict(st.t, (st.x, st.y))
                if len(rows):
                    env.movers = np.concatenate([np.asarray(env.movers, dtype=np.float64).reshape(-1, 7), rows])
            if len(self.mortars):
                if st.impacts:
                    self.mortars.observe(st.impacts)
                rows = self.mortars.rows(st.t, MORTAR_SPAN)
                if len(rows):
                    env.movers = np.concatenate([np.asarray(env.movers, dtype=np.float64).reshape(-1, 7), rows])
            env.ghosts = self.tracker.ghosts()
            if self.switches is not None:
                # a switch a hero of the level touches is on for its duration: its blocks are left out of the plans until
                # then; the game's lines Z and Y (monsters taken away, switched off) say it whoever touched it
                self.switches.watch([(h.x, h.y) for h in (st.heroes or [st]) if h.alive and h.level == st.level], st.t)
                if st.gone is not None:
                    self.switches.sync(st.gone, st.disabled or (), st.t)
                env.switched_off, env.portals_off = self.switches.off_blocks(st.t)
            if self.goals is not None:
                alive = [b for b, a in self.blocker_alive.items() if a]
                goal, glv = self.goals.choose(st.has_meteor, alive, st.x, st.y, self.team_meteor)
                if self.switches is not None and goal == GOAL_END:
                    sw = self.switches.choose(st.x, st.y, st.t)       # the blocks close the way: the switch first
                    if sw is not None:
                        goal, glv = sw
                elif self.switches is not None and goal == GOAL_METEOR:
                    # (a meteor beyond the blocks: Penguin Slide level 11, 2026-11-26, the meteor at the end of four
                    # "letters" closed by blocks; the goal "meteor" hid the switches. Only the detour to a switch is taken
                    # here: the other answers are about the finish)
                    sw = self.switches.choose(st.x, st.y, st.t)
                    if sw is not None and sw[0] == GOAL_SWITCH:
                        goal, glv = sw
                if goal == GOAL_END and self._scripted_goal is not None:
                    goal, glv = self._scripted_goal           # a trigger of the map's script opens the way: enter it first
                normal = glv
                if self.override is not None:
                    goal, glv = self.override
                if goal != self.goal and self.verbose:
                    who = getattr(self, "owner", "")
                    job = getattr(self.goals, "job", None)
                    print("  %sgoal: %s%s%s" % (who + ": " if who else "", goal,
                                                " (round trips done: %d)" % self.goals.laps if self.goals.loop else "",
                                                " [share: %s %s]" % (job[0], job[1]) if job else ""))
                    ol = getattr(self, "owner_log", None)
                    if ol is not None:          # (line G of the pilot log: tick, AI, goal)
                        ol[0].write("G %d %s %s" % (ol[1], who.replace(" ", "_"), goal))
                self.goal, self.goal_level = goal, glv
                if versions.chained(self.version) and self.override is None:
                    following = self.goals.following()
                    if following is None and goal == GOAL_END:
                        following = SURVIVE         # (the finisher slides on after the finish: it has to live there)
                    self.planner.set_goal(glv, following)
                elif versions.chained(self.version):
                    # goal imposed (rescue, going back to the teammate): once reached, the plan goes on
                    # towards the normal goal; a death just after counts (else: "suicidal rescue")
                    self.planner.set_goal(glv, normal)
                else:
                    self.planner.set_goal(glv)
            src, dst = self.tracker.p, env.patrols
            for name in ("a", "d", "speed", "pause", "travel", "cycle", "phase"):
                getattr(dst, name)[:] = getattr(src, name)
        env.x, env.y, env.facing = st.x, st.y, st.facing
        env.sliding = st.sliding
        env.t, env.next_check = st.t, st.t + 0.02
        env.check_x, env.check_y = st.x, st.y
        code = lv.code_at(st.x, st.y)
        # (-speededit / -setSlideSpeed: MEC forces this hero's slide speed and rotation on every ice; line SE)
        env.speed_cmd = getattr(st, "speed_cmd", None)
        env.rotation_cmd = getattr(st, "rotation_cmd", None)
        if code != CODE_KILL:
            # (the facing is the game's: no half turn of backward ice here, env._apply_terrain compares with the ground before)
            if lv.code_kind[code] == KIND_SLIDE and st.sliding:
                env.slide_move = float(lv.code_slide_move[code])
            env._apply_terrain(code)       # parametres de glissade / marche du sol
        # Backward ice: the game turned the hero half a turn when it came onto it (or off it, onto other ice); for SWITCH_HOLD
        # an order asking for the half turn back is ignored, by the game (control.lua) and by the model. When: between the
        # last state on the other ground and the first one on this one (The Slide Garden level 5, 2026-11-21: the AI's
        # command sent just before the reversal was applied just after it, the hero turned back into the wall)
        rev = bool(st.sliding and code != CODE_KILL and lv.code_kind[code] == KIND_SLIDE and lv.code_slide_move[code] < 0.0)
        prev = self._rev_seen
        if prev is not None and st.sliding and rev != prev[1] and 0.0 < st.t - prev[0] < 0.5:
            self._switch_t = 0.5 * (prev[0] + st.t)
        self._rev_seen = (st.t, rev)
        env.switch_until = self._switch_t + SWITCH_HOLD
        # Jump pads: MEC repeats a contact with the same monster only 1 s after the last one; a hero that comes back onto a
        # pad within that second does not jump again (Troll Slide level 6, 2026-11-25: AI 0 jumped, turned back onto the
        # pad 0.9 s later and slid into the trolls). The contacts are dated from the way between two states.
        pads = getattr(lv, "jump_pads", None)
        # jump pads that turn with a ring (slideme13 level 12): their places come from the ring's tracker, at any moment
        pad_ids = getattr(lv, "jump_pad_ids", None) or []
        if self.circles is not None and pads is not None and len(pads) and len(pad_ids) == len(pads):
            circles = self.circles
            env.pad_track = lambda times, _c=circles, _ids=pad_ids: _c.pad_positions(_ids, times)
            now = circles.pad_positions(pad_ids, [st.t])
            if now:
                pads = pads.copy()
                for k, xy in now.items():
                    pads[k, 0], pads[k, 1] = xy[0, 0], xy[0, 1]
        else:
            env.pad_track = None
        if pads is not None and len(pads):
            if self._pad_touch is None or len(self._pad_touch) != len(pads):
                self._pad_touch = np.full(len(pads), -1e18)
            prev = self._pad_prev
            low = st.fly is None or st.fly < 100.0
            if st.alive and low and prev is not None and 0.0 < st.t - prev[0] < 0.3:
                fx, fy = prev[1], prev[2]
                sx, sy = st.x - fx, st.y - fy
                l2 = sx * sx + sy * sy
                r = np.clip(((pads[:, 0] - fx) * sx + (pads[:, 1] - fy) * sy) / l2, 0.0, 1.0) if l2 > 0 else 0.0
                hit = np.hypot(fx + r * sx - pads[:, 0], fy + r * sy - pads[:, 1]) <= pads[:, 2]
                new = hit & (st.t - self._pad_touch >= 1.0)
                self._pad_touch[new] = prev[0] + (st.t - prev[0]) * (r[new] if np.ndim(r) else r)
            self._pad_prev = (st.t, st.x, st.y) if st.alive else None
            env.pad_free = self._pad_touch + 1.0
        # then the real state of the game, which is authoritative
        env.sliding = st.sliding
        env.remaining, env.turn_rate = st.remaining, st.turn_rate
        env.walk_angle = None if (st.sliding or (walk_angle is not None and walk_angle < 0)) else walk_angle
        sl = getattr(lv, "slides", None)
        env.ss, env.ss_align = -1, False
        env.ss_in = sl.entries_at(st.x, st.y) if sl is not None else frozenset()   # (already in them: not taken again)
        if sl is not None and st.sliding and st.ss_x > -99998.0:     # the hero is in a lane (static slide)
            k = sl.find(st.ss_x, st.ss_y)
            if k >= 0:
                env.ss = k
                env.slide_move = float(sl.mv[k])
                env.ss_align = bool(sl.cta[k] > 0.0 and st.remaining != 0.0
                                    and abs(angles_diff(float(sl.ang[k]), st.facing)) > ALIGNED_TOLERANCE)
        if env.relief is not None:
            if st.fly is not None:          # flight: the state of the game (Slide.ts)
                env.fly, env.speed_z, env.last_z, env.old_dz = st.fly, st.speed_z, st.last_z, st.old_dz
            else:                           # older map: on the ground, slope estimated in the hero's direction
                a = math.radians(st.facing)
                back = 2 * env.slide_move
                env.fly, env.speed_z = 0.0, 0.0
                env.last_z = env.relief.at(st.x, st.y)
                env.old_dz = env.last_z - env.relief.at(st.x - back * math.cos(a), st.y - back * math.sin(a))
            env.zpair = 0
        env.dead, env.won = None, False
        d = self.goal_level.distance_to_end(st.x, st.y)      # distance a l objectif courant
        env.prev_dist = env.best_dist = env.start_dist = d
        env.last_record_t = env.t
        # Compensation of the delay: the commands in flight, each at its moment, up to t_target
        for t_apply, angle in sorted(inflight):
            ticks = int(round((t_apply - env.t) / SLIDE_PERIOD))
            if ticks > 0:
                self._advance_walking_safely(env, ticks)
            env.order(angle)
        ticks = int(round((t_target - env.t) / SLIDE_PERIOD))
        if ticks > 0:
            self._advance_walking_safely(env, ticks)
        if lock_until is not None and not env.sliding and lock_until > env.t:
            env.freeze = max(env.freeze, lock_until - env.t)     # (the plans: no move before the hold ends)
        env.dead, env.won = None, False
        env.last_record_t = env.t


class PilotLog:
    """Pilot log (logs/pilot_*.txt): each state received (S, S1, M, N, P) and each decision (D)."""

    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, time.strftime("pilot_%Y%m%d_%H%M%S.txt"))
        # written to disk once a second (before: at each line, over 100 writes/s, at the time when
        # Warcraft was writing the state too; at most one second of log is lost if the pilot crashes)
        self.f = open(self.path, "w", encoding="utf8", buffering=1 << 16)
        self.lock = threading.Lock()
        self._flushed = time.perf_counter()

    def write(self, line):
        with self.lock:
            self.f.write(line + "\n")
            now = time.perf_counter()
            if now - self._flushed > 1.0:
                self.f.flush()
                self._flushed = now

    def state(self, st):
        for h, hs in enumerate(st.heroes or [st]):
            self.write("%s %d %.3f %.2f %.2f %.3f %.3f %.4f %d %d %d %d %d %d %d %d %d %d %d" % (
                "S" if h == 0 else "S%d" % h, hs.tick, st.recv, hs.x, hs.y, hs.facing, hs.remaining, hs.turn_rate,
                hs.sliding, hs.alive, hs.level, hs.applied_seq, hs.applied_tick, hs.session, hs.cmd_index, hs.reads,
                hs.misses, hs.has_meteor, hs.keys))
        self.write("M " + " ; ".join("%d %.1f %.1f %.1f" % m for m in st.monsters))
        lanes = ["%s%d,%d" % ("S" if h == 0 else "S%d" % h, hs.ss_x, hs.ss_y) for h, hs in enumerate(st.heroes or [st])
                 if hs.ss_x > -99998.0]
        if lanes:                          # heroes carried by a lane (static slide): x1,y1 of its entry
            self.write("Z " + " ".join(lanes))
        if st.spawned:
            self.write("N " + " ; ".join("%d %.1f %.1f %.1f" % m for m in st.spawned))
        if getattr(st, "ground", None):
            self.write("G " + " ; ".join("%d %s" % (h, c) for h, c in sorted(st.ground.items())))
        if st.perf:
            self.write("P " + " ".join("%.1f" % v for v in st.perf))

    def close(self):
        with self.lock:
            self.f.close()


class StateReader(threading.Thread):
    """Reads each state written by the game (every 60 ms), even while the planner computes,
    and passes it to the tracking of the monsters of each hero's current level."""

    def __init__(self, bridge: Bridge, brains: list, log: PilotLog | None = None):
        super().__init__(daemon=True)
        self.bridge, self.brains, self.log = bridge, brains, log      # brains[hero][level]
        self.cond = threading.Condition()
        self.latest = None
        self.count = 0
        self.stopped = False

    def run(self):
        while not self.stopped:
            st = self.bridge.poll_state(timeout=0.2)
            if st is None:
                continue
            for hs in st.heroes or [st]:
                hs.recv = st.recv
            if self.log is not None:
                self.log.state(st)
            for h, hs in enumerate(st.heroes or [st]):
                if h < len(self.brains) and hs.alive:
                    # current level, and the next one (its first monsters are often already visible)
                    for level in (hs.level, hs.level + 1):
                        brain = self.brains[h].get(level)
                        if brain is not None:
                            brain.observe(hs)
            with self.cond:
                self.latest = st
                self.count += 1
                self.cond.notify_all()

    def wait_new(self, seen, timeout):
        """The latest state, if it is more recent than number `seen`; (state, number)."""
        with self.cond:
            self.cond.wait_for(lambda: self.count != seen, timeout)
            return (self.latest if self.count != seen else None), self.count


class Brains(dict):
    """The LevelBrains of one hero (level -> LevelBrain), made when they are needed.

    Before, every level of the map was prepared for every AI before the first command (about 30 s for 3 AIs on a map
    of 13 levels, heroes held still meanwhile). Now only the level being played is made at once (0.1 to 0.3 s with
    the level in the cache of the map), and the next one in the background once the hero is past half of its level.
    A level that is not in the cache yet (a map played for the first time) is computed on the spot, several seconds:
    build_maps computes them in advance."""

    def __init__(self, map_path, planner, verbose=False):
        super().__init__()
        self.map_path, self.planner, self.verbose = map_path, planner, verbose
        self.n_levels = len(load_map(map_path, CACHE_DIR).levels)
        self.support = False            # co-op / versus: the refuges (where to wait on ice) are wanted too
        self._lock = threading.Lock()
        self._asked = set()

    def make(self, level):
        """The brain of a level, made now if it is not there yet (None: no such level)."""
        b = self.get(level)
        if b is not None or not 0 <= level < self.n_levels:
            return b
        import warnings
        with self._lock:                # (the background preload may be making this very one)
            b = self.get(level)
            if b is None:
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    b = LevelBrain(self.map_path, level, self.planner)
                b.verbose = self.verbose
                if self.support:
                    b.refuge_level()
                self[level] = b
                dt = time.perf_counter() - t0
                if self.verbose and dt > 1.0:
                    print("  level %d prepared in %.1f s" % (level, dt))
        return b

    def preload(self, level):
        """Makes the brain of a level in the background."""
        if level in self or level in self._asked or not 0 <= level < self.n_levels:
            return
        self._asked.add(level)
        threading.Thread(target=self.make, args=(level,), daemon=True).start()


def load_brains(map_path, planner, verbose, label=""):
    """Every level at once (benches and tools that want them all)."""
    brains = Brains(map_path, planner, verbose)
    for i in range(brains.n_levels):
        brains.make(i)
    return brains


from slide_ai.level import HOLD_AT_END

END_SWITCH = 48.0      # units around the finish area where the next level is already planned


class HeroPilot:
    """Piloting of a hero: planners per level, commands sent and their follow-up.

    Clock: the game time is that of the last state received, plus the time elapsed since it was read. (A
    fixed mapping PC time / game time does not hold: the game slows down at times, then
    catches up; it then sent the commands 1 to 3 s too late.) Each command carries the tick at which the
    game must apply it, on a grid of 0.09 s (one step of the planner). `lead`: smallest lead
    between the sending and that tick, increased when a command arrives late."""

    def __init__(self, index, bridge, brains, map_path, planner, log, verbose):
        self.index, self.bridge, self.brains = index, bridge, brains
        self.map_path, self.planner, self.log, self.verbose = map_path, planner, log, verbose
        self.sent = {}              # seq -> (angle, moment sent, tick of application); not seen applied yet
        self.angles = {}            # seq -> angle (for the walking angle in force)
        self.last_angle = None
        self.last_cmd = None        # the latest command sent (-1: STOP)
        self.last_target_tick = 0
        self.lead = getattr(bridge, "start_lead", 0.045)
        self.max_lead = getattr(bridge, "max_lead", 0.15)
        # after a delay the lead grows; it goes down slowly at each state on time
        self.lead_gain, self.lead_step = getattr(bridge, "lead_gain", 0.5), getattr(bridge, "lead_step", 0.005)
        self.lead_decay = getattr(bridge, "lead_decay", 0.0005)
        self.plan_ema = 0.07        # duration of a decision
        self.latency = 0.0
        self.last_alive = True
        self.deaths = 0
        self.stats = {"decisions": 0, "plan_time": 0.0, "late": 0}
        self.st = None
        self.mode = None            # "versus" (-ai race: the player against the AI) or "coop" (the AI helps the player)
        self._had_meteor = False
        self._follows = False       # following a teammate who carries a meteor past half of the way
        self._mission_levels = set()    # meteor levels where this AI is at the meteors: the leash is off from there on
        self.thrown_t = -1e9        # game time when this AI's meteor left it (thrown): the impact is awaited, standing
        self.shared_meteor = None   # level -> number of the AI that fetches the meteor (shared by the AIs, run)
        self.skill = 5              # -ai skill 1..5: below 5 the planner takes a decision a little worse than its best
        self.partner = None         # state of the player's hero
        self.profile = profiles.PROFILES["best"]    # role of this AI (slide_ai/profiles.py)
        self.team_has_guardian = False              # a "guardian" AI is on the team: it goes to the dead teammates
        self.demo = False           # -ai demo: the player's hero is played by the companion too (control.lua takes it out of
                                    # the death terrain when it is revived, as the AIs' heroes)
        self._ignored = set()                       # (hero, time of death) of the bodies left alone (not revivable)
        self.leader = None          # hero just ahead in the chain (AI 1: the player; AI 2: AI 1)
        self.leader_index = 0       # its number (0: the player)
        self._legs = {}             # loop levels: hero number -> [leg, lap] of the heroes this AI measures itself to
        self._pace = None           # elastic leash: fraction (0..1) of its full pace this AI should keep, None: free
        self.mates = []             # (number, state) of the other AIs
        self.others = []            # (player id, state) of the other human players of the game (multiplayer: line O)
        self.follow_pid = None      # player id this AI is asked to follow (-ai follow), None: its profile chooses
        self.host_pid = -1          # the host's player id (hero 0)
        self._activity = {}         # hero number -> [time it last played, x, y, level]: is that player playing (_active)
        self._pack = (None, set(), set())   # (level, players in the pack, late starters) of _pack_target
        self._safe_target = None    # (level, x, y, time) place to stand still found by _safe_goal (x None: none near)
        self._dare_prog = None      # (time, distance to the goal, goal level) of the last progress (see _dare)
        self._dare_saved = None     # (planner, margin, scenarios, since) while the margins are those of v18
        self.dares = 0
        self.holding = False
        self.waiting = False
        self._dead_since = {}       # number of the dead hero (0: player) -> time of its death
        self.freeze_end = None      # end of MEC's freeze after a revival in co-op (game time)
        self.portal_freeze_end = None   # end of the freeze of a portal just taken (game time)
        self._walk_ref = None       # (t, x, y) where the walking hero was last seen to move
        self._blocked = {}          # direction (0..15) -> time until which the planner may not start with it
        self.blockers_dead = {}     # (level, monster) -> brought down; shared by the AIs (run)
        self._still = None          # (t, x, y) since when the hero has stood where it is (on foot, not sliding)
        self._lost_slide = False    # the hero stopped sliding at the place where it stands
        self.bench_override = None
        self.fixed_ability = None   # (bench: BENCH_ABILITY)
        self.ability = 1.0
        self._every = 1
        self._level_seen, self._level_t0 = None, 0.0
        self.lock_until = None      # game time until which the game holds the hero at the start of a level (feedback)
        self._lock_ref = None       # (time, x, y, facing) of the hero when the hold began: it lasts while the hero is still
        self._rescue_key = None     # (hero, time of death) of the body the current goal goes to (set by _support)
        self._rescue_ok = set()     # bodies whose rescue has been taken up (a plan with margins, or the guard)
        self._rescue_gate = {}      # body -> (time, path distance to it) when this AI started to put the rescue off
        self._prev_support = (None, False)          # goal of the last decision that was not a rescue (and stay?)

    RESCUE_GATE_TIME = 1.5          # s: a rescue is put off for at most this long...
    RESCUE_GATE_AWAY = 400.0        # ... and while the AI is not this much further (path units) from the body than at first

    @property
    def name(self):
        if not self.mode:
            return "hero %d" % (self.index + 1)
        return "AI %d (%s)" % (self.index, self.profile.name)

    def min_lead(self):
        return getattr(self.bridge, "min_lead", 0.035)

    def feedback(self, st):
        """Delays of application (setting of the lead), commands applied, death."""
        prev = self.st
        if (prev is not None and prev.alive and st.alive
                and math.hypot(st.x - prev.x, st.y - prev.y) > 400.0):
            # moved by the game (race: brought back to the player; -duel; -gotl): the commands on the
            # way were computed for the old position
            self.sent.clear()
            self.last_target_tick = 0
            for b in list(self.brains.values()):
                b.planner.reset()
        self.st = st
        self._show_death_causes(st)
        self._learn(prev, st)
        self._watch_blocked(prev, st)
        if self._had_meteor and not st.has_meteor and st.alive and prev is not None and prev.level == st.level:
            self.thrown_t = st.t              # thrown (the monster falls when the missile arrives, about 1 s later)
        self._had_meteor = st.has_meteor
        sent = self.sent
        if st.applied_seq in sent:
            late = (st.applied_tick - sent[st.applied_seq][2]) * TICK
            if late > getattr(self.bridge, "late_tolerance", 0.0):
                self.lead = min(self.max_lead, self.lead + self.lead_gain * late + self.lead_step)
                self.stats["late"] += 1
            else:
                self.lead = max(self.min_lead(), self.lead - self.lead_decay)
        if hasattr(self.bridge, "lead_excess"):
            # (0.04 of the excess per state, not 0.01: from the start lead of the keys, 0.3 s, down to 0.15 s in about 2 s
            # instead of 9. Every game began with a lead of 0.2 to 0.3 s for its first 9 s, the commands decided that much
            # earlier on older states, and the deaths of the first seconds piled up there: Ninja Escape level 0 and
            # slideme9 level 0, 2026-11-26. A late command still raises the lead at once.)
            self.lead = max(self.min_lead(), self.lead - 0.04 * self.bridge.lead_excess())
        for s in [s for s in sent if s <= st.applied_seq or st.t - sent[s][2] * TICK > 0.5]:
            del sent[s]
        if not self.last_alive and st.alive:
            # Back to life (revived, or back at the start): it stands, with no order. The order the game applied last is the
            # one of the previous life, and the projection made the hero walk on with it at once (TRYHARD, -ai race,
            # 2026-11-17: the AIs, back at the start of level 1, were taken 40 to 70 units further than they were, and died on
            # the first patrol again and again, 10 deaths in 60 s).
            self.angles[st.applied_seq] = -1.0
            self.last_angle = None
            self.last_cmd = None
            self.sent.clear()
            self.last_target_tick = 0
        if (not self.last_alive and st.alive and self.mode == "coop" and prev is not None
                and math.hypot(st.x - prev.x, st.y - prev.y) < 250.0):
            # revived in place by a circle: MEC keeps it 1.4 s without sliding (it can turn); the
            # planner did not know, believed every course lost and turned the hero towards 0 deg
            # (2026-11-08: AI 1 died again 4 times at the same corner of level 5). The state shows it alive at most
            # 0.04 s after the revival.
            self.freeze_end = st.t + self.REVIVE_FREEZE - 0.04
            self.sent.clear()
            self.last_target_tick = 0
            for b in list(self.brains.values()):
                b.planner.reset()
        if prev is not None and prev.alive and st.alive and math.hypot(st.x - prev.x, st.y - prev.y) > 150.0:
            # carried by a portal (portals.portal_table: it stands on where one sends the hero): MEC holds it there
            # freezeDuration s (PortalMob.activate). The planner knew only the freeze of a revival: its plans moved the hero
            # at once, and the start of the plan on the landing (fast_planner.PORTAL_START_GRACE) counted from too early.
            b = self.brains.get(st.level)
            pt = getattr(b.level, "portal_table", None) if b is not None else None
            if pt is not None and len(pt):
                pmv = getattr(b.level, "portal_movers", None)
                dest = [(q, row[2], row[3]) for q, row in enumerate(pt)]
                if pmv is not None and len(pmv):        # (a destination carried by a patrolling monster: where it is)
                    dest += [(r[0],) + pmv.position(r, st.t, pmv.phase[r[7]]) for r in pmv.rows
                             if r[1] == 1 and r[7] in pmv.phase]
                for q, dx, dy in dest:
                    row = pt[q]
                    if math.hypot(st.x - dx, st.y - dy) < 40.0 and row[6] > 0.0:
                        self.portal_freeze_end = st.t - 0.03 + float(row[6])
                        break
        # The player's hero (played by the companion in a demo) is held only when the game moves it to the start of the level
        # (Impossible Slide 2026-11-18: held 1.14 s after a jump of 5300 units; when it walks into the next level, not at
        # all). Taken as held all the same, it walked on with the orders of before while the pilot waited, and died at the
        # start of levels 6 and 7. The AIs' heroes are held at every change of level (1.0 to 1.2 s, even after 57 units).
        if (LEVEL_LOCK > 0 and self.mode is not None and prev is not None and st.alive and prev.level != st.level
                and st.level >= 0 and not st.sliding
                and (self.index != 0 or math.hypot(st.x - prev.x, st.y - prev.y) > self.LOCK_JUMP)):
            # Moved to the start of the next level: the game holds an AI's hero there for 1.08 to 1.20 s (it neither turns nor
            # moves; 62 of the 66 level starts of the logs of 2026-11-16; not the player's). The pilot did not know: it planned
            # from places the hero had not reached, the order in force when the hold ended was a leftover of those, and the
            # "does not move" watch had forbidden the way out for 2.5 s meanwhile (AI 3, start of level 3: 1084 units walked
            # for 558). The hero is taken as frozen until then, and the watch is off.
            self.lock_until = st.t + LEVEL_LOCK
            self._lock_ref = (st.t, st.x, st.y, st.facing)
            self._blocked.clear()
            self._walk_ref = None
            self.sent.clear()
            self.last_target_tick = 0
            for b in list(self.brains.values()):
                b.planner.reset()
        elif self._lock_ref is not None:
            # Some holds last longer (Impossible Slide 2026-11-18: 1.9 s at the start of level 3, 2.3 s at the start of level 7,
            # where two AIs died on the start platform 3.1 s in, with the orders the pilot had given once it took them free).
            # A held hero neither moves nor turns: as long as it has done neither, the hold goes on (LEVEL_LOCK_MAX at most).
            t0, x0, y0, f0 = self._lock_ref
            still = (st.alive and not st.sliding and math.hypot(st.x - x0, st.y - y0) < 1.0
                     and abs((st.facing - f0 + 180.0) % 360.0 - 180.0) < 0.5)
            if not still or st.t > t0 + LEVEL_LOCK_MAX:
                self._lock_ref = None
            elif self.lock_until is not None and st.t > self.lock_until - 0.1:
                self.lock_until = st.t + 0.15
        if self.last_alive and not st.alive:
            self.deaths += 1
            sent.clear()
            self.last_target_tick = 0
            for b in list(self.brains.values()):
                b.planner.reset()
            if self.verbose:
                print("  %s: death (%d) at (%.0f, %.0f)" % (self.name, self.deaths, st.x, st.y))
        self.last_alive = st.alive

    _SEEN_DEATHS = set()        # (x, y, cause) already shown (shared by the heroes)

    def _show_death_causes(self, st):
        """The cause of a death as the map records it (line X): shown once, by the hero that died there."""
        for pid, x, y, cause in getattr(st, "deaths", ()) or ():
            key = (pid, x, y, cause)
            if key in HeroPilot._SEEN_DEATHS:
                continue
            HeroPilot._SEEN_DEATHS.add(key)
            if len(HeroPilot._SEEN_DEATHS) > 400:
                HeroPilot._SEEN_DEATHS.clear()
            msg = "  death at (%d, %d), player %d: %s" % (x, y, pid, cause)
            if self.verbose and self.index == 1:          # (one hero speaks for all: the line is the same in every state)
                print(msg)
            if self.log is not None and self.index == 1:
                self.log.write("X %d %d %d %s" % (pid, x, y, cause))

    STAND_DEATH = 0.25         # s: a walking hero that dies after standing this long, with no monster near, died of the ground
    STAND_ON_ICE = 0.6         # s: ... a hero that stopped sliding on ground the model calls ice, and stays, is on deadly ground
    LEARN_GAP = 0.11           # s: learning only from states this close together (usual: 0.06 to 0.08 s; slow disk: 0.12+)

    def _learn(self, prev, st):
        """Learns from the heroes' own fate where the terrain model is wrong (see LEARNED): a hero that stood on foot and
        died with no monster near, or stopped sliding on 'ice' and could not move on, was standing on deadly ground."""
        still = self._still
        # Only from states close together: when the disk is slow the game spaces its states (up to 250 ms), the monster that
        # killed the hero has moved on by the next one, and a death by a monster passed for a death by the ground (Impossible
        # Slide level 4, 2026-11-18: a safe spot of the meteor platform became deadly for the rest of the game).
        dense = prev is not None and st.t - prev.t <= self.LEARN_GAP
        if dense and prev.alive and not st.alive and still is not None and not prev.sliding \
                and prev.t - still[0] >= self.STAND_DEATH and prev.level == st.level:
            brain = self.brains.get(st.level)
            near = min((math.hypot(m[1] - prev.x, m[2] - prev.y) for m in list(st.monsters) + list(st.spawned)), default=1e9)
            if brain is not None and near > 150.0 and brain.level.code_at(prev.x, prev.y) != CODE_KILL:
                if brain.learn_deadly(prev.x, prev.y) and self.verbose:
                    print("  %s: died standing at (%.0f, %.0f) on ground the model calls safe: deadly from now on" % (
                        self.name, prev.x, prev.y))
        if not st.alive or st.sliding:
            self._still = None
            self._lost_slide = False
            return
        if prev is not None and prev.alive and prev.sliding:
            self._lost_slide = True                   # (it was sliding a moment ago, and now it is not)
        if still is None or math.hypot(st.x - still[1], st.y - still[2]) > 8.0:
            self._still = (st.t, st.x, st.y)
            if still is not None:
                self._lost_slide = False
        elif self._lost_slide and st.t - still[0] >= self.STAND_ON_ICE and dense:
            brain = self.brains.get(st.level)
            if brain is not None:
                lv = brain.level
                code = lv.code_at(st.x, st.y)
                if (code != CODE_KILL and lv.code_kind[code] == KIND_SLIDE and not brain.ground_near(st.x, st.y, 60.0, KIND_WALK)
                        and brain.learn_deadly(st.x, st.y) and self.verbose):
                    print("  %s: stopped sliding at (%.0f, %.0f), ground the model calls ice: deadly from now on" % (
                        self.name, st.x, st.y))
            self._lost_slide = False

    BLOCKED_AFTER = 0.40       # s: a walking hero that has not moved for this long under a move order is stuck
    BLOCKED_FOR = 2.5          # s: the direction it was pushing in (and its neighbours) is not tried again for this long
    BLOCKED_MOVE = 6.0         # units: moved less than this since the reference position = has not moved

    def _watch_blocked(self, prev, st):
        """A walking hero ordered to go somewhere that the engine does not let it reach (the edge of the deadly ground: it
        stops there) stays put, while the planner, whose model lets it go on, orders the same direction again and again:
        Murloc v6.0 level 2, 2026-11-12, AI 1 stood for 2 s at the corner of the platform until the ground killed it. The
        direction ordered while it does not move is forbidden to the planner for a while."""
        # the order the game applied last (not the last one that moved: a hero that was told to STOP stands, it is not stuck;
        # 2026-11-12: every waiting hero forbade its own heading for 2.5 s after 0.4 s of standing, and then wandered)
        cmd = self.angles.get(st.applied_seq, self.last_cmd)
        if self.lock_until is not None and st.t < self.lock_until + 0.3:
            self._walk_ref = None       # (held by the game at the start of the level: not stuck)
            return
        if (not st.alive or st.sliding or self.holding or cmd is None or cmd < 0 or not self.sent):
            self._walk_ref = None
            return
        ref = self._walk_ref
        if ref is None or math.hypot(st.x - ref[1], st.y - ref[2]) > self.BLOCKED_MOVE:
            self._walk_ref = (st.t, st.x, st.y)
            return
        if st.t - ref[0] >= self.BLOCKED_AFTER:
            d = int(round(cmd / 22.5)) % 16
            until = st.t + self.BLOCKED_FOR
            for k in (d - 1, d, d + 1):
                self._blocked[k % 16] = until
            self._walk_ref = (st.t, st.x, st.y)
            if self.verbose:
                print("  %s: walking hero does not move (direction %.0f): not tried again for %.1f s" % (
                    self.name, cmd, self.BLOCKED_FOR))

    def _ability(self, st, brain):
        """0 (weak) .. 1 (full means) of this AI now: see SKILL_START. Time is counted from the arrival on the level."""
        if self.fixed_ability is not None:
            return self.fixed_ability
        start = SKILL_START.get(self.skill, 1.0)
        if start >= 1.0:
            return 1.0
        if self._level_seen != st.level:
            self._level_seen, self._level_t0 = st.level, st.t
        length = brain.level.path_length
        speed = max(float(np.max(brain.level.code_slide_move)) / SLIDE_PERIOD, 200.0)
        par = max(SKILL_PAR_MIN, length / speed) if math.isfinite(length) else 60.0
        r = (st.t - self._level_t0 - SKILL_HOLD * par) / ((SKILL_FULL - SKILL_HOLD) * par)
        return start + (1.0 - start) * min(max(r, 0.0), 1.0)

    def _forbidden(self, st):
        now = st.t
        for k in [k for k, u in self._blocked.items() if u <= now]:
            del self._blocked[k]
        return tuple(self._blocked) if (self._blocked and not st.sliding) else ()

    def plan(self, st, latest):
        """(see _plan) In real time: a goal field being made is not waited for (goals.REALTIME)."""
        goals_mod.REALTIME.on = True
        try:
            return self._plan(st, latest)
        finally:
            goals_mod.REALTIME.on = False

    def _plan(self, st, latest):
        """Computes the decision for the next step of 0.09 s (without sending it), or None if it is already
        taken. May run in a thread of its own (one hero per thread, compiled computation without the lock of Python)."""
        if not st.alive or st.level < 0:
            return None
        brain = self.brains.get(st.level)
        if brain is None:
            make = getattr(self.brains, "make", None)
            brain = make(st.level) if make is not None else None
            if brain is None:
                return None
        preload = getattr(self.brains, "preload", None)
        if preload is not None and st.level + 1 not in self.brains:
            # next level, in the background, once the hero is past half of this one
            total, left = brain.level.path_length, brain.level.distance_to_end(st.x, st.y)
            if not (math.isfinite(total) and math.isfinite(left)) or left < 0.5 * total:
                preload(st.level + 1)
        ability = self._ability(st, brain)
        self.ability = ability
        brain.planner.skill_tol = SKILL_TOL_WEAK * (1.0 - ability)
        brain.planner.foresight = int(round(SKILL_SIGHT_WEAK + (brain.planner.horizon - SKILL_SIGHT_WEAK) * ability))
        # slow hands: steps between two decisions, drawn between the two whole numbers around the value (a smooth scale)
        # (power 1.5: near the top of the scale a slow decision is rare; bench of 2026-11-16, fixed abilities: 0.75 with a
        # straight scale died 10 times as much as 1)
        self._every = int(1.0 + (SKILL_EVERY_WEAK - 1) * (1.0 - ability) ** 1.5 + random.random()) if ability < 1.0 else 1
        brain.planner.hold_first = self._every
        if self.mode == "coop" and brain.goals is not None and brain.goals.active:
            self._meteor_team(st, brain)
        if getattr(brain.level, "scripted", None):
            heroes = [st, self.partner] + [m for _, m in self.mates]
            brain.sync_scripted([(h.x, h.y) for h in heroes if h is not None and h.alive and h.level == st.level], st.session)
        support = self._support(st, brain)
        if self.bench_override is not None:         # (bench.py: a goal given from outside, e.g. a body to reach)
            support = self.bench_override(st, brain)
        if support == "hold":
            # wait on foot: a stop order (by file), then no command until it goes on
            if not self.holding:
                self.holding = True
                self.sent.clear()
                self.last_target_tick = 0
                if hasattr(self.bridge, "send_hold"):
                    self.bridge.send_hold(self.index, latest)
            return None
        self.holding = False
        stay = support == "stay"
        if support == "stay":
            support = None
        if self.mode == "coop" and brain.goals is not None and brain.goals.active:
            # monster brought down seen by another hero: each brain saw it only from near
            for bid in list(brain.blocker_alive):
                if self.blockers_dead.get((st.level, bid)):
                    with brain.lock:
                        brain.blocker_dead(bid, " (seen by a teammate)")
        # In the finish area (or very near), the level is over for the planner: every
        # direction is as good and the hero hesitated (on the platform, up to walking onto deadly ground
        # if the game was slow to let it pass). The next level is aimed at already.
        x0, y0, x1, y1 = brain.level.end_region
        following = self.brains.get(st.level + 1)
        # (only without a player to help: in co-op / race the AI does not finish before the player and must not aim at the
        # next level; on the platform it went towards it instead of going to rescue the player)
        if self.mode is None and support is None and following is not None \
                and x0 - END_SWITCH <= st.x <= x1 + END_SWITCH \
                and y0 - END_SWITCH <= st.y <= y1 + END_SWITCH:
            brain = following
        t0 = time.perf_counter()
        now_game = latest.t + min(max(t0 - latest.recv, 0.0), 0.35)
        target_tick = int(math.ceil((now_game + self.plan_ema + self.lead) / TICK / GRID_TICKS)) * GRID_TICKS
        every = self._every                                 # (slow hands: -ai skill)
        if self.last_target_tick and target_tick <= self.last_target_tick + (every - 1) * GRID_TICKS:
            # A single decision per step of 0.09 s: a more recent state is awaited to decide the
            # next step as late as possible (less computing, and the freshest decision possible).
            return None
        inflight = [(max(tk * TICK, now_game), a) for a, w, tk in self.sent.values()]
        t_target = target_tick * TICK
        self.latency = t_target - st.t
        last_angle = self.last_angle
        frozen = self.freeze_end if (self.freeze_end is not None
                                     and self.freeze_end + REVIVE_INVUL_EXTRA > t_target) else None
        nd = brain.env.cfg.n_directions

        def decide_with(sup, stay_now):
            """The first action of the best plan for the goal `sup` (override of the pilot, None: the normal goal)."""
            brain.override = sup
            brain.planner.stay_bonus = 5e5 if stay_now else 0.0
            brain.owner = self.name           # (goal changes are printed with the AI's name)
            brain.owner_log = (self.log, st.tick) if self.log is not None else None
            # the player's hero played by the companion (demo): MEC handles its contacts after a trip through the network,
            # the teleports come about 30 units later than for the AIs' heroes (6 games of 2026-11-26: last state before a
            # teleport 53 units from the trigger on average, 84 for the AIs). slideme11 level 7: AI 0 aimed at the edge of a
            # teleporter's reach (80) and hit the wall behind it before the teleport came
            brain.env.portal_lag = self.PLAYER_PORTAL_LAG if (self.index == 0 and self.demo) else 0.0
            brain.load_state(st, inflight, self.angles.get(st.applied_seq, last_angle), t_target, frozen,
                             lock_until=self.lock_until if (self.lock_until is not None and self.lock_until > st.t) else None,
                             portal_freeze_end=self.portal_freeze_end if (self.portal_freeze_end is not None
                                                                          and self.portal_freeze_end > st.t) else None)
            pl = brain.planner
            speed = brain.env.slide_move / SLIDE_PERIOD
            # elastic leash: a fraction of the distance the hero would cover over the horizon at full pace
            pl.pace = (max(self._pace, self.PACE_MIN) * pl.horizon * pl.step_time * speed
                       if self._pace is not None and sup is None and not stay_now and st.sliding else None)
            pl.mates = self._others_nearby(st, speed)
            if self.mode == "coop" and brain.goals is not None and brain.goals.active:
                for bid, alive in brain.blocker_alive.items():
                    if alive and self.blockers_dead.get((st.level, bid)) and brain.blocker_unseen.get(bid, 0) == 0:
                        self.blockers_dead[(st.level, bid)] = False         # seen alive again (level restarted)
                    elif not alive:
                        self.blockers_dead[(st.level, bid)] = True
            pl.forbid = self._forbidden(st)
            escape = None if st.sliding else brain.escape_angle(st.x, st.y)
            if escape is not None:
                # A walking hero standing on deadly ground: every plan of the planner dies at the first step (the model kills at
                # once, the game after timeToKill: 2 s on Continental Slide and Murloc v6.0), so it chose at random and the hero
                # stood there until it died (6 of the 42 deaths of the Continental log, 2026-11-12). Walk out, the nearest way.
                return int(round(escape / (360.0 / nd))) % nd, True
            a = pl.act(brain.env, last_dir=None if last_angle is None or last_angle < 0 else int(round(last_angle / 22.5)) % nd)
            return a, bool(pl.used_margin) and float(np.max(pl.last_values)) > -1e6

        self._dare(st, brain, support is None and not stay)
        action, safe = decide_with(support, stay)
        key = self._rescue_key if isinstance(support, tuple) else None
        if key is None:
            self._rescue_gate.clear()
            self._rescue_ok.clear()
            self._prev_support = (support, stay)
        elif RESCUE_GATE and key not in self._rescue_ok:
            # A teammate just died (2026-11-16: the AIs died 1.4 to 1.6 times more often while the player was dead, most in the
            # first 3 s). The new goal is taken once a plan towards it survives WITH the margins; until then the AI goes on with
            # what it was doing, if that is safe with the margins. Guard: at most RESCUE_GATE_TIME, and never more than
            # RESCUE_GATE_AWAY path units further from the body than when it started waiting.
            d_now = support[1].distance_to_end(st.x, st.y)
            g = self._rescue_gate.setdefault(key, (st.t, d_now))
            over = st.t - g[0] > self.RESCUE_GATE_TIME or (
                math.isfinite(d_now) and math.isfinite(g[1]) and d_now > g[1] + self.RESCUE_GATE_AWAY)
            if safe or over:
                self._rescue_ok.add(key)
            else:
                alt, alt_stay = self._prev_support
                a2, safe2 = decide_with(alt, alt_stay)
                if safe2:
                    action, support = a2, alt
                    self.stats["gated"] = self.stats.get("gated", 0) + 1
                else:
                    self._rescue_ok.add(key)            # (nothing safer to do: the rescue then)
        angle = -1.0 if action == nd else action * 360.0 / nd        # -1: STOP (walking hero)
        env = brain.env
        if angle >= 0.0 and env.sliding and getattr(env, "ss", -1) < 0:
            # never a half turn: the game would turn the hero either way (physics.MAX_ORDER_TURN); the facing is the one
            # projected to when the command applies, the side the one the model turns to
            r = (angle % 360.0) - (env.facing % 360.0)
            r = r + 360.0 if r < -180.0 else (r - 360.0 if r > 180.0 else r)
            if abs(r) > MAX_ORDER_TURN:
                angle = (env.facing + bounded_turn(r)) % 360.0
        dt = time.perf_counter() - t0
        self.plan_ema = 0.8 * self.plan_ema + 0.2 * dt
        self.stats["plan_time"] += dt
        self.stats["decisions"] += 1
        return st, brain, angle, target_tick, t_target, now_game, dt

    def decide(self, st, latest, seq, fresh):
        """A decision for the next step of 0.09 s, if it is not already taken. Returns True if a
        command left (seq used)."""
        p = self.plan(st, latest)
        return p is not None and self.commit(p, seq, fresh)

    def commit(self, p, seq, fresh):
        """Sends the decision computed by plan() (always from the main thread: the 4 keys of a
        command must not mix with those of another hero)."""
        st, brain, angle, target_tick, t_target, now_game, dt = p
        kwargs = {"hero": self.index} if self.index else {}
        if self.bridge.send(seq, angle, fresh.session, fresh.cmd_index, target_tick, **kwargs) is not False:
            self.sent[seq] = (angle, time.perf_counter(), target_tick)
        self.last_target_tick = target_tick
        if self.log is not None:
            e = brain.env
            lv = getattr(brain.planner, "last_values", None)
            self.log.write("D %d %d %.2f %.3f %.3f %.2f %.2f %.3f %d %.1f %.4f %.4f %.1f %d" % (
                st.tick, seq, angle, t_target, now_game, e.x, e.y, e.facing, brain.planner.used_margin,
                float(np.max(lv)) if lv is not None else 0.0, self.lead, dt, len(self.sent), self.index))
        self.angles[seq] = angle
        self.last_cmd = angle
        if len(self.angles) > 200:
            del self.angles[min(self.angles)]
        if angle >= 0:
            self.last_angle = angle              # (a STOP does not change the direction we were going)
        return True

    # co-op leash (the band comes from the profile, slide_ai/profiles.py): an "ahead" AI goes back to the hero it
    # follows (the player, or the AI in front of it in the chain) when it is more than `far` ahead of it, waits
    # between `go` and `far` once it has started waiting, and moves on below `go`. The guardian does the opposite,
    # behind the player.
    BEHIND_BACK = 1500.0       # guardian: this far ahead of the player (path units), it goes back to it
    # Elastic leash (2026-11-11). Between `go` and `far` ahead of the hero it follows, an AI used to run flat out, and
    # past `far` it made a U-turn on the ice (momentum lost, back turned to the monsters) to come back. Now:
    #   below `go`            free;
    #   from `go` to `far`    it slows down, the more the further ahead (the planner is asked for a fraction of its
    #                         pace: it weaves along the corridor instead of going straight, slide_ai/fast_planner.py);
    #   past `far`            it waits where it is (circles in a refuge on ice, stands still on foot) until the other
    #                         is back within `go`;
    #   past BACK_FACTOR x `far` (the other went backwards, or was moved): it goes back, as before.
    BACK_FACTOR = 1.5
    PACE_MIN = 0.25            # slowest pace asked on ice (below, the hero would hover in place among the monsters)
    GUARD_PACE_FROM = 0.5      # guardian: slows down from this fraction of `far` ahead of the player
    JOIN_STAND = 220.0                         # units: this close to a body (on foot), wait standing for its circle
    CIRCLE_DELAY = 1.3                         # MEC: the revive circle appears 1.3 s after the death
    REVIVE_FREEZE = 1.4                        # MEC (COOP_REVIVE_FREEZE_DURATION): revived, no sliding for 1.4 s
    LOCK_JUMP = 250.0                          # units: a hero moved this far at a level change was put at the start (held)
    PASS_PATH = 800.0                          # an AI dead within 800 path units: rescued on the way
    NEAR_RESCUE = 1200.0                       # demo: the player's hero (played) rescues the AIs dead within this, of path

    FOLLOW_STICKY = 1.3        # a carrier already followed stays followed a bit before the middle (no flicker)
    IMPACT_WAIT = 2.0          # s: after a throw, wait standing for the monster to fall before going for another meteor
    # path units: "in the throw zone / on the meteor" (the cells of the goal are at 0). It was 48: the AI stopped 48 units
    # from the zone and waited, out of the range of the throw (Murloc v6.0 level 6, 2026-11-12: 593 units from a monster
    # the game throws at within 590, 7 s planted on the platform). Half a cell of the distance grid is enough.
    ZONE_SLACK = 10.0

    def _meteor_team(self, st, brain):
        """Meteor level (a monster to bring down with a meteor), co-op. brain.team_meteor = True: this AI does not fetch a
        meteor but follows a teammate who carries one to the throw platform. A teammate counts once he is past half of the
        way between the meteors and the throw platform (path distances: nearer the platform than the meteors); before
        that, every AI without a meteor goes for its own. (Rules of the player, 2026-11-09.)"""
        goals = brain.goals
        alive = [b for b, a in brain.blocker_alive.items() if a]
        fm = goals.meteor_field(alive) if GOAL_METEOR in goals.levels else None
        fts = [goals.throw_level(b, alive) for b in alive]
        follow = False
        if fm is not None and fts:
            for h in [self.partner] + [m for _, m in self.mates]:
                if h is None or not h.alive or h.level != st.level or not h.has_meteor:
                    continue
                d_m = fm.distance_to_end(h.x, h.y)
                d_t = min(f.distance_to_end(h.x, h.y) for f in fts)
                if not math.isfinite(d_t):
                    continue
                if d_t < (self.FOLLOW_STICKY if self._follows else 1.0) * (d_m if math.isfinite(d_m) else 1e12):
                    follow = True
        self._follows = follow
        brain.team_meteor = follow
        # The work is shared (2026-11-16): every AI works out the same shares from the same state, so they agree without
        # talking: a hero that carries a meteor takes a monster, the nearest one that still needs one; the others take one
        # meteor each, as long as monsters are left without a carrier; those in excess wait at the throw platform.
        team = [(0, self.partner, False)] + [(j, m, True) for j, m in self.mates] + [(self.index, st, True)]
        heroes = [(j, h.x, h.y, bool(h.has_meteor), ai) for j, h, ai in team
                  if h is not None and h.alive and h.level == st.level]
        # (a carrier will throw soon: the fields of the level after that monster are made beforehand, in a thread)
        for j, h, ai in team:
            if h is not None and h.alive and h.level == st.level and h.has_meteor and len(alive) > 1:
                tgt = min(goals.blockers, key=lambda bb: math.hypot(bb[1] - h.x, bb[2] - h.y) if bb[0] in alive else 1e18)
                goals.prewarm([b for b in alive if b != tgt[0]])
        past_half = {}
        for j, h, ai in team:
            if h is None or not h.alive or h.level != st.level or not h.has_meteor or fm is None or not fts:
                continue
            d_m = fm.distance_to_end(h.x, h.y)
            d_t = min(f.distance_to_end(h.x, h.y) for f in fts)
            past_half[j] = math.isfinite(d_t) and d_t < (d_m if math.isfinite(d_m) else 1e12)
        by_id = dict(zip(alive, fts))
        with _SHARE_LOCK:
            sticky = self.shared_meteor.setdefault(("jobs", st.level), {}) if self.shared_meteor is not None else {}
            jobs = share_meteor_work(heroes, alive, goals.hits, [tuple(m) for m in goals.good_meteors(alive, goals.present_meteors())],
                                     lambda b, x, y: by_id[b].distance_to_end(x, y), sticky,
                                     counts=lambda n: past_half.get(n, False), spots=goals.good_meteors(alive, goals.live_spots(alive)))
            sticky.clear()
            sticky.update(jobs)
        job = jobs.get(self.index)
        if job is not None and job[0] == "spare":
            job = ("wait", None) if follow else ("meteor", job[1])
        goals.job = job
        if job is not None:
            brain.team_meteor = job[0] == "wait"

    def _at_meteors(self, st, brain):
        """Until the AI is nearer to the meteors than to any other player, the usual leash applies (the team goes to the
        meteors together); from then on, the meteor rules (player's request, 2026-11-09). Straight-line distances."""
        mets = brain.goals.present_meteors()
        if not len(mets):               # none lies on the ground: nothing to be at (the leash goes on)
            return False
        d_m = float(np.min(np.hypot(mets[:, 0] - st.x, mets[:, 1] - st.y)))
        others = [h for h in [self.partner] + [m for _, m in self.mates]
                  if h is not None and h.alive and h.level == st.level]
        return not others or d_m < min(math.hypot(h.x - st.x, h.y - st.y) for h in others)

    def _rescue_target(self, st, brain, near_only=False):
        """Dead hero to go and rescue (co-op): (number, state, time of its death) or None. The player first,
        unless another dead AI is much nearer (path distance): within PASS_PATH and nearer than
        the player (rescued on the way), or within half of the way to the player (2026-11-08: player teleported 11,000 units
        of path away, the AI left AI 2 dead 450 units away for 20 s of travel; rescuing it first makes two
        rescuers, and keeps MEC from restarting the level if the last AI dies on the way).
        near_only: only a teammate lying within NEAR_RESCUE of path (the player's hero played by the companion in a demo)."""
        cands = [(0, self.partner)] + list(self.mates)
        if not near_only:
            cands += [(100 + pid, hs) for pid, hs in self.others]     # (the other human players, multiplayer)
        for k, hs in cands:
            if hs is None or hs.alive or hs.level != st.level:
                self._dead_since.pop(k, None)
            elif k not in self._dead_since:
                self._dead_since[k] = hs.t
        dead = [(k, hs) for k, hs in cands if k in self._dead_since]
        # A body in a zone where nobody can revive it is left alone (the player's: the same test as MEC's way out of the
        # death terrain; a rescuer going there only dies: 2026-11-09)
        usable = []
        for k, hs in dead:
            # (the player's hero is left where MEC revives it, unless the companion plays it: demo, 2026-11-26, slideme2
            # level 0: AI 0 lay 70 units inside the death terrain and nobody went for it)
            if brain.revivable(hs.x, hs.y, mec_moves_out=(k >= 100 or (k == 0 and not self.demo))):
                usable.append((k, hs))
            elif (k, self._dead_since[k]) not in self._ignored:
                self._ignored.add((k, self._dead_since[k]))
                if self.verbose:
                    print("  %s: %s lies where it cannot be revived (%.0f, %.0f): ignored" % (
                        self.name, self._who_name(k), hs.x, hs.y))
        dead = usable
        if not dead:
            return None
        dist = {}
        reach = []
        for k, hs in dead:              # path distance (compiled computation of a few ms, kept per cell)
            d = brain.rescue_level(hs.x, hs.y)[0].distance_to_end(st.x, st.y)
            straight = math.hypot(hs.x - st.x, hs.y - st.y)
            if not math.isfinite(d) and straight > self.UNREACHABLE_NEAR:
                # No way from here to the body (one-way teleporters: slideme11 level 7, 2026-11-26, AI 0 lay at the foot of
                # a lane only the start of the level leads to; AIs 1 and 2, on the far side of the teleporters, "rescued"
                # it for 48 s with no field to follow, wandering, instead of going on to the finish)
                continue
            dist[k] = d if math.isfinite(d) else straight * 3.0
            reach.append((k, hs))
        dead = reach
        if not dead:
            return None
        # the players (the host, and the other human players): the nearest one along the course
        humans = sorted(((dist[k], k, hs) for k, hs in dead if k == 0 or k >= 100), key=lambda a: a[0])
        pk = humans[0][1] if humans else 0
        player = [humans[0][2]] if humans else []
        if humans:
            dist[0] = dist[pk]
        mates = sorted(((dist[k], k, hs) for k, hs in dead if 0 < k < 100), key=lambda a: a[0])
        # The guardian goes to every dead teammate. The others (the rusher dies often, rescuing it would put the
        # best AI at risk again and again) only to one that is on the way, unless there is no guardian on the team.
        if near_only:
            return (mates[0][1], mates[0][2], self._dead_since[mates[0][1]]) if mates and mates[0][0] < self.NEAR_RESCUE                 else None
        full = self.profile.rescues == "all" or not self.team_has_guardian
        on_the_way = bool(mates) and mates[0][0] < self.PASS_PATH
        if mates and player:
            take_mate = (on_the_way and mates[0][0] < dist[0]) or (full and mates[0][0] * 2.0 < dist[0])
        else:
            take_mate = bool(mates) and (full or on_the_way)
        if take_mate:
            _, k, hs = mates[0]
        elif player:
            k, hs = pk, player[0]
        else:
            return None
        return k, hs, self._dead_since[k]

    @staticmethod
    def _who_name(k):
        return "the player" if k == 0 else ("player %d" % (k - 100 + 1) if k >= 100 else "AI %d" % k)

    PLAYER_PORTAL_LAG = 35.0   # units: a portal is that much smaller for the player's hero played in a demo
    UNREACHABLE_NEAR = 600.0   # a dead hero with no way to it from here is still gone for when this near (gaps of the field)
    CROWD_RANGE = 700.0        # other heroes further than this are not given to the planner

    def _others_nearby(self, st, speed):
        """Heroes this AI keeps its distance from on the ice (rows x, y, vx, vy for the planner, None: nobody): the
        player, and the AIs of lower number (if each of two AIs avoided the other, both would swerve the same way).
        Their move over the next second is taken straight, at the slide speed of this ground."""
        if not st.sliding:
            return None
        rows = []
        for j, hs in [(0, self.partner)] + [m for m in self.mates if m[0] < self.index] + \
                [(100 + pid, o) for pid, o in self.others]:
            if hs is None or not hs.alive or hs.level != st.level:
                continue
            if abs(hs.x - st.x) > self.CROWD_RANGE or abs(hs.y - st.y) > self.CROWD_RANGE:
                continue
            v = speed if hs.sliding else 0.0
            a = math.radians(hs.facing)
            rows.append((hs.x, hs.y, v * math.cos(a), v * math.sin(a)))
        return np.array(rows, dtype=np.float64) if rows else None

    # Several human players (multiplayer, 2026-11-28, the player's rules). The AIs follow, rescue and keep their distance from
    # every human player, not only the host. Which one each AI follows ("its" player for the leash):
    #   guardian   the last one of the pack;
    #   best       the one in the middle of it;
    #   rusher     the front one (it may run ahead of them, and waits when it is too far ahead, as before);
    #   -ai follow <AI> <player>: that player, whatever it does.
    # The pack (per AI and per level): the players who play. A player who does not play (standing on the start platform, or
    # not moving) is not followed: no AI waits for nobody. A player who has played stays in the pack: dead (the rescue
    # goes for him), or slower than this AI, he is still followed. Only a LATE STARTER is left out: a player who starts
    # playing when this AI has done more than half of the level and is more than NO_BACK_SHARE of the level ahead of him
    # (the guardian would go all the way back to the start); he joins the pack once he has come within the leash (`far`).
    # Nobody of the pack plays (only late starters): the AI goes on, no going back, no waiting (but it does not finish the
    # level before the players). With the host alone, everything is as before (its player is the host).
    ACTIVE_MOVE = 100.0        # units: a player that moved this much (or slides) ...
    ACTIVE_WINDOW = 6.0        # ... in the last seconds is playing
    NO_BACK_FROM = 0.5         # share of the level done by this AI from which a late starter ...
    NO_BACK_SHARE = 0.25       # ... further behind it than this share of the level (and NO_BACK_LEAD units) is left out
    NO_BACK_LEAD = 1500.0
    FREE = "free"              # _pack_target: nobody to follow (only late starters play): go on

    def _humans(self, st):
        """(number, state) of the human players on this level: the host (0) and the others (100 + player id)."""
        out = []
        if self.partner is not None and self.partner.level == st.level:
            out.append((0, self.partner))
        for pid, hs in self.others:
            if hs.level == st.level:
                out.append((100 + pid, hs))
        return out

    def _active(self, who, hs):
        """Is this player playing: on the ice, or moved ACTIVE_MOVE units within ACTIVE_WINDOW seconds. (A change of level
        moves every hero to the new start: not a move of the player.)"""
        rec = self._activity.get(who)
        if rec is None or rec[3] != hs.level:
            rec = [-math.inf, hs.x, hs.y, hs.level]
            self._activity[who] = rec
        if hs.sliding or math.hypot(hs.x - rec[1], hs.y - rec[2]) > self.ACTIVE_MOVE:
            rec[:3] = [hs.t, hs.x, hs.y]
        return hs.t - rec[0] <= self.ACTIVE_WINDOW

    def _pack_target(self, st, brain):
        """(number, state) of the human player this AI follows; None: the host, as before (alone with it, or nobody
        playing); FREE: nobody (only late starters play)."""
        humans = self._humans(st)
        if self.follow_pid is not None:
            for who, hs in humans:
                if who == 100 + self.follow_pid or (who == 0 and self.partner is not None
                                                    and self.follow_pid == self.host_pid):
                    return (who, hs)
        if len(humans) <= 1 and not self.others:
            return None
        if self._pack[0] != st.level:
            self._pack = (st.level, set(), set())          # (level, in the pack, late starters)
        _, members, late = self._pack
        L = getattr(brain.level, "path_length", 0.0) or 0.0
        d_me = brain.level.distance_to_end(st.x, st.y)
        done = 1.0 - d_me / L if L > 0 and math.isfinite(d_me) else 0.0
        playing = []
        for who, hs in humans:
            active = self._active(who, hs)
            if who in members:
                if hs.alive and active:
                    playing.append(who)
                continue
            if not active:                  # (not playing yet, or dead before having played: not in the pack)
                continue
            lead = self._lead_over(brain, st, hs, who)
            if who in late:
                if lead is not None and lead <= self.profile.far:
                    late.discard(who)       # caught up: in the pack
                    members.add(who)
                    playing.append(who)
                continue
            if done > self.NO_BACK_FROM and lead is not None and lead > max(self.NO_BACK_LEAD, self.NO_BACK_SHARE * L):
                late.add(who)               # starts when this AI is far on: not gone back for
                print("  %s: %s starts late, %.0f behind: not gone back for" % (self.name, self._who_name(who), lead))
                continue
            members.add(who)
            playing.append(who)
        ranked = []
        for who, hs in humans:
            if who in playing:
                lead = self._lead_over(brain, st, hs, who)
                if lead is not None:
                    ranked.append((lead, who, hs))
        if not ranked:
            # nobody of the pack plays: only late starters (go on), or nobody at all (as before: the host)
            return self.FREE if any(who in late and hs.alive for who, hs in humans) else None
        if len(ranked) == 1 and ranked[0][1] == 0:
            return None                     # (the host alone plays: as before, the chain of AIs on the host)
        ranked.sort(key=lambda a: a[0])     # front (smallest lead of this AI over them) to back
        if self.profile.anchor == "near":
            pick = ranked[-1]               # guardian: the last one
        elif self.profile.name == "rusher":
            pick = ranked[0]                # the front of the pack
        else:
            pick = ranked[len(ranked) // 2]  # the middle
        return (pick[1], pick[2])

    def _last_level(self, level):
        """Is `level` the last one of the map? (unknown: yes, the careful answer)"""
        n = getattr(self.brains, "n_levels", None)
        return n is None or level >= n - 1

    def _racing(self, level):
        """versus, profile "racer": this AI goes through the levels on its own (all but the last one)."""
        return self.mode == "versus" and self.profile.race and not self._last_level(level)

    def _lead_over(self, brain, st, other, who):
        """Path units by which this AI is ahead of the hero `other` (number `who`, 0: the player) along the course of
        the level; negative: behind; None: unknown. Usual level: difference of the path distances to the end. Loop
        level (no end, targets visited in turn): difference of the positions along the loop. Before, the distance to
        "the end" was used there too: on the way back it grows as the hero advances, the AI in front looked behind
        and never waited, the one behind looked too far ahead and turned back."""
        course = brain.course
        if course is None:
            # (a trigger of the map's script to enter first: the course of the level goes through what it opens, the heroes
            # go round to the trigger; progress is measured towards it)
            lv = brain._scripted_goal[1] if brain._scripted_goal is not None else brain.level
            da, dp = lv.distance_to_end(st.x, st.y), lv.distance_to_end(other.x, other.y)
            return dp - da if math.isfinite(da) and math.isfinite(dp) else None
        mine = course.progress(brain.goals.loop_index, brain.goals.laps, st.x, st.y)
        pos = self._legs.setdefault(who, [0, 0])
        theirs = course.progress(pos[0], pos[1], other.x, other.y)
        return mine - theirs if mine is not None and theirs is not None else None

    def _track_course(self, brain, st):
        """Loop level: which leg the player and the other AIs are on (seen entering the targets one after the other)."""
        if brain.course is None:
            return
        for who, hs in [(0, self.partner)] + list(self.mates) + [(100 + pid, o) for pid, o in self.others]:
            if hs is not None and hs.alive and hs.level == st.level:
                brain.course.advance(self._legs.setdefault(who, [0, 0]), hs.x, hs.y)

    # "Dare" (2026-11-18): on the last passage of Impossible Slide level 7 (monsters turning fast) the rusher (v18: monsters
    # +2 units, robust scenarios +-0.02 s) went through between two monsters, game after game, while the "best" AIs (v17:
    # +4 units, +-0.04 s) went back and forth before it: with their margins no plan through the gap survives the 2 s horizon.
    # An AI that plays normally and has not come DARE_GAIN units nearer its goal for DARE_AFTER s plans with the margins of
    # v18 until it moves on (DARE_FOR s at most, then DARE_AFTER again before the next time).
    DARE = os.environ.get("SLIDE_AI_DARE", "1") != "0"
    # (bench of the last passage of level 7, 16 games each: never 0/16; after 6 s for 8 s 9/16; after 3 s for 8 s 13/16; after 3 s
    # for 15 s 14/16 at about the same death rate; after 2 s for 30 s 16/16 but deaths x1.5, close to the rusher's)
    DARE_AFTER = float(os.environ.get("SLIDE_AI_DARE_AFTER", "3"))
    DARE_FOR = float(os.environ.get("SLIDE_AI_DARE_FOR", "15"))
    DARE_GAIN = 150.0
    DARE_AFTER_REVIVAL = 3.0    # s after the end of the freeze of a revival
    DARE_MARGIN, DARE_SCENARIOS = 2.0, ((-0.02, 0.0), (0.02, 0.01))
    # Near a ring of monsters turning round a centre (circleMobs), when the dare starts (no progress for 3 s), it plans with
    # the exact sizes and timing: a gap of a ring is crossed at the speed of the ring, and any margin, of size or of timing,
    # narrows it a lot (Troll Slide level 7, three rings: bench 8 / 8 with it, 7 / 8 and slower without, 2026-11-21).
    DARE_RING_NEAR = 500.0          # units from the ring itself
    DARE_RING_MARGIN, DARE_RING_SCENARIOS = 0.01, ((0.0, 0.01),)

    def _near_ring(self, brain, st):
        circles = getattr(brain, "circles", None)
        return circles is not None and any(
            abs(math.hypot(st.x - c["cx"], st.y - c["cy"]) - c["radius"]) < self.DARE_RING_NEAR for c in circles.c)

    def _dare(self, st, brain, playing):
        pl = brain.planner
        if not hasattr(pl, "scenarios"):
            return
        if self._dare_saved is not None and self._dare_saved[0] is not pl:
            self._dare_end()                   # (another level: the brain changed)
        d = brain.goal_level.distance_to_end(st.x, st.y) if st.alive else math.inf
        prog = self._dare_prog
        # (not on foot: a hero on a platform that waits for its moment is right to; nor just after a revival in place, frozen
        # 1.4 s then careful: the bench lost heroes three times in a row at the same corner of Impossible Slide level 6)
        revived = self.freeze_end is not None and st.t < self.freeze_end + self.DARE_AFTER_REVIVAL
        if (not playing or not st.alive or not st.sliding or revived or not math.isfinite(d) or prog is None
                or prog[2] is not brain.goal_level):
            self._dare_prog = (st.t, d, brain.goal_level)
            self._dare_end()
            return
        if d < prog[1] - self.DARE_GAIN:
            self._dare_prog = (st.t, d, brain.goal_level)       # it moves on
            self._dare_end()
            return
        on = self._dare_saved is not None
        ring = self._near_ring(brain, st)
        margin, scen = (self.DARE_RING_MARGIN, self.DARE_RING_SCENARIOS) if ring else (self.DARE_MARGIN, self.DARE_SCENARIOS)
        if not on and self.DARE and st.t - prog[0] > self.DARE_AFTER and pl.margin > margin:
            self._dare_saved = (pl, pl.margin, pl.scenarios, st.t)
            pl.margin, pl.scenarios = margin, scen
            self.dares += 1
            if self.verbose:
                print("  %s: no progress for %.0f s: %s for a while" % (
                    self.name, st.t - prog[0], "exact sizes and timing (ring of monsters)" if ring else "smaller margins"))
        elif on and st.t - self._dare_saved[3] > self.DARE_FOR:
            self._dare_end()
            self._dare_prog = (st.t, d, brain.goal_level)        # (DARE_AFTER again before the next time)

    def _dare_end(self):
        if self._dare_saved is not None:
            pl, margin, scenarios, _ = self._dare_saved
            pl.margin, pl.scenarios = margin, scenarios
            self._dare_saved = None

    SAFE_RADIUS = 500.0         # units: how far to look for a place to stand (a hero on foot that has to wait)
    SAFE_STEP = 24.0
    SAFE_RETRY = 1.0            # s before looking again when no place was found

    def _safe_goal(self, st, brain):
        """("moving to a safe spot", goal level) towards the nearest place where this hero can stand still (brain.safe_spot,
        on walking ground, reachable), or None when there is none near. The place is kept while it stays valid: looking for
        it costs a few tens of ms."""
        tgt = self._safe_target
        if tgt is not None and (tgt[0] != st.level or tgt[1] is None and st.t - tgt[3] > self.SAFE_RETRY
                                or tgt[1] is not None and (math.hypot(tgt[1] - st.x, tgt[2] - st.y) > 1.5 * self.SAFE_RADIUS
                                                           or not brain.safe_spot(tgt[1], tgt[2]))):
            tgt = None
        if tgt is None:
            lv, found = brain.level, None
            r, s = self.SAFE_RADIUS, self.SAFE_STEP
            cands = sorted(((x, y) for x in np.arange(st.x - r, st.x + r + 1.0, s) for y in np.arange(st.y - r, st.y + r + 1.0, s)
                            if math.hypot(x - st.x, y - st.y) <= r), key=lambda c: math.hypot(c[0] - st.x, c[1] - st.y))
            tried = 0
            for x, y in cands:
                code = lv.code_at(x, y)
                if code == CODE_KILL or lv.code_kind[code] != KIND_WALK or not brain.safe_spot(x, y):
                    continue
                glv = brain.follow_level(x, y)
                if math.isfinite(glv.distance_to_end(st.x, st.y)):
                    found = (st.level, float(x), float(y), st.t)
                    break
                tried += 1
                if tried >= 6:
                    break
            tgt = found or (st.level, None, None, st.t)
            self._safe_target = tgt
        if tgt[1] is None:
            return None
        return ("moving to a safe spot", brain.follow_level(tgt[1], tgt[2]))

    def _support(self, st, brain):
        """Race / co-op: None (play normally), "hold" (wait standing, on foot) or
        (name, goal level): wait circling in a refuge (on ice), go and rescue the teammate."""
        p = self.partner
        self._pace = None
        self._rescue_key = None
        self._track_course(brain, st)
        if (brain.level.map_name, st.level) in HOLD_AT_END and not self._racing(st.level):
            # the end island of these levels holds the trigger that ends the level (or the game): wait on touching it
            x0, y0, x1, y1 = brain.level.end_region
            if x0 - END_SWITCH <= st.x <= x1 + END_SWITCH and y0 - END_SWITCH <= st.y <= y1 + END_SWITCH:
                if not st.sliding:
                    return "hold" if brain.safe_spot(st.x, st.y) else "stay"
        # demo (-ai demo coop): the player's hero, played by the companion, has no partner to follow; it plays its own course
        # like a player, but a cooperative one: it rescues a teammate dead near it (2026-11-21, the player: it went on and
        # left the AIs dead beside it)
        lead = p is None
        if self.mode not in ("versus", "coop") or (lead and not (self.mode == "coop" and self.mates)):
            return None

        def wait(why, otherwise=None):
            """Wait: on foot, stop (only where no monster passes); on ice, circle in a
            refuge. Else (no safe place here, refuges not ready yet): otherwise (None: play normally,
            the planner keeps avoiding the monsters)."""
            if not st.sliding:
                if brain.safe_spot(st.x, st.y):
                    return "hold"
                # not a place to stand (at the edge of deadly ground, or a patrol passes): walk to the nearest one and stop
                # there. Standing "piloted" instead made the hero shuffle about the spot until it stepped on the deadly
                # ground (Insane Slide 2 level 5, the racer waiting for the player on the finish strip, 2026-11-17)
                goal = self._safe_goal(st, brain)
                return goal if goal is not None else (otherwise or "stay")
            refuge = brain.refuge_level()
            return ("waiting (%s)" % why, refuge) if refuge is not None else otherwise

        lv = brain.level
        loop = brain.goals is not None and brain.goals.loop
        x0, y0, x1, y1 = lv.end_region
        near_end = (x0 - END_SWITCH <= st.x <= x1 + END_SWITCH and y0 - END_SWITCH <= st.y <= y1 + END_SWITCH)
        # co-op: the rescue comes first (even while waiting on the finish platform): the player first,
        # the other AI on the way
        target = self._rescue_target(st, brain, near_only=lead) if self.mode == "coop" else None
        if target is not None:
            k, ts, since = target
            who = self._who_name(k)
            r = brain.rescue_level(ts.x, ts.y)
            if r is None:
                return None              # path being computed (~0.2 s): carry on as before (still piloted)
            rescue, approach = r
            if brain.switches is not None and brain.switches.course_blocked(st.x, st.y, st.t, along=rescue):
                # the way to the body goes through blocks that are on (portals that send to the start of the "letter",
                # Penguin Slide level 11, 2026-11-26: AI 2 ran at them to rescue AI 1, was sent back, went for the switch,
                # turned to the rescue again, for 90 s): the switch first, else the rescue waits
                sw = brain.switches.choose(st.x, st.y, st.t)
                if sw is not None and sw[0] == GOAL_SWITCH:
                    return sw
                return None
            # Order (asked by the player): rescue the teammate first, unless the place of the meteor mission is closer
            # (along the course) than the body: the meteor to pick up (no meteor yet), or the platform to throw it
            # from (carried, or a teammate carries one), then the mission goes on and the rescue comes after.
            if brain.goals is not None and brain.goals.active and any(brain.blocker_alive.values()):
                alive_blockers = [b for b, a in brain.blocker_alive.items() if a]
                goal, glv = brain.goals.choose(st.has_meteor, alive_blockers, st.x, st.y, brain.team_meteor)
                if goal != GOAL_END:
                    d_goal = glv.distance_to_end(st.x, st.y)
                    if math.isfinite(d_goal) and d_goal < rescue.distance_to_end(st.x, st.y):
                        return None      # normal goal: the meteor or the throw platform
            if ts.t - since < self.CIRCLE_DELAY:
                # the circle appears only after 1.3 s: get near at once and wait about the body
                # (touching it before is no use). Always without risk: the planner keeps only plans
                # that survive, whatever the goal.
                if not st.sliding and math.hypot(ts.x - st.x, ts.y - st.y) < self.JOIN_STAND:
                    # close enough: stand still until the circle shows up (it used to prowl around the body, in all
                    # directions, for the 1.3 s: Murloc v6.0 level 6, 2026-11-12)
                    return "hold" if brain.safe_spot(st.x, st.y) else "stay"
                self._rescue_key = (k, since)
                return ("join %s (waiting for the circle)" % who, approach)
            self._rescue_key = (k, since)
            return ("rescue %s" % who, rescue)
        if lead:
            return None
        # meteor level with a monster still alive: the mission (fetch / throw / wait at the platform) replaces the leash,
        # and the AI stands still where it waits: on the platform with the meteor until the monster falls, in the throw
        # zone, and for a few seconds after a throw (the missile takes time; leaving then sent the AIs back to the ice
        # and to fetch another meteor while the monster was about to fall: 2026-11-09)
        meteor_level = (self.mode == "coop" and brain.goals is not None and brain.goals.active
                        and any(brain.blocker_alive.values()))
        if meteor_level and st.level not in self._mission_levels and (METEOR_MISSION_AT_ONCE or self._at_meteors(st, brain)):
            # (2026-11-19, the player: every AI goes to the meteor platforms; the mission waited until the AI was nearer the
            # meteors than any other hero, and the leash held a team moving together back: Continental level 2, the AIs
            # went to and fro between "wait for the player" and the meteor. SLIDE_AI_METEOR_LEASH=1: as before)
            self._mission_levels.add(st.level)
        if meteor_level and st.level in self._mission_levels:
            alive_blockers = [b for b, a in brain.blocker_alive.items() if a]
            goal, glv = brain.goals.choose(st.has_meteor, alive_blockers, st.x, st.y, brain.team_meteor)
            self.waiting = False
            if (not st.sliding and goal == GOAL_THROW and st.has_meteor and alive_blockers
                    and glv.distance_to_end(st.x, st.y) <= self.ZONE_SLACK):
                # in a cell of the throw zone, but maybe not in range (a zone thinner than a cell: goals._throw_cells):
                # the last steps to a point in range (the game throws within THROW_RANGE - 10, walking)
                bid = min(alive_blockers, key=lambda b: math.hypot(*(np.subtract(
                    next((bb[1], bb[2]) for bb in brain.goals.blockers if bb[0] == b), (st.x, st.y)))))
                bx, by = next((bb[1], bb[2]) for bb in brain.goals.blockers if bb[0] == bid)
                if math.hypot(bx - st.x, by - st.y) > THROW_RANGE - 12.0:
                    sp = brain.goals.standing_point(bid, st.x, st.y)
                    if sp is not None:
                        return ("step into range", brain.goals._level_with(
                            (glv.dist, glv.path_dir), (sp[0] - 8.0, sp[1] - 8.0, sp[0] + 8.0, sp[1] + 8.0)))
            if not st.sliding and (st.t - self.thrown_t < self.IMPACT_WAIT or (
                    goal in (GOAL_THROW, GOAL_WAIT_THROW) and glv.distance_to_end(st.x, st.y) <= self.ZONE_SLACK)):
                return "hold" if brain.safe_spot(st.x, st.y) else "stay"
            return None
        # leash: relative to the hero it follows (chain player -> AI 1 -> AI 2); the player if it is alone.
        # Except for the AI carrying a meteor to a monster to bring down: its mission comes first (2026-11-08:
        # it followed AI 1, gone back to fetch a meteor, instead of going to throw its own)
        mission = st.has_meteor and any(brain.blocker_alive.values())
        if mission:
            self.waiting = False
        prof = self.profile
        why_wait = "too far ahead of the teammate"
        followed = self._pack_target(st, brain) if self.mode == "coop" else None
        p_who = 0
        free = followed == self.FREE        # (only late starters play: no leash, it goes on)
        if free:
            followed = None
            self.waiting = False
        elif followed is not None:
            p_who, p = followed             # (several human players: the one of this AI's profile)
        if (self.mode == "coop" and prof.anchor == "near" and not mission and not free and p.alive
                and p.level == st.level):
            # guardian: stays within `far` (1000) path units of the player, in front or behind. Distances are along the
            # course (difference of the shortest-path distances to the end of the level), not as the crow flies. It plays
            # normally; more than `far` ahead of the player, it waits (hold / refuge) until the player has caught up
            # with it (`go`: no longer ahead), then moves on; far ahead (BEHIND_BACK), it goes back to the player.
            ahead_of_player = self._lead_over(brain, st, p, p_who)     # > 0: ahead of the player along the course
            if ahead_of_player is not None:
                if ahead_of_player > self.BEHIND_BACK:
                    self.waiting = True
                    back = brain.follow_level(p.x, p.y)
                    if back is not None:
                        return ("go back to the player", back)
                    return wait("computing the path to the player")
                if ahead_of_player > prof.far:
                    self.waiting = True
                elif ahead_of_player < prof.go:
                    self.waiting = False
                soft = self.GUARD_PACE_FROM * prof.far
                if not self.waiting and ahead_of_player > soft:
                    self._pace = 1.0 - (ahead_of_player - soft) / (prof.far - soft)
                why_wait = "more than %d ahead of the player" % prof.far
        lead, lead_who = (self.leader, self.leader_index) if self.leader is not None and self.leader.alive else (p, p_who)
        if followed is not None:
            lead, lead_who = p, p_who       # (the pack: no chain of AIs, each its own player)
        if self.mode == "coop" and p.alive and p.level == st.level:
            # the player is ahead of this AI: nothing to wait for (not even another AI left behind)
            over_player = self._lead_over(brain, st, p, p_who)
            if over_player is not None and over_player <= 0:
                lead, lead_who = p, p_who
                if prof.anchor != "near":
                    self.waiting = False
        if (self.mode == "coop" and prof.anchor != "near" and not mission and not free and lead.level == st.level
                and lead.alive):
            gap = self._lead_over(brain, st, lead, lead_who)
            if gap is not None:
                if gap > self.BACK_FACTOR * prof.far:
                    # far too far ahead (the player went back, or was moved): go back to it,
                    # without risk (the planner chooses only plans that survive; else it circles)
                    self.waiting = True
                    back = brain.follow_level(lead.x, lead.y)
                    if back is not None:
                        return ("go back to the teammate", back)
                    return wait("computing the path to the teammate")
                if gap > prof.far:
                    self.waiting = True                 # the leash is taut: wait where it is
                elif gap < prof.go:
                    self.waiting = False
                elif not self.waiting:
                    self._pace = 1.0 - (gap - prof.go) / (prof.far - prof.go)     # ralentir en lacets
        if near_end and not loop and p.level <= st.level and not self._racing(st.level) and p.alive:
            # do not finish the level before the player; but a dead player nobody can reach (no rescue chosen above) is
            # not waited for: finishing takes everyone on to the next level, the dead revived there
            return wait("finish: the player has not finished")
        if self.mode != "coop":
            return None
        if p.level < st.level:
            return wait("teammate on the previous level")
        if p.level > st.level:
            return None
        if self.waiting:
            return wait(why_wait)
        return None

    def report(self, elapsed):
        st, s = self.st, self.stats
        text = "%s: level %d, %s, decisions %.1f/s, compute %.0f ms, lookahead %.0f ms, lead %.0f ms, " \
               "late %d, deaths %d" % (
                   self.name, st.level, "sliding" if st.sliding else "walking", s["decisions"] / elapsed,
                   1000 * s["plan_time"] / max(1, s["decisions"]), 1000 * self.latency, 1000 * self.lead,
                   s["late"], self.deaths)
        if self.skill < 5:
            text += ", ability %.2f (skill %d)" % (self.ability, self.skill)
        self.stats = {"decisions": 0, "plan_time": 0.0, "late": 0}
        return text


def run(bridge: Bridge, map_path=DEFAULT_MAP, duration=None, verbose=True, should_stop=None,
        log_folder=LOG_DIR, preload=True, planner=versions.DEFAULT, mode=None, n_ai=1, brain_cache=None,
        request_seq=None, skill=5):
    """Pilots the player's hero, or the AIs' heroes (created in the game by -ai ...).
    mode: None (the player's hero alone), "coop" (the player plays, n_ai AIs help), "versus" (-ai race: the player
    plays, n_ai AIs against it), "coop+demo" / "versus+demo" (the same rules, the player's hero played too).
    planner: version (slide_ai/versions.py) or profile, or a list (one per AI; in a demo, one per hero if it has the
    right length). brain_cache: brains already loaded (companion: from one request to the next)."""
    # "coop+demo" / "versus+demo" (-ai demo coop / race, 2026-11-17): the rules of co-op / of the race, the player's hero played
    # by the companion too; n_ai is then the number of heroes it plays, the player's included. "demo" (older maps): co-op.
    demo = bool(mode) and (mode == "demo" or mode.endswith("+demo"))
    if demo:
        mode = "coop" if mode == "demo" else mode.split("+")[0]
    # demo: n_ai players in all, the player's hero included; coop / versus: n_ai AIs beside the player
    n_heroes = (max(1, int(n_ai)) if demo else 1 + max(1, int(n_ai))) if mode else 1
    support = mode if mode in ("coop", "versus") else None
    # co-op / race: the player plays its hero with the mouse, the planner pilots the AIs (demo: its hero too)
    controlled = list(range(1, n_heroes)) if (support and not demo) else list(range(n_heroes))
    asked = list(planner) if isinstance(planner, (list, tuple)) else [planner]
    # one token per AI; the player's hero (demo) plays like a player: "best" in co-op, "racer" in a race (it runs its own race)
    tokens = [asked[0]] + [asked[min(k - 1, len(asked) - 1)] for k in range(1, n_heroes)]
    if demo:
        tokens[0] = "racer" if mode == "versus" else "best"
    profs = [profiles.resolve(t, max(h, 1)) for h, t in enumerate(tokens)]       # token: a profile or a version
    planners = [p.version for p in profs]
    if verbose:
        for h, p in enumerate(profs):
            if h not in controlled:
                print("hero %d: you (%s)" % (h + 1, "co-op" if support == "coop" else "versus"))
            else:
                print("hero %d: %s, planner %s (%s)" % (h + 1, p.name, p.version,
                                                          versions.VERSIONS.get(p.version, {}).get("desc", p.version)))
    # the thread reading the state must get the hand back quickly (it keeps state.txt open meanwhile)
    sys.setswitchinterval(0.001)
    log = PilotLog(log_folder) if log_folder else None
    if log is not None and verbose:
        print("log: %s" % log.path)
    brains = []
    for h in range(n_heroes):
        key = (map_path, planners[h], h)
        if brain_cache is not None and key in brain_cache and h in controlled:
            brains.append(brain_cache[key])
        elif h in controlled:
            brains.append(Brains(map_path, planners[h], verbose))      # (levels made when the hero gets there)
            if brain_cache is not None:
                brain_cache[key] = brains[-1]
        else:
            brains.append({})
    reader = StateReader(bridge, brains, log)
    reader.start()
    if hasattr(bridge, "calibrate"):
        # 4 keys per role: A, B, then the final key of each piloted hero (2 AIs: 20 keys; 3 AIs: 24; 4 AIs: 28)
        bridge.calibrate(lambda: reader.latest, need=4 * (2 + max(controlled) + 1))
    names_ok, t_names = True, time.perf_counter()
    if hasattr(bridge, "set_names"):
        # handshake (the game sends it back); it carries the request number: the AIs are held until it matches
        names_ok = bridge.set_names([p.name for p in profs], lambda: reader.latest, seq=request_seq) is not False
    pilots = [HeroPilot(h, bridge, brains[h], map_path, planners[h], log, verbose) for h in range(n_heroes)]
    pool = ThreadPoolExecutor(max_workers=n_heroes) if n_heroes > 1 else None
    shared_blockers = {}                    # monsters to bring down already fallen, seen by one of the AIs
    shared_meteor = {}                      # level -> AI that fetches the meteor; shares of the meteor work
    for pl in pilots:
        pl.blockers_dead = shared_blockers
        pl.shared_meteor = shared_meteor
    has_guardian = any(profs[h].anchor == "near" for h in controlled)
    for h in controlled:
        pilots[h].skill = int(skill)
        pilots[h].profile = profs[h]
        pilots[h].team_has_guardian = has_guardian
        pilots[h].mode = support
        pilots[h].demo = demo
        if support:
            # refuges (where to wait on ice): in the background, for each level prepared (kept on disk
            # after the first computation)
            brains[h].support = True
            for b in list(brains[h].values()):
                b.refuge_level()
    seq = int(time.time() * 10) % 1_000_000
    stats = {"states": 0}
    no_cmd_seen = None          # line NC already printed
    t_start = time.perf_counter()
    t_report = t_start
    seen = reader.count          # the states received during the calibration do not count in the first report
    duel_hint = 0.0
    paused_said = False
    while duration is None or time.perf_counter() - t_start < duration:
        if should_stop is not None and should_stop():
            break
        st, count = reader.wait_new(seen, timeout=0.5 if should_stop else 2.0)
        if st is None:
            if verbose and not paused_said:         # (said once: a game left paused for hours is not an error)
                paused_said = True
                print("no game state any more (game paused or closed); waiting, nothing is lost...")
            continue
        if paused_said:
            paused_said = False
            if verbose:
                print("game state back.")
        stats["states"] += count - seen
        seen = count
        if not names_ok:
            # The handshake failed (the game was paused, or the chat open: it reads the file only while no key arrives): the
            # game holds the AIs until it has it, and nothing tried again: they stood for the whole game while the pilot sent
            # them commands and reported "walking hero does not move" (2026-11-16, three requests in a row). It is tried
            # again every 2 s, without keys meanwhile, and the heroes are not piloted until it is through.
            if time.perf_counter() - t_names > 2.0:
                names_ok = bridge.set_names([p.name for p in profs], lambda: reader.latest, tries=1, wait=1.0,
                                            seq=request_seq, quiet=True) is not False
                t_names = time.perf_counter()
                if names_ok and verbose:
                    print("  hero names: confirmed by the game, the AIs go.")
            continue
        heroes = st.heroes or [st]
        if st.no_cmd and st.no_cmd != no_cmd_seen:
            # the game showed "the AIs have not received any command": when (tick), request, and per AI hero
            # index:appliedSeq:alive:held (line NC of control.lua)
            no_cmd_seen = st.no_cmd
            print("  game: \"no command received\" shown at tick %s (request %s, handshake %s); heroes %s" % tuple(
                (st.no_cmd.split(" ", 3) + ["", "", "", ""])[:4]))
        if mode and len(heroes) < n_heroes and verbose and time.perf_counter() - duel_hint > 10:
            duel_hint = time.perf_counter()
            print("  AI: no heroes for them yet (type -ai coop, -ai race or -ai demo in the game).")
        for h, hs in enumerate(heroes[:n_heroes]):
            if h in controlled:
                pilots[h].feedback(hs)
                # (demo: hero 0 is the player's, played by the companion: it plays as the player does, partner of the others)
                pilots[h].partner = heroes[0] if support and len(heroes) > 1 and h != 0 else None
                # chain of the "ahead" profiles: the first follows the player, the next one the first, and so on;
                # a "near" profile (guardian) is not in the chain: it stays around the player
                ahead = [j for j in controlled if j < h and profs[j].anchor == "ahead"]
                lead_idx = ahead[-1] if ahead else 0
                pilots[h].leader = heroes[lead_idx] if support and lead_idx < len(heroes) else None
                pilots[h].leader_index = lead_idx
                pilots[h].mates = [(j, heroes[j]) for j in controlled
                                   if j != h and j < len(heroes) and (j != 0 or h == 0)] if mode else []
                pilots[h].others = list(st.others) if support else []
                pilots[h].follow_pid = st.follow.get(h) if support else None
                pilots[h].host_pid = st.host_pid
        if st.perf and len(st.perf) >= 7:
            stats["gap"] = max(stats.get("gap", 0.0), st.perf[5])
            stats["step"] = max(stats.get("step", 0.0), st.perf[6])
            if len(st.perf) >= 9:
                stats["wmax"] = max(stats.get("wmax", 0.0), st.perf[7])
                stats["bmax"] = max(stats.get("bmax", 0.0), st.perf[8])
            if len(st.perf) >= 12:
                stats["pmax"] = max(stats.get("pmax", 0.0), st.perf[9])
                stats["gmax"] = max(stats.get("gmax", 0.0), st.perf[10])
        now = time.perf_counter()
        if verbose and now - t_report > 3.0:
            el = now - t_report
            reads = st.reads - stats.get("reads0", st.reads)
            print("[%5.0f s] states %.0f/s, commands read by the game from files %.1f/s" % (
                now - t_start, stats["states"] / el, reads / el))
            for h, hs in enumerate(heroes[:n_heroes]):
                if h in controlled and pilots[h].st is not None:
                    print("        " + pilots[h].report(el))
            bs = getattr(bridge, "stats", None)
            if bs is not None:
                print("        commands: %.1f/s by keys, %.1f/s by files" % (
                    (bs["keys"] - stats.get("keys0", 0)) / el, (bs["files"] - stats.get("files0", 0)) / el))
            p0, p1 = stats.get("perf0"), st.perf
            if p0 and p1 and len(p1) >= 7:
                # measures of the game (control.lua): frames too long and time taken by the script
                print("        game: %d pauses > 50 ms (%d > 100 ms), worst %.0f ms; script %.1f ms/s "
                      "(write %.1f, read %.1f), worst step %.1f ms (write %.1f, preparation %.1f)" % (
                          p1[0] - p0[0], p1[1] - p0[1], stats.get("gap", 0.0), (p1[2] - p0[2]) / el,
                          (p1[3] - p0[3]) / el, (p1[4] - p0[4]) / el, stats.get("step", 0.0),
                          stats.get("wmax", 0.0), stats.get("bmax", 0.0)))
                if len(p1) >= 14:
                    print("        state write: Warcraft preparation (PreloadGenClear/Start) worst %.1f ms; "
                          "one state every %d ms" % (p1[12], p1[13]))
            stats = {"states": 0, "reads0": st.reads, "perf0": st.perf}
            if bs is not None:
                stats["keys0"], stats["files0"] = bs["keys"], bs["files"]
            t_report = now
        latest = reader.latest or st
        latest_heroes = latest.heroes or [latest]
        todo = [(h, hs, latest_heroes[h] if h < len(latest_heroes) else hs)
                for h, hs in enumerate(heroes[:n_heroes]) if h in controlled]
        if pool is not None and len(todo) > 1:
            # several heroes: each one computes on its core, at the same time (before: one after the other, the second
            # waited for the first and decided on an older state)
            plans = list(pool.map(lambda a: pilots[a[0]].plan(a[1], a[2]), todo))
        else:
            plans = [pilots[h].plan(hs, lh) for h, hs, lh in todo]
        fresh = reader.latest or st       # the most recent command number expected
        for (h, hs, lh), p in zip(todo, plans):
            if p is not None and pilots[h].commit(p, seq + 1, fresh):
                seq += 1
    reader.stopped = True       # (background thread: it also stops with the program)
    if log is not None:
        reader.join(1.0)
        log.close()
    return sum(p.deaths for p in pilots)


# -ai skill: how far from its best plan (score units, ~ path units over the 2 s horizon) the planner may choose among
# the plans that survive: it picks at random among the first actions within this tolerance, the better ones more often.
# (Not a delay: holding decisions for 0.2-0.7 s made the AI die at every level, 2026-11-09.)
#
# 2026-11-16: that only made the AI slower, not weaker (at skill 1 it still finished everything). Asked by the player: an AI
# that plays badly at first and gets better the longer it stays on a level, back to weak on the next one. Its ABILITY (0 weak,
# 1 full) starts at SKILL_START[skill], stays there for SKILL_HOLD x the level's par time (path length / slide speed, at
# least SKILL_PAR_MIN s), then rises to 1 at SKILL_FULL x par: a short level not finished after many times its length means
# the AI is stuck and gets its full means; on a long one, a death or two do not change it much. What "weak" is (all three move
# together with the ability):
#   - short sight: the plans are judged on their first SKILL_SIGHT_WEAK steps only (0.8 s instead of 2): it sees a dead end late;
#   - slow hands: one decision every SKILL_EVERY_WEAK steps (0.36 s instead of 0.09), and the planner knows it: it chooses
#     among the plans that hold their first direction that long (it stays safe where there is room, and fails where the way
#     needs precision; without that it died as much on the easy levels as on the hard ones: 6 to 7 deaths a minute);
#   - loose aim: among the plans that survive, any within SKILL_TOL_WEAK units of the best may be taken.
# Calibrated 2026-11-17 on the bench (fixed abilities, Impossible Slide levels 0-6 and 8, 3 games each, 300 s at most): deaths a
# minute 4.07 at 0, 2.90 at 0.2, 2.51 at 0.4, 1.92 at 0.6, 0.83 at 0.8, 0.41 at 0.9, 0.15 at 1; Murloc v6.0 level 1 and Murloc
# Slide 2023 finished in every game at every ability. The start of each skill is the ability of the deaths a minute asked by the
# player on Impossible Slide: skill 1: 3, 2: 2, 3: 1, 4: 0.5, 5: the best (0.12 to 0.15); fewer on an easier map.
SKILL_START = {5: 1.0, 4: 0.88, 3: 0.77, 2: 0.57, 1: 0.18}
SKILL_HOLD, SKILL_FULL, SKILL_PAR_MIN = 2.0, 6.0, 15.0
SKILL_SIGHT_WEAK, SKILL_EVERY_WEAK, SKILL_TOL_WEAK = 9, 4, 120.0


class ConsoleTee:
    """What the companion prints goes to its window and, only while the log is on (-ai log on in the game, or --log when
    the companion is started), also to logs/console_<day>.txt (appended, flushed at each line): what the window says (keys
    not confirmed, commands dropped...) can then be read without a copy-paste. Nothing is written to disk otherwise."""

    file = None                     # shared by the two streams (stdout, stderr): one file, opened while the log is on

    def __init__(self, stream):
        self.stream = stream

    @classmethod
    def log_to_file(cls, on):
        """Starts or stops writing the console to logs/console_<day>.txt."""
        if on and cls.file is None:
            try:
                os.makedirs(LOG_DIR, exist_ok=True)
                cls.file = open(os.path.join(LOG_DIR, "console_%s.txt" % time.strftime("%Y%m%d")), "a",
                                encoding="utf8", errors="replace")
                cls.file.write("---- console log on %s ----\n" % time.strftime("%H:%M:%S"))
            except OSError:
                cls.file = None
        elif not on and cls.file is not None:
            try:
                cls.file.close()
            except OSError:
                pass
            cls.file = None

    # The window, while the log is off: only what the player needs to know, in plain words (2026-11-27, asked by the
    # player); everything else (the companion's measures, its reports every 3 s, the goals of the AIs) shows only while
    # the log is on (-ai log on in the game, or --log), and is then written to the log as before.
    USER_LINES = [
        (r"^Bridge:", "Slide AI is running: start a \"... AI\" map and type -ai in the game chat (close this window to stop)."),
        (r"keys: calibration \(", "Calibrating the keys: keep Warcraft in the foreground for a few seconds..."),
        (r"^kept keys:|calibration remembered", "Keys ready."),
        (r"^request: (\S+), (\d+) AI", None),
        (r"keys: nothing received by the game any more", "Warcraft is not in the foreground (or the chat is open): the AIs "
                                                         "are paused."),
        (r"keys: received again", "The AIs are playing again."),
        (r"does not receive messages; simulated keyboard", "Keep Warcraft in the foreground while the AIs play."),
        (r"^no game state any more", "No game running (or the game is paused): waiting."),
        (r"^game state back", "Game detected."),
        (r"AIs not piloted|the game does not receive them", "The AIs cannot be steered (type -ai log on in the game for the "
                                                            "details)."),
        (r"^map file not found", ""),
        (r"^companion error|^Traceback", "An error occurred (type -ai log on in the game for the details)."),
        (r"^  AI: no heroes for them yet", "Waiting for the AIs: type -ai coop, -ai race or -ai demo in the game."),
        (r"^stopped\.", ""),
    ]
    verbose = False                 # the whole console in the window (the log is on)
    _pending = ""
    _last_user = None

    @classmethod
    def _user_line(cls, line):
        """The plain message for a line of the console, or None (not for the player)."""
        import re
        for pat, msg in cls.USER_LINES:
            m = re.search(pat, line)
            if not m:
                continue
            if msg is None:                     # (request: the AIs start)
                mode, n = m.group(1), int(m.group(2))
                mode = mode.replace("+demo", " (demo)").replace("versus", "race")
                return "AIs in game: %s, %d AI%s." % (mode, n, "s" if n > 1 else "")
            return msg or line.strip()
        return None

    def write(self, text):
        if not (ConsoleTee.verbose or ConsoleTee.file is not None):
            # (plain messages only; the console's own lines are dropped)
            ConsoleTee._pending += text
            while "\n" in ConsoleTee._pending:
                line, ConsoleTee._pending = ConsoleTee._pending.split("\n", 1)
                msg = ConsoleTee._user_line(line)
                if msg and msg != ConsoleTee._last_user:
                    ConsoleTee._last_user = msg
                    try:
                        self.stream.write(time.strftime("%H:%M:%S  ") + msg + "\n")
                        self.stream.flush()
                    except (OSError, ValueError):
                        pass
            return len(text)
        try:
            self.stream.write(text)
        except (OSError, ValueError):
            pass
        f = ConsoleTee.file
        if f is not None:
            try:
                f.write(text)
                if "\n" in text:
                    f.flush()
            except (OSError, ValueError):
                pass
        return len(text)

    def flush(self):
        try:
            self.stream.flush()
            if ConsoleTee.file is not None:
                ConsoleTee.file.flush()
        except (OSError, ValueError):
            pass

    def isatty(self):
        return False


FORCE_LOG = False                   # --log: the console log is on whatever the game asks


def tee_console():
    sys.stdout = ConsoleTee(sys.stdout)
    sys.stderr = ConsoleTee(sys.stderr)
    ConsoleTee.verbose = FORCE_LOG
    ConsoleTee.log_to_file(FORCE_LOG)


def lower_priority():
    """Low priority on Windows: Warcraft comes before the planner."""
    try:
        import ctypes
        BELOW_NORMAL_PRIORITY_CLASS = 0x4000
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        # low disk priority too (ProcessIoPriority = 33, 1 = low): the companion's imports and caches must not delay the
        # game's writes at its start (slow state writes at the start of the logs, 2026-11-09)
        low = ctypes.c_ulong(1)
        ctypes.windll.ntdll.NtSetInformationProcess(k.GetCurrentProcess(), 33, ctypes.byref(low), 4)
    except (AttributeError, OSError):
        pass


def find_map(map_id):
    """The map the game is playing, from the name its script gives (file name of the original map, without
    extension): the "... AI" copy or the original, anywhere under Documents/Warcraft III/Maps. The levels are the same
    in both: the original is not needed to play."""
    return find_map_file(map_id)


def serve(bridge, verbose=True):
    """Companion: runs all the time and applies the requests made in the game's chat (-ai coop, -ai race,
    -ai demo, -ai stop, -ai remove, -ai skill, -ai log on). No log unless -ai log on."""
    print("Slide AI companion: waiting for a game. In the game, type -ai for help.")
    print("(Close this window to stop the companion.)")
    brain_cache, greeted, missing = {}, set(), set()
    stale_said = False
    while True:
        st = bridge.poll_state(timeout=1.0)
        if st is None:
            continue
        # A state file left by the previous game is not a game: the companion used to read it at start, take its old
        # request for a live one and preload the levels of that map before any map was chosen. A running game rewrites
        # its state every 40 to 250 ms.
        age = (time.time_ns() - getattr(bridge, "last_state_mtime_ns", time.time_ns())) / 1e9
        if age > STALE_STATE_AGE:
            if not stale_said:
                stale_said = True
                print("(ignoring the state file of a previous game; waiting for a running game)")
            continue
        if st.session not in greeted:
            greeted.add(st.session)            # the game shows "companion connected"
            lock = getattr(bridge, "file_lock", None)
            text = icon_file_text("L compagnon")
            if lock is not None:
                with lock:
                    bridge.write_payload(text, st.session, st.cmd_index)
            else:
                bridge.write_payload(text, st.session, st.cmd_index)
        req = st.request
        if not req or req["mode"] == "none" or req["paused"] or req["n"] < 1:
            continue
        map_path = find_map(req["map"])
        if map_path is None:
            if req["map"] not in missing:
                missing.add(req["map"])
                print("map file not found under %s: %s" % (MAPS_ROOT, req["map"]))
                bridge.message("map file not found under %s (%s)." % (MAPS_ROOT.replace(os.sep, "/"), req["map"]), st)
            continue
        session = st.session

        def changed(req=req, session=session):
            ls = getattr(bridge, "last_state", None)
            return ls is not None and (ls.session != session or ls.request != req)

        ConsoleTee.log_to_file(FORCE_LOG or bool(req["log"]))         # (-ai log on / off in the game)
        print("request: %s, %d AI (%s), skill %d/5, map %s" % (req["mode"], req["n"], ",".join(req["versions"]),
                                                                req.get("skill", 5), os.path.basename(map_path)))
        try:
            run(bridge, map_path, planner=req["versions"], mode=req["mode"], n_ai=req["n"],
                log_folder=LOG_DIR if req["log"] else None, should_stop=changed, verbose=verbose,
                brain_cache=brain_cache, request_seq=req["seq"], skill=req.get("skill", 5))
        except Exception as e:                      # the companion must not stop
            import traceback
            traceback.print_exc()
            bridge.message("companion error: %s" % e, st)
            time.sleep(2.0)


def main():
    """The companion: waits for the requests typed in the game chat (-ai ...). Started by AI_slide.bat."""
    lower_priority()
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--folder", default=BRIDGE_DATA)
    parser.add_argument("--log", action="store_true", help="write the console to logs/console_<day>.txt "
                        "(otherwise only while -ai log on is set in the game; nothing is saved by default)")
    args = parser.parse_args()
    global FORCE_LOG
    FORCE_LOG = args.log
    tee_console()
    from slide_ai.bundled import install_bundled_maps
    install_bundled_maps()
    print("Bridge: %s" % args.folder)
    bridge = KeyBridge(args.folder)
    print("commands: keys (calibrated at first start; never a file during the game)")
    try:
        serve(bridge)
    except KeyboardInterrupt:
        print("stopped.")


if __name__ == "__main__":
    main()
