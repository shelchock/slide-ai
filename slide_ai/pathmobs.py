"""Monsters that follow a polyline (MonsterMultiplePatrols of MEC), which the planner's two-point patrols cannot model:

  mode "normal": the points in a loop, for ever (p0 -> p1 -> ... -> pn -> p0 -> ...), no pause;
  mode "string": there and back along the points (p0 -> ... -> pn -> ... -> p0). When the points are on one line this is
                 an ordinary two-point patrol and stays one; otherwise (Impossible Slide: up to 128 units off the line
                 between the ends) it is a path monster too.

Both are one closed loop once the way back is written out (`loop_points`). The companion does not need their phase from
the map: it sees where each monster is and which way it faces, finds its place on the loop and predicts the next seconds
as straight pieces (`PathTracker.predict`, rows x0, y0, vx, vy, t0, t1, reach as the planner takes them). The bench world
makes the same monsters move with `PathSim`.
"""
from __future__ import annotations

import math

import numpy as np

STRAIGHT_TOL = 20.0         # units: a string whose points stay this close to the line of its ends is a plain patrol
HORIZON = 3.2               # seconds predicted ahead of the latest observation
MAX_AGE = 1.5               # s: a monster not seen for this long is not predicted
SNAP = 40.0                 # units: an observed position this far from the loop is not that monster (jump, recycled unit)
OWN_HEADING = 20.0          # degrees: a monster facing within this of its leg goes on from where it is, the way it faces


def is_path_monster(m: dict) -> bool:
    """A MonsterMultiplePatrols that is not a two-point patrol."""
    if m.get("monsterClassName") != "MonsterMultiplePatrols" or len(m.get("xArr") or []) < 3:
        return False
    if m.get("mode") == "normal":
        return True
    pts = np.array(list(zip(m["xArr"], m["yArr"])), dtype=np.float64)
    a, d = pts[0], pts[-1] - pts[0]
    length = float(np.hypot(*d))
    if length < 1.0:
        return True
    dev = np.abs((pts - a)[:, 0] * d[1] - (pts - a)[:, 1] * d[0]) / length
    return bool(dev.max() > STRAIGHT_TOL)


def loop_points(pts: np.ndarray, cyclic: bool) -> np.ndarray:
    """The closed loop a monster follows: the points themselves (cyclic), or there and back (the way back without
    repeating the two ends)."""
    pts = np.asarray(pts, dtype=np.float64)
    return pts if cyclic else np.concatenate([pts, pts[-2:0:-1]])


class Loop:
    def __init__(self, pts, cyclic, speed, reach, mid=-1):
        self.mid, self.speed, self.reach = int(mid), float(speed), float(reach)
        self.v = loop_points(pts, cyclic)
        nxt = np.roll(self.v, -1, axis=0)
        self.seg = nxt - self.v
        self.len = np.hypot(self.seg[:, 0], self.seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.len)])
        self.total = float(self.cum[-1])
        self.dir = self.seg / np.maximum(self.len, 1e-9)[:, None]

    def at(self, s):
        """Position at arc length s (any real number: wraps)."""
        s = s % self.total
        k = int(np.searchsorted(self.cum, s, side="right")) - 1
        k = min(max(k, 0), len(self.len) - 1)
        return self.v[k] + self.dir[k] * (s - self.cum[k]), k

    def project(self, x, y, facing):
        """Arc length of the point of the loop where a monster seen at (x, y) facing `facing` degrees is, or None.
        Where the loop passes twice (the way back of a string) the leg that points the way the monster faces wins."""
        p = np.array([x, y])
        rel = p - self.v
        t = np.clip((rel * self.dir).sum(axis=1), 0.0, self.len)
        foot = self.v + self.dir * t[:, None]
        d = np.hypot(*(p - foot).T)
        near = np.nonzero(d <= max(SNAP, d.min() + 1.0))[0]
        if not len(near):
            return None
        a = math.radians(facing)
        face = np.array([math.cos(a), math.sin(a)])
        k = int(near[np.argmax(self.dir[near] @ face - 0.01 * d[near])])
        return float(self.cum[k] + t[k]) if d[k] <= SNAP else None

    def foot_distance(self, x, y):
        """Distance from (x, y) to the loop."""
        p = np.array([x, y])
        rel = p - self.v
        t = np.clip((rel * self.dir).sum(axis=1), 0.0, self.len)
        foot = self.v + self.dir * t[:, None]
        return float(np.hypot(*(p - foot).T).min())

    def goes_along(self, x, y, facing, tol=35.0, near=SNAP):
        """Is a monster seen at (x, y) facing `facing` degrees going along a leg of the loop it is on?"""
        p = np.array([x, y])
        rel = p - self.v
        t = np.clip((rel * self.dir).sum(axis=1), 0.0, self.len)
        d = np.hypot(*(p - (self.v + self.dir * t[:, None])).T)
        a = math.radians(facing)
        cosine = self.dir @ np.array([math.cos(a), math.sin(a)])
        return bool(np.any((d <= near) & (cosine >= math.cos(math.radians(tol)))))

    def rows(self, s0, t0, duration):
        """Straight pieces of the path from arc length s0 at time t0, for `duration` seconds: (x, y, vx, vy, ta, tb, reach)."""
        out = []
        s, t, end = s0 % self.total, t0, t0 + duration
        k = min(max(int(np.searchsorted(self.cum, s, side="right")) - 1, 0), len(self.len) - 1)
        while t < end:
            left = self.cum[k + 1] - s
            if left > 1e-6:
                dt = min(left / self.speed, end - t)
                x, y = self.v[k] + self.dir[k] * (s - self.cum[k])
                out.append((x, y, self.dir[k, 0] * self.speed, self.dir[k, 1] * self.speed, t, t + dt, self.reach))
                s += dt * self.speed
                t += dt
            k = (k + 1) % len(self.len)
            if k == 0:
                s = 0.0
        return out


def loops_of_level(level_json: dict, monster_types: dict, hero_radius: float) -> list:
    from .level import monster_id
    out = []
    for index, m in enumerate(level_json["monsters"]):
        if not is_path_monster(m):
            continue
        mt = monster_types.get(m.get("monsterTypeLabel"))
        if mt is None:
            continue
        pts = np.array(list(zip(m["xArr"], m["yArr"])), dtype=np.float64)
        out.append(Loop(pts, m.get("mode") == "normal", mt["speed"], float(mt.get("immolationRadius", 0)) + hero_radius,
                        monster_id(m, index)))
    return out


class PathTracker:
    """Follows the path monsters from the states: position along the loop at the latest sighting."""

    SYNTHETIC = 50_000_000      # level.SYNTHETIC_ID: made-up ids of the older data format (no ids in the data)

    def __init__(self, loops):
        self.loops = list(loops)
        self.index = {lp.mid: k for k, lp in enumerate(self.loops)}
        self.seen = {}              # loop id -> (t, s)
        # Older data format (Continental Slide, Fullskill Renewal): the loops have made-up ids and the game's ids are paired
        # with them by position at the first sighting (a monster of the loop is on it, going along it). Before, they never
        # were: those monsters were not followed at all (Continental level 2, 2026-11-12).
        self.alias = {}             # game id -> loop id
        # game ids found not to be a monster of a loop -> when: tried again RETRY s later. Rejected for good, a monster first seen
        # at a vertex of its loop, or standing at the start of the level (its heading between two legs), was never paired
        # and the planner never saw it (Continental Slide level 4, 2026-11-19: three AIs killed by felstalker 354 at the start)
        self._rejected = {}
        self._cand = {}             # game id -> [loop id, time first seen on it, number of sightings on it]
        self._free = {lp.mid for lp in self.loops if lp.mid >= self.SYNTHETIC}

    CONFIRM_TIME = 0.8          # s: a monster that stays on a loop, going along it, this long is the loop's (a patrol that crosses
    MAX_MISSES = 3
    SPEED_TOL = 70.0            # units: a monster of the loop advances along it by speed x time, within this
    CONFIRM_SEEN = 6            #     the path of a loop at some angle is not)

    RETRY = 1.0

    def _pair(self, mid, t, x, y, facing):
        """The loop of a game id not paired yet, once it has been seen on it for CONFIRM_TIME; None until then (or never)."""
        best = None
        for lid in self._free:
            lp = self.loops[self.index[lid]]
            if lp.project(x, y, facing) is None or not lp.goes_along(x, y, facing):
                continue
            d = lp.foot_distance(x, y)
            if best is None or d < best[0]:
                best = (d, lid)
        cand = self._cand.get(mid)
        arc = None if best is None else self.loops[self.index[best[1]]].project(x, y, facing)
        if cand is None:
            if best is None or arc is None:
                self._rejected[mid] = t
            else:
                self._cand[mid] = [best[1], t, 1, 0, t, arc]
            return None
        if best is None or best[1] != cand[0] or arc is None:
            cand[3] += 1                    # (a miss or two: at a vertex of the loop the heading is between two legs)
            if cand[3] > self.MAX_MISSES:
                self._rejected[mid] = t
                self._cand.pop(mid, None)
            return None
        lp = self.loops[self.index[best[1]]]
        moved = (arc - cand[5]) % lp.total
        if moved > 0.5 * lp.total:
            moved -= lp.total               # (it may be going the other way round: a loop of two legs, there and back)
        expected = lp.speed * (t - cand[4])
        if t - cand[4] > 0.05 and abs(abs(moved) - expected) > self.SPEED_TOL + 0.1 * expected:
            self._rejected[mid] = t         # (not moving along the loop at the loop's pace: some other monster)
            self._cand.pop(mid, None)
            return None
        cand[4], cand[5] = t, arc
        cand[2] += 1
        cand[3] = 0
        if t - cand[1] < self.CONFIRM_TIME or cand[2] < self.CONFIRM_SEEN:
            return None
        self._free.discard(best[1])
        self._cand.pop(mid, None)
        self.alias[mid] = best[1]
        return best[1]

    def all_ids(self):
        return list(self.index)

    def update(self, t, observations):
        for mid, x, y, facing in observations:
            lid = self.alias.get(mid, mid)
            if lid == mid and mid not in self.index:
                if not self._free or t - self._rejected.get(mid, -math.inf) < self.RETRY:
                    continue
                lid = self._pair(mid, t, x, y, facing)
                if lid is None:
                    continue
            k = self.index.get(lid)
            if k is None:
                continue
            old = self.seen.get(lid)
            if old is not None and t <= old[0]:
                continue
            lp = self.loops[k]
            s = lp.project(x, y, facing)
            if s is not None:
                self.seen[lid] = (t, s, x, y, facing)

    def others(self, observations):
        """The observations that are not of a monster followed here (the paired ones are left out of the patrol tracker)."""
        if not self.alias and not self._cand:
            return observations
        return [o for o in observations if o[0] not in self.alias and o[0] not in self._cand]

    def predict(self, t):
        rows = []
        for mid, (ts, s, x, y, facing) in self.seen.items():
            if t - ts > MAX_AGE:
                continue
            lp = self.loops[self.index[mid]]
            out = lp.rows(s, ts, (t - ts) + HORIZON)
            # The current leg from where the monster IS, the way it faces: in the game it does not keep to the line of its
            # points. Another fking Murloc Slide level 3 (2026-11-26): murlocs 2082 and 2113 went back up their leg at 87
            # degrees, not 89, 25 to 30 units east of it where the AIs passed; the planner, on the line, saw them 70 units
            # away and the three AIs were killed at 40 to 57 (reach 55). The next legs: from their points, as before.
            if out:
                x0, y0, vx, vy, ta, tb, reach = out[0]
                a = math.radians(facing)
                fx, fy = math.cos(a), math.sin(a)
                v = math.hypot(vx, vy)
                if v > 1e-6 and (fx * vx + fy * vy) / v >= math.cos(math.radians(OWN_HEADING)):
                    out[0] = (x, y, fx * v, fy * v, ta, tb, reach)
            rows += out
        return np.array(rows, dtype=np.float64).reshape(-1, 7)


class PathSim:
    """The path monsters of a level in a simulated world (bench): each one at a random place of its loop at t = 0."""

    def __init__(self, loops, seed=0):
        rng = np.random.default_rng(seed)
        self.loops = list(loops)
        self.phase = [float(rng.uniform(0.0, lp.total)) for lp in self.loops]

    def s_at(self, k, t):
        return (self.phase[k] + self.loops[k].speed * t) % self.loops[k].total

    def rows(self, t, duration=0.6):
        rows = []
        for k, lp in enumerate(self.loops):
            rows += lp.rows(self.s_at(k, t), t, duration)
        return np.array(rows, dtype=np.float64).reshape(-1, 7)

    def observations(self, t, x, y, radius):
        out = []
        for k, lp in enumerate(self.loops):
            (px, py), seg = lp.at(self.s_at(k, t))
            if abs(px - x) < radius and abs(py - y) < radius:
                out.append((lp.mid, round(px), round(py), math.degrees(math.atan2(lp.dir[seg, 1], lp.dir[seg, 0])) % 360.0))
        return out


class DynamicPatrols:
    """Patrols that the script of the map creates while the game runs (Murloc Slide v6.0, level 7: 36 murlocs going
    between two random points, `init_Lvl7_random_murlocs`). The data exported by MEC does not know them: the states give
    them numbers above those of every monster of the map, and they were never looked at (the AIs slid among them blind).

    Each one is followed from its sightings. The direction of its move gives the line; a reversal of that direction gives an
    end of the patrol. With both ends known it is predicted like any patrol (there and back, `Loop`); with one end it goes
    on in the direction it has, bouncing at that end; with none it goes straight."""

    MAX_AGE = 1.5
    FAR = 1800.0                    # units: where an end not seen yet is supposed to be
    SAME_END = 120.0                # a turning point this close to a known end is that end

    def __init__(self, known_ids, reach: float, speed: float):
        self.known = known_ids
        self.reach, self.speed = float(reach), float(speed)
        self.units = {}             # id -> dict(t, p, u, speed, ends)

    def update(self, t, observations):
        for mid, x, y, facing in observations:
            if mid in self.known:
                continue
            p = np.array([x, y], dtype=np.float64)
            u = self.units.get(mid)
            if u is None:
                a = math.radians(facing)
                self.units[mid] = dict(t=t, p=p, u=np.array([math.cos(a), math.sin(a)]), v=self.speed, ends=[], moved=False)
                continue
            dt = t - u["t"]
            if dt <= 0:
                continue
            step = p - u["p"]
            dist = float(np.hypot(*step))
            if dt > self.MAX_AGE * 2 or dist > 1.6 * self.speed * dt + 150.0:
                u.update(t=t, p=p, ends=[], moved=False)               # (a different unit with the same number)
                continue
            if dist < 1.5:
                u["t"] = t
                continue
            new = step / dist
            if u["moved"] and float(new @ u["u"]) < -0.4:
                end = u["p"]                                           # it turned round where it was before
                for e in u["ends"]:
                    if float(np.hypot(*(e - end))) < self.SAME_END:
                        e[:] = end
                        break
                else:
                    if len(u["ends"]) < 2:
                        u["ends"].append(end.copy())
            if dt < 0.4 and dist > 0.5 * self.speed * dt:
                u["v"] = 0.9 * u["v"] + 0.1 * dist / dt
            u.update(t=t, p=p, u=new, moved=True)

    def _loop(self, u):
        p, d = u["p"], u["u"]
        ends = u["ends"]
        if len(ends) == 2:
            pts = np.array(ends)
        elif len(ends) == 1:
            e = ends[0]
            along = float((p - e) @ d)
            far = (p + d * self.FAR) if along >= 0 else (e + d * self.FAR)
            pts = np.array([e, far])
        else:
            pts = np.array([p - d * 30.0, p + d * self.FAR])
        return Loop(pts, False, min(max(u["v"], 0.5 * self.speed), 1.5 * self.speed), self.reach)

    def predict(self, t):
        rows = []
        for u in self.units.values():
            if t - u["t"] > self.MAX_AGE or not u["moved"]:
                continue
            lp = self._loop(u)
            s = lp.project(u["p"][0], u["p"][1], math.degrees(math.atan2(u["u"][1], u["u"][0])))
            if s is None:                                              # (off the line it was given: straight on)
                lp = Loop(np.array([u["p"] - u["u"] * 30.0, u["p"] + u["u"] * self.FAR]), False, u["v"], self.reach)
                s = lp.project(u["p"][0], u["p"][1], math.degrees(math.atan2(u["u"][1], u["u"][0])))
                if s is None:
                    continue
            rows += lp.rows(s, u["t"], (t - u["t"]) + HORIZON)
        return np.array(rows, dtype=np.float64).reshape(-1, 7)
