"""Special monsters of MEC that are neither patrols, polylines nor spawners (2026-12-23, the 25 new maps of all_maps):

- **casters** (class Caster): a standing monster that shoots. A shot is a monster created at the caster's centre, going
  straight at `projectileSpeed` over `range`. Two kinds:
    - those that aim: a hero within `range`: the shot goes to where the hero will be if it goes on straight (none when no
      such point is found within 40 units, or for a hero in the air), then `loadTime` s before the next; nothing found: tried
      again every 0.05 s;
    - the blind ones (`isBlind`, Slide Is Magic): every `loadTime` s, whoever is there, along the caster's angle, `nbShots`
      shots in a fan (`firstShotAngle` + i x `shotAngleStep`). All those of a level start with it: one phase per load time;
- **hoppers** (class MonsterTeleport): on one place of a list, then the next one every `period` s, in a loop ("normal") or
  back and forth ("string"); WAIT: stays where it is, HIDE: gone until the next place;
- **wanderers**: standing monsters of a type with `isWanderable`, in a region of the level flagged "wanderable": every
  wanderMinTime + U(0, wanderExtraTime) s (without the minimum the first time) a sign over the head, 0.5 to 2 s later a
  straight walk to a random point of the region less than 1200 units away.

For each kind: what the data of the map says (level_casters, level_hoppers, level_wander), the simulation for the bench
(*Sim) and what the pilot makes of the states of the game (*Tracker). Monster rows as the compiled planner takes them
(fast_planner): x0, y0, vx, vy, t0, t1, reach.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WAIT, HIDE = 1_000_000, 2_000_000       # MonsterTeleport: a "place" that is not one
AIM_TOLERANCE, AIM_STEP = 40.0, 20.0    # Caster: PRECISION_TIR, PRECISION_DIFF_POS_HERO
AIM_RETRY = 0.05                        # Caster: ECART_CHECK
WANDER_FAR = 1200.0
NO_ROWS = np.zeros((0, 7))


def _rows(rows):
    return np.array(rows, dtype=np.float64).reshape(-1, 7)


# ------------------------------------------------------------------------------------------------ casters

@dataclass
class Caster:
    id: int
    x: float
    y: float
    range: float
    speed: float
    load: float
    reach: float            # deadly radius of a shot, hero radius included
    body: float             # deadly radius of the caster itself, without the hero (0: none)
    blind: bool = False
    angles: tuple = ()      # blind: directions of the shots of a volley (degrees)


def caster_types(game_data: dict) -> dict:
    return {c.get("label"): c for c in game_data.get("casterTypes") or []}


def level_casters(level_json: dict, game_data: dict, monster_types: dict, hero_radius: float) -> list:
    types, out = caster_types(game_data), []
    for m in level_json.get("monsters") or []:
        ct = types.get(m.get("casterTypeLabel")) if m.get("monsterClassName") == "Caster" else None
        if ct is None:
            continue
        shot = monster_types.get(ct.get("projectileMonsterTypeLabel")) or {}
        body = monster_types.get(ct.get("casterMonsterTypeLabel")) or {}
        r = float(shot.get("immolationRadius", 0) or 0)
        blind = bool(ct.get("isBlind"))
        a0 = float(m.get("angle", 0) or 0) + float(ct.get("firstShotAngle", 0) or 0)
        out.append(Caster(int(m.get("id", -1)), float(m["x"]), float(m["y"]), float(ct.get("range", 0) or 0),
                          max(float(ct.get("projectileSpeed", 0) or 0), 1.0), max(float(ct.get("loadTime", 1) or 1), 0.05),
                          r + hero_radius if r > 0 else 0.0, float(body.get("immolationRadius", 0) or 0), blind,
                          tuple(a0 + i * float(ct.get("shotAngleStep", 0) or 0)
                                for i in range(int(ct.get("nbShots", 1) or 1))) if blind else ()))
    return out


def aim(cx, cy, reach, shot_speed, x, y, facing, speed):
    """Angle (degrees) at which a caster at (cx, cy) shoots a hero at (x, y) going at `speed` towards `facing`; None: no shot
    (Caster.computeAim)."""
    if math.hypot(x - cx, y - cy) > reach:
        return None
    if speed <= 0.0:
        return math.degrees(math.atan2(y - cy, x - cx))
    ux, uy = math.cos(math.radians(facing)), math.sin(math.radians(facing))
    b = (x - cx) * ux + (y - cy) * uy
    disc = b * b - ((x - cx) ** 2 + (y - cy) ** 2 - reach * reach)
    if disc < 0.0:
        return None
    t = np.arange(0.0, max((-b + math.sqrt(disc)) / speed, 1e-6), AIM_STEP / speed)
    hx, hy = x + ux * speed * t - cx, y + uy * speed * t - cy
    gap = np.abs(np.hypot(hx, hy) - shot_speed * t)         # (the shot goes straight at the hero's place of that moment)
    k = int(np.argmin(gap))
    return math.degrees(math.atan2(hy[k], hx[k])) if gap[k] <= AIM_TOLERANCE else None


class CasterSim:
    """The casters of a level in the bench's world."""

    def __init__(self, casters, seed=0, t0=0.0):
        self.c = [c for c in casters if c.reach > 0.0]
        rng = np.random.default_rng(seed)
        self.next_t = [t0] * len(self.c)
        start = t0 - float(rng.uniform(20.0, 30.0))             # (they all start with the level)
        for k, c in enumerate(self.c):
            if c.blind:
                n = math.floor((t0 - c.range / c.speed - start) / c.load)
                self.next_t[k] = start + n * c.load
        self.shots, self.next_handle, self.fired = [], 2_000_000, 0
        self.advance(t0)

    def _fire(self, c, angle, t):
        a = math.radians(angle)
        self.shots.append((self.next_handle, angle % 360.0, (c.x, c.y, c.speed * math.cos(a), c.speed * math.sin(a), t,
                                                             t + c.range / c.speed, c.reach)))
        self.next_handle += 1
        self.fired += 1

    def advance(self, t, hero=None):
        """hero: (x, y, facing, speed, in the air?) of a living hero, None: nobody to aim at."""
        for k, c in enumerate(self.c):
            if c.blind:
                while self.next_t[k] <= t:
                    for a in c.angles:
                        self._fire(c, a, self.next_t[k])
                    self.next_t[k] += c.load
            elif self.next_t[k] <= t and hero is not None:
                a = aim(c.x, c.y, c.range, c.speed, *hero[:4]) if not hero[4] else None
                self.next_t[k] = t + AIM_RETRY
                if a is not None:
                    self._fire(c, a, t)
                    self.next_t[k] = t + c.load
        self.shots = [s for s in self.shots if s[2][5] > t]

    def rows(self, t):
        return _rows([s[2] for s in self.shots])

    def observations(self, t, x, y, radius):
        """Line H of the game: (handle, x, y, facing, deadly radius without the hero's) of the shots around the hero."""
        out = []
        for handle, angle, r in self.shots:
            px, py = r[0] + r[2] * (t - r[4]), r[1] + r[3] * (t - r[4])
            if r[4] <= t and abs(px - x) < radius and abs(py - y) < radius:
                out.append((handle, px, py, angle))
        return out


class ShotTracker:
    """The shots seen (line H), each on the line from its caster, and the volleys to come of the blind casters."""

    OFF_LINE = 14.0         # units: a shot this far from the line of a caster is not from it
    PHASE_GAIN = 0.2

    def __init__(self, casters):
        self.c = [c for c in casters if c.reach > 0.0]
        self.shots = {}         # handle -> (caster index, angle in radians, time of birth)
        self.seen_t = -1.0
        self.rows_now = []
        self.phase = {}         # load time -> birth of a volley

    def __len__(self):
        return len(self.c)

    def _origin(self, x, y, facing):
        """(caster, distance from it) of a shot at (x, y) going towards `facing`: the nearest one behind it on its line."""
        ux, uy = math.cos(math.radians(facing)), math.sin(math.radians(facing))
        best, choice = math.inf, None
        for k, c in enumerate(self.c):
            dx, dy = x - c.x, y - c.y
            s = dx * ux + dy * uy
            if -self.OFF_LINE <= s <= c.range + 60.0:
                off = abs(dx * uy - dy * ux)
                if c.blind:                     # (its directions are known)
                    gap = min(abs((facing - a + 180.0) % 360.0 - 180.0) for a in c.angles)
                    if gap > 3.0:
                        continue
                if off < self.OFF_LINE + 0.02 * s and off + 0.001 * s < best:
                    best, choice = off + 0.001 * s, (k, max(s, 0.0))
        return choice

    def update(self, t, observations):
        if t <= self.seen_t:
            return
        self.seen_t = t
        rows, kept = [], {}
        for o in observations:
            handle, x, y, facing = o[:4]
            known = self.shots.get(handle)
            if known is not None:
                c = self.c[known[0]]
                if abs(math.hypot(x - c.x, y - c.y) - (t - known[2]) * c.speed) > 80.0:
                    known = None                # (the handle of another shot)
            if known is None:
                got = self._origin(x, y, facing)
                if got is None:
                    continue
                k, s = got
                c = self.c[k]
                known = (k, math.radians(facing), t - s / c.speed)
                if c.blind:
                    self._learn(c, known[2])
            c = self.c[known[0]]
            s = math.hypot(x - c.x, y - c.y)
            a = math.atan2(y - c.y, x - c.x) if s > 60.0 else known[1]      # (its line passes through its caster)
            kept[handle] = (known[0], a, t - s / c.speed)
            rows.append((x, y, c.speed * math.cos(a), c.speed * math.sin(a), t, t + max(c.range - s, 0.0) / c.speed + 0.02, c.reach))
        self.shots, self.rows_now = kept, rows

    def _learn(self, c, born):
        ref = self.phase.get(c.load)
        if ref is None:
            self.phase[c.load] = born
            return
        off = (born - ref + 0.5 * c.load) % c.load - 0.5 * c.load
        n = round((born - ref - off) / c.load)
        self.phase[c.load] = ref + n * c.load + (off if abs(off) > 0.1 else self.PHASE_GAIN * off)

    def predict(self, t, hero=None, horizon=3.0):
        """Rows of the shots seen and of the volleys to come within `horizon` s near the hero (x, y)."""
        out = list(self.rows_now) if t - self.seen_t < 0.5 else []
        for c in self.c:
            ref = self.phase.get(c.load) if c.blind else None
            if ref is None or (hero is not None and math.hypot(hero[0] - c.x, hero[1] - c.y) > c.range + 600.0 * horizon):
                continue
            # (a volley shot less than 0.12 s ago may not be in the state yet)
            born = ref + math.ceil((t - 0.12 - ref) / c.load) * c.load
            while born <= t + horizon:
                for a in c.angles:
                    a = math.radians(a)
                    out.append((c.x, c.y, c.speed * math.cos(a), c.speed * math.sin(a), born, born + c.range / c.speed + 0.02, c.reach))
                born += c.load
        return _rows(out)


# ------------------------------------------------------------------------------------------------ hoppers

@dataclass
class Hopper:
    id: int
    period: float
    places: list            # (x, y) or None (hidden), one per beat of its round
    reach: float


def level_hoppers(level_json: dict, monster_types: dict, hero_radius: float) -> list:
    out = []
    for m in level_json.get("monsters") or []:
        if m.get("monsterClassName") != "MonsterTeleport" or not m.get("xArr"):
            continue
        r = float((monster_types.get(m.get("monsterTypeLabel")) or {}).get("immolationRadius", 0) or 0)
        if r <= 0.0:
            continue
        n = len(m["xArr"])
        order = list(range(n)) if m.get("mode") != "string" or n < 3 else list(range(n)) + list(range(n - 2, 0, -1))
        places, last = [], None
        for turn in range(2):                   # (twice: a WAIT at the head stays on the last place of the round before)
            places = []
            for i in order:
                x, y = float(m["xArr"][i]), float(m["yArr"][i])
                if x == HIDE and y == HIDE:
                    last = None
                elif x != WAIT or y != WAIT:
                    last = (x, y)
                places.append(last)
        out.append(Hopper(int(m.get("id", -1)), max(float(m.get("period", 1) or 1), 0.1), places, r + hero_radius))
    return out


def _hopper_rows(h, k0, t_hop, t, horizon):
    """Rows of a hopper on beat k0 since t_hop, from t to t + horizon."""
    rows, n = [], len(h.places)
    first = max(int(math.floor((t - t_hop) / h.period)), 0)
    for i in range(first, int(math.floor((t + horizon - t_hop) / h.period)) + 1):
        p = h.places[(k0 + i) % n]
        if p is not None:
            rows.append((p[0], p[1], 0.0, 0.0, t_hop + i * h.period, t_hop + (i + 1) * h.period, h.reach))
    return rows


class HopperSim:
    def __init__(self, hoppers, seed=0, t0=0.0):
        self.h = list(hoppers)
        self.t0 = t0 - float(np.random.default_rng(seed).uniform(0.0, 30.0))        # (they start with the level)

    def rows(self, t, ahead):
        return _rows([r for h in self.h for r in _hopper_rows(h, 0, self.t0, t, ahead)])

    def observations(self, t, x, y, radius):
        out = []
        for h in self.h:
            p = h.places[int(math.floor((t - self.t0) / h.period)) % len(h.places)]
            if p is not None and abs(p[0] - x) < radius and abs(p[1] - y) < radius:
                out.append((h.id, p[0], p[1], 0.0))
        return out


class HopperTracker:
    """Where each hopper is and when it goes: the hop is dated by the states before and after it (it is taken to be on both
    places in between); before the first hop seen, all its places are avoided."""

    EDGE = 0.04             # s: a place counts this long before and after

    def __init__(self, hoppers):
        self.h = {h.id: h for h in hoppers}
        self.at = {}            # id -> (time of the last state, beat or None, x, y)
        self.hop = {}           # id -> (beat, earliest, latest time of the hop to it)

    def __len__(self):
        return len(self.h)

    def update(self, t, observations):
        for o in observations:
            h = self.h.get(o[0])
            if h is None:
                continue
            last = self.at.get(h.id)
            if last is not None and t <= last[0]:
                continue
            self.at[h.id] = (t, o[1], o[2])
            if last is None or t - last[0] > 0.5 * h.period or math.hypot(o[1] - last[1], o[2] - last[2]) < 1.0:
                continue
            n = len(h.places)
            for k in range(n):
                p, q = h.places[k], h.places[k - 1]
                if p and q and math.hypot(p[0] - o[1], p[1] - o[2]) < 3.0 and math.hypot(q[0] - last[1], q[1] - last[2]) < 3.0:
                    lo, hi = last[0], t
                    old = self.hop.get(h.id)
                    if old is not None:         # (the window of the same beat narrows from one hop to the next)
                        i = round((0.5 * (lo + hi) - 0.5 * (old[1] + old[2])) / h.period)
                        lo2, hi2 = max(lo, old[1] + i * h.period - 0.002 * i), min(hi, old[2] + i * h.period + 0.002 * i)
                        if lo2 < hi2:
                            lo, hi = lo2, hi2
                    self.hop[h.id] = (k, lo, hi)
                    break

    def predict(self, t, hero=None, horizon=3.0):
        out = []
        for h in self.h.values():
            hop = self.hop.get(h.id)
            if hop is None:
                out += [(p[0], p[1], 0.0, 0.0, t, t + horizon, h.reach) for p in {p for p in h.places if p is not None}]
                continue
            k, lo, hi = hop
            wide = 0.5 * (hi - lo) + self.EDGE
            out += [(r[0], r[1], 0.0, 0.0, r[4] - wide, r[5] + wide, r[6])
                    for r in _hopper_rows(h, k, 0.5 * (lo + hi), t, horizon)]
        return _rows(out)


# ------------------------------------------------------------------------------------------------ wanderers

@dataclass
class Wander:
    regions: list           # (x0, y0, x1, y1)
    mobs: dict              # monster id -> (region index, x, y): those of the data
    speed: float
    reach: float
    minimum: float = 5.0    # wanderMinTime, wanderExtraTime
    extra: float = 7.0
    created: tuple = ()     # monsters the map's script creates at random when the level starts: how many per region


def level_wander(level_json: dict, game_data: dict, monster_types: dict, hero_radius: float, level: int = 0) -> Wander | None:
    regions = [(float(r["minX"]), float(r["minY"]), float(r["maxX"]), float(r["maxY"])) for r in level_json.get("regions") or []
               if "wanderable" in (r.get("flags") or [])]
    kinds = {k: t for k, t in monster_types.items() if t.get("isWanderable")}
    if not regions or not kinds:
        return None
    mobs, used = {}, None
    for m in level_json.get("monsters") or []:
        if m.get("monsterClassName") != "MonsterNoMove" or m.get("monsterTypeLabel") not in kinds or "id" not in m:
            continue
        for k, r in enumerate(regions):
            if r[0] <= m["x"] <= r[2] and r[1] <= m["y"] <= r[3]:
                mobs[int(m["id"])], used = (k, float(m["x"]), float(m["y"])), m["monsterTypeLabel"]
                break
    g = game_data.get("gameData") or {}
    low, extra, created = float(g.get("wanderMinTime", 5) or 0), float(g.get("wanderExtraTime", 7) or 0), ()
    if not mobs:
        # Slide Kitty: no monster in the data, its script creates them at each start: 0.05 per tile and per level number, and
        # shortens the waits (min 5 - level / 2, extra 7 - level)
        used = sorted(kinds)[0]
        created = tuple(int((r[2] - r[0]) * (r[3] - r[1]) / 16384.0 * 0.05 * (level + 1)) for r in regions)
        low, extra = max(5.0 - 0.5 * level, 0.0), max(7.0 - level, 0.0)
    t = kinds[used]
    return Wander(regions, mobs, float(t.get("speed", 400) or 400), float(t.get("immolationRadius", 0) or 0) + hero_radius,
                  low, extra, created)


class WandererSim:
    def __init__(self, w: Wander, seed=0, t0=0.0):
        self.w, self.rng = w, np.random.default_rng(seed)
        self.m = []             # [id, region, x, y, vx, vy, t0, t1, time of the next walk]
        for mid, (k, x, y) in w.mobs.items():
            self.m.append([mid, k, x, y, 0.0, 0.0, t0, t0, t0 + self._wait(first=True)])
        for k, n in enumerate(w.created):
            r = w.regions[k]
            for _ in range(n):
                self.m.append([900_000 + len(self.m), k, float(self.rng.uniform(r[0], r[2])), float(self.rng.uniform(r[1], r[3])),
                               0.0, 0.0, t0, t0, t0 + self._wait(first=True)])

    def _wait(self, first=False):
        return float(self.rng.uniform(0.0, 1.0)) * self.w.extra + (0.0 if first else self.w.minimum) + float(self.rng.uniform(0.5, 2.0))

    def _place(self, m, t):
        s = min(max(t - m[6], 0.0), m[7] - m[6])
        return m[2] + m[4] * s, m[3] + m[5] * s

    def advance(self, t):
        for m in self.m:
            while m[8] <= t:
                x, y = self._place(m, m[8])
                r = self.w.regions[m[1]]
                for _ in range(20):
                    tx, ty = float(self.rng.uniform(r[0], r[2])), float(self.rng.uniform(r[1], r[3]))
                    if math.hypot(tx - x, ty - y) < WANDER_FAR:
                        break
                d = max(math.hypot(tx - x, ty - y), 1e-6)
                m[2:8] = [x, y, (tx - x) / d * self.w.speed, (ty - y) / d * self.w.speed, m[8], m[8] + d / self.w.speed]
                m[8] += self._wait()

    def rows(self, t, ahead):
        self.advance(t + ahead)
        out = []
        for m in self.m:
            if m[7] > t:
                out.append((m[2], m[3], m[4], m[5], m[6], m[7], self.w.reach))
            x, y = self._place(m, m[7])
            out.append((x, y, 0.0, 0.0, m[7], m[7] + 1e6, self.w.reach))
        return _rows(out)

    def observations(self, t, x, y, radius):
        out = []
        for m in self.m:
            px, py = self._place(m, t)
            if abs(px - x) < radius and abs(py - y) < radius:
                out.append((m[0], px, py, math.degrees(math.atan2(m[5], m[4])) % 360.0 if m[4] or m[5] else 0.0))
        return out


class WanderTracker:
    """The wanderers seen: one that moves goes on straight up to the edge of its region (where it stops is not known), one
    that stands stays."""

    STILL = 0.25            # share of its speed under which it stands
    FORGET = 1.5            # s

    def __init__(self, w: Wander, known_ids=()):
        self.w = w
        self.known = {int(i) for i in known_ids}        # (the monsters of the data that are something else)
        self.at = {}            # id -> [t, x, y, vx, vy]

    def update(self, t, observations):
        for mid, x, y, facing in observations:
            if mid not in self.w.mobs and (self.w.mobs or mid in self.known):
                continue
            u = self.at.get(mid)
            if u is None or t - u[0] > 0.5:
                self.at[mid] = [t, x, y, 0.0, 0.0]
                continue
            dt = t - u[0]
            if dt <= 0.0:
                continue
            dx, dy = x - u[1], y - u[2]
            v = math.hypot(dx, dy) / dt
            if v < self.STILL * self.w.speed:
                vx = vy = 0.0
            else:
                vx, vy = dx / math.hypot(dx, dy) * self.w.speed, dy / math.hypot(dx, dy) * self.w.speed
                if u[3] or u[4]:                # (the way seen over two steps: the places are given to the unit)
                    vx, vy = 0.5 * (vx + u[3]), 0.5 * (vy + u[4])
            self.at[mid] = [t, x, y, vx, vy]

    def _stays(self, x, y, vx, vy):
        """Time until it leaves the region it is in (3 s at most)."""
        best = 0.0
        for x0, y0, x1, y1 in self.w.regions:
            if x0 - 20 <= x <= x1 + 20 and y0 - 20 <= y <= y1 + 20:
                tx = (x1 - x) / vx if vx > 1.0 else (x0 - x) / vx if vx < -1.0 else 9.0
                ty = (y1 - y) / vy if vy > 1.0 else (y0 - y) / vy if vy < -1.0 else 9.0
                best = max(best, min(tx, ty))
        return min(max(best, 0.1), 3.0)

    def predict(self, t, hero=None, horizon=3.0, reach=2200.0):
        out = []
        for mid, (tu, x, y, vx, vy) in list(self.at.items()):
            if hero is not None and (abs(x - hero[0]) > reach or abs(y - hero[1]) > reach):
                continue
            if vx or vy:
                if t - tu > self.FORGET:
                    continue
                s = self._stays(x, y, vx, vy)
                out.append((x, y, vx, vy, tu, tu + s, self.w.reach))
                out.append((x + vx * s, y + vy * s, 0.0, 0.0, tu + s, t + horizon, self.w.reach))
            else:
                out.append((x, y, 0.0, 0.0, tu, t + horizon, self.w.reach))
        return _rows(out)
