"""Mortars of MEC: monsters that shell a fixed point of the ground (attackGroundX/Y), on Alpha Slide (levels 1 to 5, 7).

What the map script does (Death/MortarSplash, Monster.doAttackGroundPos):
- the monster's unit is ordered to "attackground" its point, `attackGroundDelay` s after it is made, and fires again
  every cooldown of its weapon (the unit's own data, war3map.w3u: ua1c; 3.5 s for a plain Mortar Team);
- an invisible sensor stands on the point; when a shell hits it, every hero within the splash areas of the weapon takes a
  share of the damage, the distance counted from the hero's centre less its collision and globals.mortarAreaShift (on
  Alpha Slide: 25 and -25, i.e. the plain distance of the centres): full (ua1f), medium (ua1h), small (ua1q). The heroes
  died 43 to 97 units from the points (2026-11-19): the small area (84) is counted as deadly.
The planner did not know them: the AIs slid through the shelled corridors of level 2 at any time (3 deaths there).

The model (MortarModel): each mortar hits its point every `period` s; once an impact has been seen (line W of the
state, bridge/control.lua: the tick of the last shell of each mortar), the next ones are known, and each is a deadly disc
for a short while around its moment: rows of the "straight-line monsters" (x, y, vx, vy, t0, t1, reach) the planner
already handles (fast_planner: lin_*). Until a mortar has been seen to fire, nothing is assumed.
"""
from __future__ import annotations

import math
import struct

import numpy as np

DEFAULT_COOLDOWN = 3.5          # Mortar Team (hmtm)
DEFAULT_SMALL_AREA = 150.0
WINDOW = 0.10                   # s: an impact counts this long before and after its moment (ticks, lead of the state)
_weapons = {}                   # map path -> {unit type id: (cooldown, small area)}


def _parse_w3u(data: bytes) -> dict:
    """{unit type id: {field: value}} of the object data of a map (war3map.w3u, versions 2 and 3)."""
    p = 0
    ver, = struct.unpack_from("<i", data, p)
    p += 4
    out = {}
    for _ in range(2):
        n, = struct.unpack_from("<i", data, p)
        p += 4
        for _ in range(n):
            orig = data[p:p + 4].decode("latin1")
            new = data[p + 4:p + 8].decode("latin1").strip("\0")
            p += 8
            sets = 1
            if ver >= 3:
                sets, = struct.unpack_from("<i", data, p)
                p += 4
            mods = {}
            for _ in range(sets):
                if ver >= 3:
                    p += 4
                m, = struct.unpack_from("<i", data, p)
                p += 4
                for _ in range(m):
                    mid = data[p:p + 4].decode("latin1")
                    t, = struct.unpack_from("<i", data, p + 4)
                    p += 8
                    if t == 0:
                        v, = struct.unpack_from("<i", data, p)
                        p += 4
                    elif t in (1, 2):
                        v, = struct.unpack_from("<f", data, p)
                        p += 4
                    else:
                        e = data.index(b"\0", p)
                        v = data[p:e].decode("utf8", "replace")
                        p = e + 1
                    p += 4
                    mods[mid] = v
            out[new or orig] = (orig, mods)
    return out


def weapons(map_path: str) -> dict:
    """{unit type id: (cooldown, small splash area)} of the units of the map whose data the map changes."""
    if map_path not in _weapons:
        res = {}
        try:
            from .mapdata import MPQArchive
            arc = MPQArchive(map_path)
            if arc.has_file("war3map.w3u"):
                for uid, (orig, mods) in _parse_w3u(arc.read_file("war3map.w3u")).items():
                    res[uid] = (float(mods.get("ua1c", DEFAULT_COOLDOWN)), float(mods.get("ua1q", DEFAULT_SMALL_AREA)))
        except Exception:               # (no data: the defaults of the Mortar Team)
            pass
        _weapons[map_path] = res
    return _weapons[map_path]


def mortar_table(level_json: dict, monster_types: dict, map_path: str | None) -> np.ndarray:
    """(k, 6): monster id, x, y of the point shelled, period (s), deadly radius (from the hero's centre), delay (s)."""
    rows = []
    wp = None
    for m in level_json.get("monsters") or []:
        if m.get("attackGroundX") is None or m.get("attackGroundY") is None or "id" not in m:
            continue
        if wp is None:
            wp = weapons(map_path) if map_path else {}
        uid = monster_types.get(m.get("monsterTypeLabel"), {}).get("unitTypeId")
        cd, small = wp.get(uid, (DEFAULT_COOLDOWN, DEFAULT_SMALL_AREA))
        if cd <= 0.0:
            continue
        rows.append((int(m["id"]), float(m["attackGroundX"]), float(m["attackGroundY"]), cd, small,
                     float(m.get("attackGroundDelay") or 0.0)))
    return np.array(rows, dtype=np.float64).reshape(-1, 6)


class MortarModel:
    """When each mortar of a level hits next: from the impacts seen (observe)."""

    def __init__(self, table: np.ndarray):
        self.table = np.asarray(table, dtype=np.float64).reshape(-1, 6)
        self.index = {int(r[0]): k for k, r in enumerate(self.table)}
        self.last = {}                  # row -> game time of the last impact seen

    def __len__(self):
        return len(self.table)

    def observe(self, impacts: dict):
        """impacts: {monster id: game time of its last impact} (line W)."""
        for mid, t in impacts.items():
            k = self.index.get(int(mid))
            if k is not None:
                self.last[k] = float(t)

    def beside(self, x: float, y: float) -> bool:
        """Do shells fall on (x, y)? A death there is not one by the ground."""
        return bool((np.hypot(self.table[:, 1] - x, self.table[:, 2] - y) <= self.table[:, 4] + 40.0).any())

    def rows(self, t: float, span: float, margin: float = 0.0) -> np.ndarray:
        """Impacts between t and t + span, as straight-line monsters standing still: (x, y, 0, 0, t0, t1, reach)."""
        out = []
        for k, t_last in self.last.items():
            _, x, y, period, r, _ = self.table[k]
            n = math.ceil((t - WINDOW - t_last) / period)
            ti = t_last + max(n, 1) * period
            while ti - WINDOW <= t + span:
                out.append((x, y, 0.0, 0.0, ti - WINDOW, ti + WINDOW, r + margin))
                ti += period
        return np.array(out, dtype=np.float64).reshape(-1, 7)
