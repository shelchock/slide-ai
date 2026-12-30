"""Units of the map's own script that kill (2026-12-23): not monsters of MEC, in none of its lists.

MEC finds the contacts of its own monsters, but the damage taken by the hero's invisible unit still counts as a touch
(InvisUnit_is_getting_damage): any other unit kills when its unit type carries an immolation in the object data of the map
(`uabi`: an ability based on ANpi, its radius `aare`). Some triggers also kill the heroes within a distance of a unit
(GetUnitsInRangeOfLocAll(200, GetUnitLoc(gg_unit_..)): the boss of Peon Slide level 1).

killer_model(map) works out, from the object data and by running the triggers (mapscript.py):
  "types":    {unit type: [radius without the hero's, speed]}
  "standing": [[type, x, y]]        placed on the map and still: ordinary standing monsters (mark_level gives them to the level)
  "gates":    [{"rect", "seconds", "units"}]     standing units that go away for a while when a hero enters a region (slideme8
              level 4): a switch of MEC (switches.py), written as one in the data of the level
  "pulses":   [{"trigger", "period", "rows"}]    units a timer makes and takes away, always the same way (the lightnings of
              slideme6, the boss of Peon): rows x, y, vx, vy, t0, t1, type within a period
  "deliveries": [{"rect", "type"}]          not killers: a monster of MEC of this unit type that nothing touches falls when a hero
              carrying a meteor enters the region (the kodo of Peon Slide level 1, shot by a rifleman): a monster to bring
              down whose throw zone is the region (goals.py)
Everything else (Slideme4's chaser) is followed from the states: line J of the game (KillerTracker).
"""
from __future__ import annotations

import math
import re

import numpy as np

KILLERS_VERSION = 2
FIRST_ID = 250_000              # ids given to the standing units in the data of a level (MEC's are far below)
STEP = 0.05
SAME = 48.0                     # units: a unit made this near a standing one that went away is that one, back
IMMOLATION = "ANpi"
_IN_RANGE = re.compile(r"GetUnitsInRangeOfLocAll\(\s*([\d.]+)\s*,\s*GetUnitLoc\(gg_unit_(\w{4})_\d+\)\)")


def _objects(data: bytes, levels: bool) -> dict:
    """{id: (base id, [(field, value)])} of war3map.w3u / .w3a (`levels`: the abilities have a level and a pointer more)."""
    import struct
    p, ver, out = 4, struct.unpack_from("<i", data, 0)[0], {}

    def integer():
        nonlocal p
        p += 4
        return struct.unpack_from("<i", data, p - 4)[0]

    def code():
        nonlocal p
        p += 4
        return data[p - 4:p].decode("latin1").strip("\0")
    for _ in range(2):
        for _ in range(integer()):
            base, own, mods = code(), code(), []
            for _ in range(integer() if ver >= 3 else 1):
                if ver >= 3:
                    p += 4
                for _ in range(integer()):
                    field, kind = code(), integer()
                    if levels:
                        p += 8
                    if kind == 0:
                        value = integer()
                    elif kind in (1, 2):
                        value = struct.unpack_from("<f", data, p)[0]
                        p += 4
                    else:
                        e = data.index(b"\0", p)
                        value, p = data[p:e].decode("utf8", "replace"), e + 1
                    p += 4
                    mods.append((field, value))
            out[own or base] = (base, mods)
    return out


def killer_types(units: dict, abilities: dict, lua: str) -> dict:
    """{unit type: [radius, speed]} of the types that kill among those the World Editor's part of the script names."""
    radius = {}
    for a, (base, mods) in abilities.items():
        if base == IMMOLATION:
            radius[a] = max([float(v) for f, v in mods if f == "aare"] or [0.0])
    out = {}
    for u, (base, mods) in units.items():
        d = dict(mods)
        r = max([radius.get(a, 0.0) for a in str(d.get("uabi") or "").split(",")] or [0.0])
        if r > 0.0 and re.search(r'"%s"|gg_unit_%s_' % (re.escape(u), re.escape(u)), lua):
            out[u] = [r, float(d.get("umvs", 270) or 0)]
    for r, u in _IN_RANGE.findall(lua):
        if "Hero2Escaper(GetEnumUnit())" in lua:
            out.setdefault(u, [max(float(r) - 25.0, 1.0), 0.0])
    return out


def deliveries(script, entries) -> list:
    """Regions whose trigger looks for an item in the slot of the hero that enters and kills every unit of a type."""
    out = []
    for trig, rect in entries:
        body = script.bodies.get(trig, "")
        if "GetItemTypeId(UnitItemInSlotBJ(GetEnteringUnit()" in body and "KillUnit(GetEnumUnit())" in body:
            for ty in sorted(set(re.findall(r'GetUnitsOfTypeIdAll\(FourCC\("(\w{4})"\)\)', body))):
                out.append({"rect": list(rect), "type": ty})
    return out


def _segments(samples, reach_step=30.0):
    """Rows (x, y, vx, vy, t0, t1) of one unit seen at [(t, x, y)] every STEP: straight pieces at constant speed."""
    rows, k = [], 0
    while k < len(samples):
        t0, x0, y0 = samples[k]
        j = k + 1
        vx = vy = 0.0
        if j < len(samples):
            vx, vy = (samples[j][1] - x0) / (samples[j][0] - t0), (samples[j][2] - y0) / (samples[j][0] - t0)
            while j < len(samples) and math.hypot(x0 + vx * (samples[j][0] - t0) - samples[j][1],
                                                  y0 + vy * (samples[j][0] - t0) - samples[j][2]) < reach_step:
                j += 1
        rows.append([round(x0, 1), round(y0, 1), round(vx, 1), round(vy, 1), round(t0, 3), round(samples[j - 1][0] + STEP, 3)])
        k = j
    return rows


def killer_model(lua_source, w3u: bytes | None, w3a: bytes | None) -> dict:
    """See the module. {} for a map with none. ImportError without lupa when its script has to be run."""
    from .mapscript import PARK, MapScript, ScriptWorld
    script = MapScript(lua_source)                          # (only what the World Editor wrote, not MEC's code)
    try:
        types = killer_types(_objects(w3u, False) if w3u else {}, _objects(w3a, True) if w3a else {},
                             "\n".join([script.source] + list(script.inits)))
    except Exception:                                       # (object data not read: the map is played as before)
        return {}
    carried = "GetItemTypeId(UnitItemInSlotBJ(GetEnteringUnit()" in script.source
    if not types and not carried:
        return {}
    script.speeds.update({u: v[1] for u, v in types.items()})

    def run(seconds, force=(), rect=None):
        """[(t, {id: (type, x, y)})] of the visible killers every STEP."""
        w = ScriptWorld(script)
        for t in force:
            w.lua.eval("gg_trg_" + t)["on"] = True
        if rect is not None:
            w.hero(0, 0.5 * (rect[0] + rect[2]), 0.5 * (rect[1] + rect[3]))
        out = []
        for k in range(int(seconds / STEP)):
            w.step(STEP)
            if rect is not None and k == 1:
                w.hero(0, PARK, PARK)
            out.append((w.now, {i: (ty, x, y) for i, ty, x, y, _, hidden in w.units() if ty in types and not hidden}))
        return out, w

    idle, world = run(3.0)
    first, last = idle[0][1], idle[-1][1]
    standing = [[ty, round(x, 1), round(y, 1)] for i, (ty, x, y) in last.items() if first.get(i) == (ty, x, y)]
    placed = {(ty, round(x), round(y)) for ty, x, y in standing}

    def missing(units):                         # (made again a few units away: the same one)
        return {q for q in placed if not any(ty == q[0] and math.hypot(x - q[1], y - q[2]) < SAME for ty, x, y in units.values())}

    def is_placed(ty, x, y):
        return any(ty == q[0] and math.hypot(x - q[1], y - q[2]) < SAME for q in placed)

    gates, pulses, done = [], [], set()
    bodies = script.bodies
    for trig, rect in world.entries():
        body = bodies.get(trig, "")
        if rect in done or not re.search(r"(Kill|Remove)Unit\(", body) or not any('"%s"' % u in body or "gg_unit_%s_" % u in body for u in types):
            continue
        done.add(rect)
        seen, _ = run(20.0, (trig,), rect)
        away = {}
        for t, units in seen:
            for q in missing(units):
                away.setdefault(q, []).append(t)
        if away:
            back = max(ts[-1] for ts in away.values())
            start = min(ts[0] for ts in away.values())
            gates.append({"trigger": trig, "rect": list(rect), "seconds": 0.0 if back > 19.5 else round(back - start, 1),
                          "units": [list(q) for q in sorted(away)]})
    for trig, period in re.findall(r"TriggerRegisterTimerEventPeriodic\(gg_trg_(\w+),\s*([\d.]+)\)", script.source):
        period = float(period)
        if period < 1.0 or period > 60.0:
            continue
        seen, _ = run(3.0 * period + 0.2, (trig,))
        tracks = {}
        for t, units in seen:
            if 2.0 * period - 1e-6 <= t < 3.0 * period - 1e-6:
                for i, (ty, x, y) in units.items():
                    if not is_placed(ty, x, y):
                        tracks.setdefault((i, ty), []).append((round(t - 2.0 * period, 3), x, y))
        rows = []
        for (_, ty), track in tracks.items():
            rows += [r + [ty] for r in _segments(track)]
        if rows and any(t0 > 0.0 or t1 < period - STEP for *_, t0, t1, _ in rows):
            pulses.append({"trigger": trig, "period": period, "rows": sorted(rows, key=lambda r: (r[4], r[0]))})
    return {"types": types, "standing": standing, "gates": gates, "pulses": pulses,
            "deliveries": deliveries(script, world.entries()) if carried else []}


def mark_deliveries(level_json: dict, monster_types: dict, model: dict):
    for d in model.get("deliveries") or []:
        for m in level_json.get("monsters") or []:
            if m.get("monsterClassName") == "MonsterNoMove" and level_json.get("meteors") and (
                    monster_types.get(m.get("monsterTypeLabel"), {}).get("unitTypeId") == d["type"]):
                m["_delivery"] = d["rect"]


def delivered_text(model: dict) -> str:
    """The unit types of the monsters brought down that way, for control.lua (line B)."""
    return ",".join(sorted({d["type"] for d in (model or {}).get("deliveries") or []}))


def mark_level(level_json: dict, model: dict, label="_script_"):
    """Gives a level the standing units of the script that lie in it, as standing monsters, and their gates as switches of MEC.
    The monster types they need are in killer_monster_types."""
    pts = [(m.get("x", m.get("x1")), m.get("y", m.get("y1"))) for m in level_json.get("monsters") or []]
    for e in (level_json.get("start"), level_json.get("end")):
        if e:
            pts += [(e["minX"], e["minY"]), (e["maxX"], e["maxY"])]
    pts = [p for p in pts if p[0] is not None and p[1] is not None]
    if not pts:
        return
    x0, y0, x1, y1 = (f(p[k] for p in pts) for f, k in ((min, 0), (min, 1), (max, 0), (max, 1)))
    ids = {}
    for k, (ty, x, y) in enumerate(model.get("standing") or []):
        if x0 <= x <= x1 and y0 <= y <= y1:
            ids[(ty, round(x), round(y))] = FIRST_ID + k
            level_json.setdefault("monsters", []).append({"id": FIRST_ID + k, "monsterClassName": "MonsterNoMove", "monsterTypeLabel": label + ty,
                                                          "x": x, "y": y, "angle": 0, "_script": True})
    for k, g in enumerate(model.get("gates") or []):
        blocks = [ids[tuple(u)] for u in g["units"] if tuple(u) in ids]
        if blocks:
            r = g["rect"]
            t = FIRST_ID + 5000 + k
            level_json["monsters"].append({"id": t, "monsterClassName": "MonsterNoMove", "monsterTypeLabel": label + "gate", "x": 0.5 * (r[0] + r[2]),
                                           "y": 0.5 * (r[1] + r[3]), "angle": 0, "_script": True})
            level_json.setdefault("clearMobs", []).append({"triggerMobId": t, "blockMobsIds": blocks, "disableDuration": g["seconds"]})


def killers_text(model: dict) -> str:
    """The unit types line J of the state is about, for control.lua: "cccc,h004"."""
    return ",".join(sorted(model.get("types") or {})) if model else ""


def killer_monster_types(model: dict, label="_script_") -> list:
    out = [{"label": label + ty, "immolationRadius": v[0], "speed": v[1], "isClickable": False, "unitTypeId": ty} for ty, v in model["types"].items()]
    half = min([min(g["rect"][2] - g["rect"][0], g["rect"][3] - g["rect"][1]) / 2.0 for g in model.get("gates") or []] or [32.0])
    return out + [{"label": label + "gate", "immolationRadius": max(half - 25.0, 1.0), "speed": 0.0, "isClickable": False}]


def level_pulses(model: dict, box, hero_radius: float) -> list:
    """[(period, rows x, y, vx, vy, t0, t1, reach)] of the pulses with units in the box of a level."""
    out = []
    for p in model.get("pulses") or []:
        rows = np.array([r[:6] + [model["types"][r[6]][0] + hero_radius] for r in p["rows"]], dtype=np.float64).reshape(-1, 7)
        inside = (rows[:, 0] >= box[0]) & (rows[:, 0] <= box[2]) & (rows[:, 1] >= box[1]) & (rows[:, 1] <= box[3])
        if inside.any():
            out.append((float(p["period"]), rows))
    return out


class KillerTracker:
    """The killers of the script seen in the states (line J: number, x, y, facing, type), and the pulses to come."""

    NEAR = 1600.0               # units: a pulse is dated only by what happens well within what the game reports
    EDGE = 0.06

    def __init__(self, model: dict, pulses, hero_radius: float):
        self.types = {ty: v[0] + hero_radius for ty, v in (model.get("types") or {}).items()}
        self.pulses = pulses
        self.standing = [(x, y) for _, x, y in model.get("standing") or []]
        self.at = {}                    # number -> [t, x, y, vx, vy, reach]
        self.t = None
        self.phase = [None] * len(pulses)       # [earliest, latest] time a period starts
        self.on = [None] * len(pulses)          # was a unit of the pulse there in the last state?
        self.none_since = [None] * len(pulses)  # near it, and none of its units there, since
        self.spans = []
        for period, rows in pulses:             # when some unit of the pulse is there (those that are always there left out)
            edges = sorted((r[4], r[5]) for r in rows if r[5] - r[4] < period - 0.1)
            merged = [list(edges[0])] if edges else []
            for a, b in edges[1:]:
                if a <= merged[-1][1] + 0.02:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            self.spans.append(merged)

    def __len__(self):
        return len(self.types)

    def _of_pulse(self, k, x, y):
        rows = self.pulses[k][1]
        rows = rows[rows[:, 5] - rows[:, 4] < self.pulses[k][0] - 0.1]
        if not len(rows):
            return False
        ln = np.maximum(np.hypot(rows[:, 2], rows[:, 3]), 1e-9)
        s = np.clip(((x - rows[:, 0]) * rows[:, 2] + (y - rows[:, 1]) * rows[:, 3]) / ln ** 2, 0.0, rows[:, 5] - rows[:, 4])
        return bool((np.hypot(rows[:, 0] + rows[:, 2] * s - x, rows[:, 1] + rows[:, 3] * s - y) < 40.0).any())

    def update(self, t, observations, hero):
        if self.t is not None and t <= self.t:
            return
        before, self.t = self.t, t
        now, pulsing = {}, [False] * len(self.pulses)
        for number, x, y, _, ty in observations:
            if ty not in self.types or any(abs(x - sx) < 5.0 and abs(y - sy) < 5.0 for sx, sy in self.standing):
                continue
            k = next((k for k in range(len(self.pulses)) if self._of_pulse(k, x, y)), None)
            if k is not None:
                pulsing[k] = True
            u = self.at.get(number)
            vx = vy = 0.0
            if u is not None and 0.0 < t - u[0] < 0.5 and math.hypot(x - u[1], y - u[2]) < 1200.0 * (t - u[0]):
                vx, vy = (x - u[1]) / (t - u[0]), (y - u[2]) / (t - u[0])
            now[number] = [t, x, y, vx, vy, self.types[ty], k]
        self.at = now
        for k, (period, rows) in enumerate(self.pulses):
            close = bool((np.hypot(rows[:, 0] - hero[0], rows[:, 1] - hero[1]) < self.NEAR).any())
            was, self.on[k] = self.on[k], pulsing[k] if close else None
            if not close or pulsing[k]:
                self.none_since[k] = None
            elif self.none_since[k] is None:
                self.none_since[k] = t
            elif t - self.none_since[k] > period + 0.3:
                self.phase[k] = "off"           # (its timer does not run: that of another level)
            if pulsing[k] and self.phase[k] == "off":
                self.phase[k] = None
            if not close or was is None or was == pulsing[k] or before is None or t - before > 0.5 or len(self.spans[k]) != 1:
                continue
            edge = self.spans[k][0][0 if pulsing[k] else 1]
            lo, hi = before - edge, t - edge
            old = self.phase[k] if self.phase[k] != "off" else None
            if old is not None:
                n = round((0.5 * (lo + hi) - 0.5 * (old[0] + old[1])) / period)
                lo2, hi2 = max(lo, old[0] + n * period - 0.003 * abs(n)), min(hi, old[1] + n * period + 0.003 * abs(n))
                if lo2 < hi2:
                    lo, hi = lo2, hi2
            self.phase[k] = [lo, hi]

    def predict(self, t, hero=None, horizon=3.0):
        out = []
        for u in self.at.values():
            if u[6] is not None and self.phase[u[6]] not in (None, "off"):
                continue                        # (its pulse says it better)
            out.append((u[1], u[2], u[3], u[4], u[0], u[0] + (horizon if u[6] is None else 0.5), u[5]))
        for k, (period, rows) in enumerate(self.pulses):
            if hero is not None and not (np.hypot(rows[:, 0] - hero[0], rows[:, 1] - hero[1]) < 2600.0).any():
                continue
            if self.phase[k] == "off":
                continue
            if self.phase[k] is None:           # (not dated yet: kept away from)
                out += [(r[0], r[1], r[2], r[3], t, t + min(r[5] - r[4], horizon) if r[2] or r[3] else t + horizon, r[6]) for r in rows]
                continue
            lo, hi = self.phase[k]
            wide = 0.5 * (hi - lo) + self.EDGE
            for n in range(int(math.floor((t - hi) / period)), int(math.floor((t + horizon - lo) / period)) + 1):
                t0 = 0.5 * (lo + hi) + n * period
                for r in rows:
                    a, b = t0 + r[4] - wide, t0 + r[5] + wide
                    if b >= t and a <= t + horizon:
                        out.append((r[0] - r[2] * wide, r[1] - r[3] * wide, r[2], r[3], a, b, r[6]))
        return np.array(out, dtype=np.float64).reshape(-1, 7)
