"""Portals and switches of MEC (portalMobs, clearMobs): monsters that do not kill.

In MEC (touchMonster) a hero touching the monster of a portal is carried to the other monster of the pair (after
`freezeDuration` seconds), and the monster of a clear mob (a switch) clears its "block" monsters for a while; neither
kills. Everything else that touches a hero does. The planner used to avoid these monsters like any other (a portal
standing in a corridor was a wall) and knew nothing of where it leads.

  - `harmless_ids`: monsters that must not count as deadly (portal ends, switch triggers);
  - `portal_links`: links of the distance fields (like the jumps and the lanes): from every cell around one end of a
    portal to the cell of the other end. A hero that goes there is moved by the game; the pilot, which sees a jump of
    the hero's position, starts planning again from where it lands.
Not handled: the effect of a switch (which monsters it clears and for how long): the blocks stay deadly.
"""
from __future__ import annotations

import math

import numpy as np

PORTALS_VERSION = 8          # caches of the levels with portals (2: one way per monster, its last record: _effective;
                             # 3: no link from a landing that sends on elsewhere: portal_pairs; 4: no trigger without
                             # immolation, MEC touches it not)
TRIGGER_REACH = 60.0        # cells within this of an end of a portal are linked to the other end


def _position(m: dict):
    if "x" in m and "y" in m:
        return float(m["x"]), float(m["y"])
    if "x1" in m and "x2" in m:
        return (m["x1"] + m["x2"]) / 2.0, (m["y1"] + m["y2"]) / 2.0
    if m.get("xArr"):
        return float(m["xArr"][0]), float(m["yArr"][0])
    return None


def _by_id(level_json: dict) -> dict:
    from .level import monster_id
    return {monster_id(m, k): m for k, m in enumerate(level_json["monsters"])}


RING_WAIT = 600.0            # units: what waiting for the right moment to be sent to a turning monster is worth on the course


def ring_places(level_json: dict) -> dict:
    """{monster id: (centre x, y, radius, degrees per second)} of the monsters turning round a still one (circleMobs): a portal
    that sends to one of them lands the hero where it is at that moment (Slideme4 level 7: a square of portals round a hole, the
    way on is on the other side of it)."""
    byid, out = _by_id(level_json), {}
    for c in level_json.get("circleMobs") or []:
        main, ids = byid.get(int(c["mainMobId"])), c.get("blockMobsIds") or []
        if main is None or main.get("monsterClassName", "MonsterNoMove") != "MonsterNoMove" or c.get("shape", "circle") != "circle" or not ids:
            continue
        x, y = _position(main)
        for mid in ids:
            out[int(mid)] = (x, y, float(c.get("radius", 0)), float(c.get("rotationSpeed", 0)) * (1.0 if c.get("direction") == "ccw" else -1.0))
    return out


def portals_version(level_json: dict, monster_types: dict | None = None) -> int:
    """PORTALS_VERSION, or another number for the levels whose links changed since without the others having to be computed again."""
    from .level import monster_id
    rings = ring_places(level_json)
    ids = {id(m): monster_id(m, k) for k, m in enumerate(level_json["monsters"])}
    return PORTALS_VERSION + (100 if rings and any(ids[id(d)] in rings for _, d, _ in _effective(level_json, monster_types)) else 0)


def harmless_ids(level_json: dict) -> set:
    ids = set()
    for p in level_json.get("portalMobs") or []:
        for k in ("triggerMobId", "targetMobId"):
            if p.get(k) is not None:
                ids.add(int(p[k]))
    for c in level_json.get("clearMobs") or []:
        if c.get("triggerMobId") is not None:
            ids.add(int(c["triggerMobId"]))
    # jump pads (a monster with "jumpPad"): touching one makes the hero jump (MEC: escaper.setOldDiffZ(jumpPad)), it does
    # not kill (Troll Slide, slideme13; level.jump_pads)
    from .level import monster_id
    for k, m in enumerate(level_json.get("monsters") or []):
        if m.get("jumpPad"):
            ids.add(monster_id(m, k))
    return ids


def jump_pad_ids(level_json: dict) -> list:
    """Ids of the monsters of jump_pads, in its order."""
    from .level import monster_id
    return [monster_id(m, k) for k, m in enumerate(level_json.get("monsters") or []) if m.get("jumpPad") and _position(m)]


def jump_pads(level_json: dict, monster_types: dict, hero_radius: float):
    """(k, 4) array: x, y, reach (the monster's deadly radius + the hero's), strength (jumpPad: the oldDiffZ it gives)."""
    rows = []
    for m in level_json.get("monsters") or []:
        j = m.get("jumpPad")
        if not j:
            continue
        pos = _position(m)
        if pos is None:
            continue
        r = float(monster_types.get(m.get("monsterTypeLabel"), {}).get("immolationRadius", 0) or 0) + hero_radius
        rows.append((pos[0], pos[1], r, float(j)))
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def _effective(level_json: dict, monster_types: dict | None = None) -> list:
    """[(touched monster, destination monster, record)]: where each monster of a portal sends the hero. In MEC a monster holds
    ONE portal: every record naming it (as trigger or as target) replaces the one before (Monster.setPortalMob), and touching
    it activates that last record only, which sends the hero to the record's other end (not from the target of a one-way
    portal; nowhere if the record has no target). Some maps keep old records: on slideme11 level 7 the triggers 1336, 1338
    and 1340 appear first with the target 964 (back near the start) and last with 1351 (near the finish), and 964 last with
    1340. Taken all, both ways, the model sent the hero back and forth between 964 and the triggers (40 deaths a game).
    monster_types: the monsters with no immolation are left out as triggers: MEC finds no contact with them
    (ContactCheck.registerMonsterInChunks), they only receive the hero (Penguin Slide level 5, 2026-11-25: the "teleportto"
    on the start platform, the landing of the portal from the finish, looked like the way to the meteor next to the finish,
    and the AIs went round and round it)."""
    out = _effective_all(level_json)
    if monster_types is None:
        return out
    return [(m, d, rec) for m, d, rec in out
            if float((monster_types.get(m.get("monsterTypeLabel")) or {}).get("immolationRadius", 1) or 0) > 0]


def _effective_all(level_json: dict) -> list:
    byid = _by_id(level_json)
    last = {}
    for rec in level_json.get("portalMobs") or []:
        for k in ("triggerMobId", "targetMobId"):
            mid = rec.get(k)
            if mid is not None and int(mid) in byid:
                last[int(mid)] = rec
    out = []
    for mid, rec in last.items():
        trig, targ = rec.get("triggerMobId"), rec.get("targetMobId")
        if targ is None or trig is None:
            continue
        if mid == int(trig):
            dest = int(targ)
        elif rec.get("oneWay"):
            continue
        else:
            dest = int(trig)
        if dest in byid and dest != mid:
            out.append((byid[mid], byid[dest], rec))
    return out


def portal_table(level_json: dict, monster_types: dict, hero_radius: float):
    """(k, 7) array, one row per monster that sends the hero somewhere (_effective): x, y of the monster, x, y where it
    sends the hero, 1 (one way: every row is), reach (the monster's deadly radius + the hero's), freeze (s). MEC
    PortalMob.activate: the hero stays frozen `freezeDuration` s, and no portal takes it again for 0.5 s after."""
    rows = []
    for m, d, rec in _effective(level_json, monster_types):
        pa, pb = _position(m), _position(d)
        if not (pa and pb):
            continue
        r = float(monster_types.get(m.get("monsterTypeLabel"), {}).get("immolationRadius", 0) or 0) + hero_radius
        rows.append((pa[0], pa[1], pb[0], pb[1], 1.0, max(r, hero_radius), float(rec.get("freezeDuration") or 0.0)))
    return np.array(rows, dtype=np.float64).reshape(-1, 7)


def portal_pairs(level_json: dict, monster_types: dict | None = None) -> list:
    """[(x1, y1, x2, y2, one_way)]: the links of the distance fields, where the monsters of the portals send the hero
    (_effective: one way each). Not a monster that is where another portal lands the hero, when it sends the hero on
    elsewhere (a chain A -> L -> C): landed on L, the hero is in its cooldown, and once over, L touches it again only if
    it is still on it (MEC repeats a contact every second), which a hero on ice is not. To go on to C it would have to
    leave L and come back to touch it. Linked, L looked one step from C: on slideme11 level 7 the trigger 961 (to 964,
    which sends to 1340) looked as good as the way through 1336, and the AI, once on 964, went round it for minutes.
    A two-way pair (L sends back to where it came from) keeps both links."""
    from .level import monster_id
    rings = ring_places(level_json)
    ids = {id(m): monster_id(m, k) for k, m in enumerate(level_json["monsters"])} if rings else {}
    eff = _effective(level_json, monster_types)
    sources_to = {}                              # landing monster -> the monsters that send there
    for m, d, _ in eff:
        sources_to.setdefault(id(d), set()).add(id(m))
    out = []
    for m, d, _ in eff:
        if id(m) in sources_to and id(d) not in sources_to[id(m)]:
            continue                             # a chain: m is a landing and sends elsewhere
        pa, pb = _position(m), _position(d)
        ring = rings.get(ids.get(id(d)))
        if pa and ring:                          # (anywhere on its circle: the deadly places give no link)
            n = max(int(2.0 * math.pi * ring[2] / 48.0), 1)
            for k in range(n):
                a = 2.0 * math.pi * k / n
                out.append((pa[0], pa[1], ring[0] + ring[2] * math.cos(a), ring[1] + ring[2] * math.sin(a), True, RING_WAIT))
        elif pa and pb:
            out.append((pa[0], pa[1], pb[0], pb[1], True))
    return out


def portal_links(pairs, origin, cell, gx, gy):
    """Links [((j, i) start, (j, i) landing, length)] on the distance grid (cells of `cell` units)."""
    out = []
    n = int(math.ceil(TRIGGER_REACH / cell))

    def cell_of(x, y):
        i, j = int(math.floor((x - origin[0]) / cell)), int(math.floor((y - origin[1]) / cell))
        return (j, i) if 0 <= i < gx and 0 <= j < gy else None

    def one_way(ax, ay, bx, by, wait=0.0):
        land = cell_of(bx, by)
        if land is None:
            return
        ci, cj = int(math.floor((ax - origin[0]) / cell)), int(math.floor((ay - origin[1]) / cell))
        for j in range(cj - n, cj + n + 1):
            for i in range(ci - n, ci + n + 1):
                if not (0 <= i < gx and 0 <= j < gy) or (j, i) == land:
                    continue
                x, y = origin[0] + cell * (i + 0.5), origin[1] + cell * (j + 0.5)
                if math.hypot(x - ax, y - ay) <= TRIGGER_REACH:
                    out.append(((j, i), land, math.hypot(x - ax, y - ay) + 1.0 + wait))

    for ax, ay, bx, by, oneway, *wait in pairs:
        one_way(ax, ay, bx, by, *wait)
        if not oneway:
            one_way(bx, by, ax, ay)
    return out


class PortalMovers:
    """Ends of portals carried by a patrolling monster (Alpha Slide level 3: four teleporters send the hero onto a
    snowman walking to and fro over ice and snow; landed when it stands on the snow, the hero dies, and lies where no one
    can revive it). Rows aligned with portal_table: (row, end 0 = the monster touched / 1 = the destination, x1, y1, x2,
    y2, speed, monster id). The monster goes from (x1, y1) to (x2, y2) and back at its speed; `phase` (s) places it:
    at game time t it is at the point of its round trip reached after t + phase seconds.

    The world of the bench gives each a random phase; the pilot measures it from the positions the game sends (update).
    Until a monster has been seen twice the end stays at the middle of its way (as before).
    A monster turning round a still one (ring_places) is a row (row, end, centre x, y, radius, degrees per second, "ring", id): at
    the angle speed x (t + phase)."""

    def __init__(self, level_json: dict, monster_types: dict):
        from .level import monster_id
        self.rows = []
        rings = ring_places(level_json)
        ids = {id(m): monster_id(m, k) for k, m in enumerate(level_json["monsters"])}
        q = 0
        for m, d, rec in _effective(level_json, monster_types):
            if not (_position(m) and _position(d)):
                continue
            for end, mon in ((0, m), (1, d)):
                if rings.get(ids.get(id(mon))) and rings[ids[id(mon)]][3]:
                    self.rows.append((q, end) + rings[ids[id(mon)]] + ("ring", ids[id(mon)]))
                    continue
                if "x1" in mon and "x2" in mon and mon.get("monsterClassName", "").endswith("Patrol"):
                    sp = float(monster_types.get(mon.get("monsterTypeLabel"), {}).get("speed", 0) or 0)
                    if sp > 0 and math.hypot(mon["x2"] - mon["x1"], mon["y2"] - mon["y1"]) > 1.0:
                        self.rows.append((q, end, float(mon["x1"]), float(mon["y1"]), float(mon["x2"]), float(mon["y2"]),
                                          sp, int(mon["id"]) if "id" in mon else -1))
            q += 1
        self.phase = {}                 # monster id -> phase (s)
        self._seen = {}                 # monster id -> (t, x, y) last seen

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def position(row, t, phase):
        _, _, x1, y1, x2, y2, sp, _ = row
        if sp == "ring":                     # (centre, radius, degrees per second)
            a = math.radians(y2 * (t + phase))
            return x1 + x2 * math.cos(a), y1 + x2 * math.sin(a)
        L = math.hypot(x2 - x1, y2 - y1)
        T = L / sp
        u = (t + phase) % (2.0 * T)
        s = (u if u < T else 2.0 * T - u) / T
        return x1 + s * (x2 - x1), y1 + s * (y2 - y1)

    def update(self, t, monsters):
        """Sightings (id, x, y, facing) of the game at time t: the phase of the movers seen."""
        if not self.rows:
            return
        byid = {r[7]: r for r in self.rows}
        for m in monsters:
            r = byid.get(int(m[0]))
            if r is None:
                continue
            _, _, x1, y1, x2, y2, sp, mid = r
            if sp == "ring":
                if abs(math.hypot(m[1] - x1, m[2] - y1) - x2) < 40.0:       # (else not carried yet: stored elsewhere)
                    self.phase[mid] = (math.degrees(math.atan2(m[2] - y1, m[1] - x1)) / y2 - t) % abs(360.0 / y2)
                continue
            dx, dy = x2 - x1, y2 - y1
            L = math.hypot(dx, dy)
            s = min(max(((m[1] - x1) * dx + (m[2] - y1) * dy) / (L * L), 0.0), 1.0)
            prev = self._seen.get(mid)
            self._seen[mid] = (t, s)
            if prev is None or t - prev[0] <= 0.0 or t - prev[0] > 1.0 or abs(s - prev[1]) < 1e-4:
                continue
            T = L / sp
            u = s * T if s > prev[1] else 2.0 * T - s * T      # going out (towards x2) or coming back
            self.phase[mid] = (u - t) % (2.0 * T)

    def ends(self, times, p_ax, p_ay, p_bx, p_by, phases=None):
        """(C, nq) arrays x 4: the ends of every portal at each of `times` (the static ones repeated)."""
        C = len(times)
        out = [np.repeat(np.asarray(v, dtype=np.float64)[None, :], max(C, 1), axis=0) for v in (p_ax, p_ay, p_bx, p_by)]
        phases = self.phase if phases is None else phases
        for row in self.rows:
            ph = phases.get(row[7])
            if ph is None:
                continue
            q, end = row[0], row[1]
            if abs(out[0][0, q]) >= 1e8:
                continue                # (switched off: out of reach, fast_planner._run)
            for c in range(C):
                x, y = self.position(row, times[c], ph)
                out[2 * end][c, q] = x
                out[2 * end + 1][c, q] = y
        return out
