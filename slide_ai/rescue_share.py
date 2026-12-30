"""Who goes back for whom (co-op, several AIs): the same rule as the AI in the map (slide-ai-inmap, support.lua: share).

Until 2026-12-22 every AI chose alone: with a player dead behind, all of them turned back. The AIs of a level now share the
bodies: one AI a body, the one it costs the least. The cost is the way to the body (the real one: lanes, portals) and, for an AI
that accompanies players (a living one level with it or further on: GROUP), `turn` times what it goes back and has to do again:
nothing for an AI that comes from behind, which picks him up as it goes by; twice the distance for one that turns back. An AI
ahead of all the living players accompanies nobody: it counts the way only. The AI chosen keeps its body unless another is much
nearer (KEEP); when it takes too long, a second one comes (LATE). An AI with nobody to save also picks up a body lying on its way,
whoever it was given to. Before a passage nobody comes back through (level.oneway_passages), those on this side come first.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

GROUP, TURN, KEEP, KEEP_ROOM = 1200.0, 1.0, 0.75, 300.0
MATE_COST, MATE_FAR = 1.5, 3000.0         # a dead AI costs more, and is not worth leaving the players further than that
LATE, LATE_PACE, LOST = 4.0, 350.0, 2.5
BY_WAY, BY_BACK, AHEAD = 1500.0, 300.0, 1.5
CIRCLE_DELAY = 1.3
INF = math.inf


@dataclass
class Mate:
    n: int                      # 0: the host, 1 to 99: an AI, 100 + player id: another human player
    x: float
    y: float
    alive: bool
    turn: float = 1.0           # (an AI: what turning back costs it, by role)
    meteor: bool = False
    revivable: bool = True

    @property
    def ai(self):
        return 1 <= self.n < 100


class _Body:
    def __init__(self, m, g):
        self.n, self.x, self.y, self.g, self.mate = m.n, m.x, m.y, g, m.ai


class _AI:
    def __init__(self, m, g):
        self.n, self.x, self.y, self.g, self.turn, self.meteor = m.n, m.x, m.y, g, m.turn, m.meteor
        self.start, self.load, self.own, self.free = (m.x, m.y, g), 0.0, [], g < INF


class RescueShare:
    """One for the team: targets() is called by each AI's pilot (each in its thread) and worked out once a state."""

    def __init__(self):
        self.lock = threading.Lock()
        self.turns = {}         # AI -> what turning back costs it (its role: profiles.py)
        self.save = {}          # AI -> player id who asked it for help (-ai save)
        self.state = {}         # level -> {"t", "out", "to": {body: {...}}, "since": {body: t}, "cur": {AI: body}}

    def rescuer(self, level, n):
        """The AI this body was given to, or None."""
        o = self.state.get(level, {}).get("to", {}).get(n)
        return o["k"] if o else None

    def nobody(self, t, level):
        """Nobody dead on the level: the former deaths are forgotten (kept, the next one looked late at once, and two AIs went)."""
        with self.lock:
            S = self.state.get(level)
            if S is not None and t > S["t"] and S["since"]:
                S.update(t=t, out={}, to={}, since={}, cur={})

    def targets(self, t, level, team, way, goal, passages, save=None):
        """{AI: (body, asked for)}. team: [Mate] on the level; way(body, x, y): distance to it along the course (inf: none);
        goal(x, y): distance to the finish (inf: unknown, or a level without one); passages: level.oneway_passages;
        save: {AI: body asked for (-ai save)}."""
        with self.lock:
            S = self.state.get(level)
            if S is None or t < S["t"] - 5.0:                      # (another game)
                S = self.state[level] = {"t": -INF, "out": {}, "to": {}, "since": {}, "cur": {}}
            if t <= S["t"]:
                return S["out"]
            S["t"] = t
            S["out"] = self._share(S, t, sorted(team, key=lambda m: m.n), way, goal, passages, save or {})
            return S["out"]

    def _share(self, S, t, team, way, goal, passages, save):
        to, since, cur = S["to"], S["since"], S["cur"]
        ais, humans, bodies, seen = [], [], [], set()
        for m in team:
            if m.alive:
                if m.ai:
                    ais.append(_AI(m, goal(m.x, m.y)))
                elif m.n == 0 or m.n >= 100:
                    humans.append(goal(m.x, m.y))
            else:
                seen.add(m.n)
                since.setdefault(m.n, t)
                if m.revivable:
                    bodies.append(_Body(m, goal(m.x, m.y)))
        for n in [n for n in since if n not in seen]:
            since.pop(n)
            to.pop(n, None)
        for a in ais:
            if any(g <= a.g + GROUP for g in humans):
                a.free = False
        mids = [(0.5 * (p[0] + p[1]), p[2]) for p in passages]

        def way_back(ga, gb):
            """The way back through the passages nobody comes back through: inf (none), a length, or None: not that way."""
            far = [back if back > 0.0 else INF for mid, back in mids if gb > mid > ga]
            return max(far) if far else None

        def distance(a, b):
            d = way(b, a.x, a.y)
            if not d < INF and a.load > 0.0:
                # (from another body, which may lie on ground that kills, where there is no field)
                straight = math.hypot(b.x - a.x, b.y - a.y)
                if a.g < INF and b.g < INF:
                    d = way_back(a.g, b.g)
                    d = max(straight, abs(a.g - b.g)) if d is None else d
                else:
                    d = 1.5 * straight
            return d

        def cost(a, b):
            """(cost, distance, what is to be done again) or None."""
            d = distance(a, b)
            old = to.get(b.n)
            mine = old is not None and old["k"] == a.n and a.load == 0.0 and cur.get(a.n) == b.n       # (the one it is on its way to)
            if not d < INF:
                # (carried by a lane: no field there for a moment)
                if mine and t - old["seen"] < LOST and way_back(a.g, b.g) != INF:
                    return 0.0, 0.0, 0.0
                return None
            if mine:
                old["seen"] = t
            again = max(d + b.g - a.g, 0.0) if a.g < INF and b.g < INF else d            # (not known: all of it)
            if b.mate and not a.free and d > MATE_FAR:
                return None                                        # (it stays with the players)
            c = d + (0.0 if a.free else TURN * a.turn * again) + (2000.0 if a.meteor else 0.0)
            if b.mate:
                c *= MATE_COST
            if mine:
                c = KEEP * c - KEEP_ROOM
            return a.load + c, d, again

        out, given = {}, {}

        def too_soon(a, b, among):
            """Somebody else to save on this side of a passage nobody comes back through, b lying beyond it."""
            if a.g < INF and b.g < INF:
                for mid, _ in mids:
                    if a.g > mid > b.g and any(o is not b and INF > o.g > mid for o in among):
                        return 1e5
            return 0.0

        def give(a, b, d, asked=False):
            given[b.n] = a.n
            old = to.get(b.n)
            if old is None or old["k"] != a.n:
                to[b.n] = {"k": a.n, "at": t, "d0": a.load + d, "seen": t}
            a.own.append(b)
            if asked:
                out[a.n] = (b.n, True)
            a.load, a.x, a.y, a.g = a.load + d, b.x, b.y, b.g

        for a in ais:                   # (-ai save: the AI asked for goes to the player who asked, before all)
            for b in bodies:
                if save.get(a.n) == b.n and b.n not in given:
                    d = distance(a, b)
                    if d < INF:
                        give(a, b, d, True)
        for _ in range(len(bodies)):
            best = None
            left = [b for b in bodies if b.n not in given]
            for b in left:
                for a in ais:
                    c = cost(a, b)
                    if c is not None:
                        v = c[0] + too_soon(a, b, left)
                        if best is None or v < best[0]:
                            best = (v, a, b, c[1])
            if best is None:
                break
            give(*best[1:])
        for n in [n for n in to if n not in given]:
            to.pop(n)
        # several bodies for one AI: the nearest first, those behind it before those further on (it has to go that way afterwards
        # anyway)
        for a in ais:
            a.x, a.y, a.g = a.start
            a.load = 1.0 if a.own else 0.0
            if a.own and a.n not in out:
                best = None
                for b in a.own:
                    d = distance(a, b)
                    if b.g < a.g:
                        d *= AHEAD
                    if cur.get(a.n) == b.n:
                        d = KEEP * d - KEEP_ROOM
                    d += too_soon(a, b, a.own)
                    if best is None or d < best[0]:
                        best = (d, b.n)
                out[a.n] = (best[1], False)
        for b in bodies:
            o = to.get(b.n)
            if o is None:
                continue
            late = not b.mate and t - max(o["at"], since[b.n] + CIRCLE_DELAY) > LATE + o["d0"] / LATE_PACE
            best = None
            for a in ais:
                if a.n not in out:
                    c = cost(a, b)
                    if c is None:
                        continue
                    if c[1] <= BY_WAY and c[2] <= BY_BACK:
                        out[a.n] = (b.n, False)                    # (it lies on its way)
                    elif best is None or c[0] < best[0]:
                        best = (c[0], a)
            if late and best is not None:
                out[best[1].n] = (b.n, False)                      # (a second one)
        S["cur"] = {n: o[0] for n, o in out.items()}
        return out
