"""In which order to throw the meteors of a level with several monsters to bring down.

Some levels have just as many meteors as it takes, and a monster closes the way to the next ones: a meteor thrown at the wrong monster
and the level cannot be finished any more. Project Standy level 3 (played by the author of the project, 2026-12-24): 6 meteors for 161
(1), 163 (1), 196 (2) and 162 (2); once 161 and 163 are down, the two meteors of the south can be thrown at 196 or at 162, and only 196
leads to the last two. The AI looked one throw ahead and took the nearest monster.

Here every state (meteors each monster still takes, meteors on the ground) is worked out beforehand, to the finish:

    table[(left, ground)] = {meteor: (monsters it can be thrown at, for the level to be finished afterwards)}

left: tuple in the order of goals.blockers; ground: the sorted numbers of the meteors on the ground. A state that is not there cannot
be finished any more (or was not reached by any order of throws). The table is empty when the order does not matter."""
from __future__ import annotations

import json
import math
import os

import numpy as np

ORDER_VERSION = 1
MAX_STATES = 60000


def components(mask):
    """The groups of touching cells (8 neighbours) of a mask: [(j array, i array)], row by row."""
    seen = np.zeros(mask.shape, dtype=bool)
    out = []
    for j, i in zip(*np.nonzero(mask)):
        if seen[j, i]:
            continue
        seen[j, i] = True
        todo, got = [(int(j), int(i))], []
        while todo:
            a, b = todo.pop()
            got.append((a, b))
            for c in range(max(a - 1, 0), min(a + 2, mask.shape[0])):
                for d in range(max(b - 1, 0), min(b + 2, mask.shape[1])):
                    if mask[c, d] and not seen[c, d]:
                        seen[c, d] = True
                        todo.append((c, d))
        got.sort()
        out.append((np.array([p[0] for p in got]), np.array([p[1] for p in got])))
    return out


class _Search:
    def __init__(self, goals):
        self.g = goals
        self.blockers = [b[0] for b in goals.blockers]
        self.full = tuple(int(goals.hits.get(b, 1)) for b in self.blockers)
        self.meteors = [(float(x), float(y)) for x, y in goals.meteors]
        self.zones = {b: goals.zone_points(b) for b in self.blockers}
        self._to_meteor, self._to_zone, self._memo, self._reached, self._shot = {}, {}, {}, {}, {}
        r = goals.level.start_rect
        self.start = (0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))

    def _known(self, memo, alive, make):
        """make() (reached or not), unless it follows from the same question with more monsters alive (reached) or fewer (not reached): a
        monster that falls only opens ways."""
        now = set(alive)
        for other, got in memo.items():
            if (got and now <= set(other)) or (not got and now >= set(other)):
                return got
        memo[alive] = got = make()
        return got

    def alive(self, left):
        return tuple(b for b, n in zip(self.blockers, left) if n > 0)

    def meteor_reached(self, k, alive, xy):
        def make():
            fld = self._to_meteor.get((k, alive))
            if fld is None:
                x, y = self.meteors[k]
                from .goals import METEOR_REACH
                fld = self._to_meteor[(k, alive)] = self.g.field_level(lambda cx, cy: np.hypot(cx - x, cy - y) <= METEOR_REACH, alive)
            return self.g._reaches(fld, *xy)
        return self._known(self._reached.setdefault((k, xy), {}), alive, make)

    def zone_reached(self, k, b, alive):
        """The place (a point of the throw zone of b) where the hero that carries meteor k stands to throw it, None: out of reach."""
        return self._known(self._shot.setdefault((k, b), {}), alive, lambda: self._zone_reached(k, b, alive))

    def _zone_reached(self, k, b, alive):
        got = self._to_zone.get((b, alive))
        if got is None:
            got = self._to_zone[(b, alive)] = [(xy, self.g.field_level(self.g.zone_cells(b, q), alive))
                                               for q, xy in enumerate(self.zones[b])]
        best = None
        for xy, fld in got:
            d = fld.distance_to_end(*self.meteors[k])
            if math.isfinite(d) and (best is None or d < best[0]):
                best = (d, xy)
        return None if best is None else best[1]

    def free(self):
        """Does the order not matter? (with every monster alive, from every place, every meteor and every monster can be reached)"""
        a = self.alive(self.full)
        places = [self.start]
        for k in range(len(self.meteors)):
            for b in a:
                xy = self.zone_reached(k, b, a)
                if xy is None:
                    return False
                if xy not in places:
                    places.append(xy)
        return all(self.meteor_reached(k, a, xy) for k in range(len(self.meteors)) for xy in places)

    def finished(self, xy):
        from .goals import GOAL_END
        return self.g._reaches(self.g.levels[GOAL_END], *xy)

    def solve(self, left, ground, xy):
        """Can a hero standing at xy finish the level?"""
        if not any(left):
            return self.finished(xy)
        if len(ground) < sum(left):
            return False
        key = (left, ground, xy)
        got = self._memo.get(key)
        if got is None:
            if len(self._memo) > MAX_STATES:
                raise OverflowError
            alive = self.alive(left)
            got = self._memo[key] = any(self.meteor_reached(k, alive, xy) and self.targets(left, ground, k) for k in ground)
        return got

    def targets(self, left, ground, k):
        """The monsters meteor k can be thrown at (picked up in this state), the level finished afterwards."""
        key = (left, ground, k)
        got = self._memo.get(key)
        if got is None:
            alive, out = self.alive(left), []
            rest = tuple(q for q in ground if q != k)
            for n, b in enumerate(self.blockers):
                if left[n] > 0:
                    xy = self.zone_reached(k, b, alive)
                    if xy is not None and self.solve(left[:n] + (left[n] - 1,) + left[n + 1:], rest, xy):
                        out.append(b)
            got = self._memo[key] = tuple(out)
        return got

    def table(self):
        """See the module; {} also when no order finishes the level (the AI does what it did before)."""
        every = tuple(range(len(self.meteors)))
        if len(self.blockers) < 2 or self.free():
            return {}
        if not self.solve(self.full, every, self.start):
            return {}
        out, todo, matters = {}, [(self.full, every)], False
        while todo:
            left, ground = todo.pop()
            if (left, ground) in out or not any(left):
                continue
            alive, row = self.alive(left), {}
            for k in ground:
                good = self.targets(left, ground, k)
                if good:
                    row[k] = good
                can = [b for b in alive if self.zone_reached(k, b, alive) is not None]
                matters = matters or len(good) < len(can)
                rest = tuple(q for q in ground if q != k)
                for b in good:
                    n = self.blockers.index(b)
                    todo.append((left[:n] + (left[n] - 1,) + left[n + 1:], rest))
            out[(left, ground)] = row
        return out if matters else {}


def order_table(goals, cache=None, signature=None):
    """The table of a level (made once, kept in the file `cache`)."""
    if cache and os.path.exists(cache):
        try:
            with open(cache, encoding="utf8") as f:
                d = json.load(f)
            if d["version"] == ORDER_VERSION and d["signature"] == signature:
                return {(tuple(r[0]), tuple(r[1])): {int(k): tuple(v) for k, v in r[2].items()} for r in d["table"]}
        except (OSError, ValueError, KeyError):
            pass
    try:
        table = _Search(goals).table()
    except OverflowError:
        table = {}
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = "%s.%d.tmp" % (cache, os.getpid())
        with open(tmp, "w", encoding="utf8") as f:
            json.dump({"version": ORDER_VERSION, "signature": signature,
                       "table": [[list(k[0]), list(k[1]), {str(m): list(b) for m, b in v.items()}] for k, v in table.items()]}, f)
        os.replace(tmp, cache)
    return table
