"""Monsters on a simple patrol (MonsterSimplePatrol): back and forth between two points.

In the game it is Warcraft III's own "patrol" order: constant speed, and a U-turn
at the ends whose duration depends on the unit's turn rate. That duration is not
in the script: it is a parameter (`pause`), drawn at random so that the agent does not depend on it.
"""
from __future__ import annotations

import numpy as np


class PatrolSet:
    def __init__(self, a: np.ndarray, b: np.ndarray, speed: np.ndarray, reach: np.ndarray):
        self.base_a = np.asarray(a, dtype=np.float64)
        self.base_b = np.asarray(b, dtype=np.float64)
        self.base_speed = np.asarray(speed, dtype=np.float64)
        self.reach = np.asarray(reach, dtype=np.float64)
        self.n = len(self.base_a)
        self.randomize(None)

    def randomize(self, rng, jitter=0.0, speed_range=(1.0, 1.0), pause_range=(0.12, 0.12)):
        """New episode: shifted ends (like init_randomMobs), speeds, phases."""
        if rng is None or self.n == 0:
            self.a, self.b = self.base_a.copy(), self.base_b.copy()
            self.speed = self.base_speed.copy()
            self.pause = np.full(self.n, pause_range[0])
            self.phase = np.zeros(self.n)
        else:
            j = int(jitter)
            self.a = self.base_a + rng.integers(-j, j + 1, size=self.base_a.shape) if j else self.base_a.copy()
            self.b = self.base_b + rng.integers(-j, j + 1, size=self.base_b.shape) if j else self.base_b.copy()
            self.speed = self.base_speed * rng.uniform(*speed_range)
            self.pause = rng.uniform(*pause_range, size=self.n)
        self.d = self.b - self.a
        length = np.linalg.norm(self.d, axis=1)
        self.travel = np.maximum(length / np.maximum(self.speed, 1e-6), 1e-6)
        self.cycle = 2.0 * (self.travel + self.pause)
        if rng is not None and self.n:
            self.phase = rng.uniform(0.0, 1.0, size=self.n) * self.cycle
        self.static = length < 1e-6
        lo = np.minimum(self.a, self.b)
        hi = np.maximum(self.a, self.b)
        self.box_lo = lo - self.reach[:, None]
        self.box_hi = hi + self.reach[:, None]

    def _progress(self, t: float, idx=None):
        travel = self.travel if idx is None else self.travel[idx]
        pause = self.pause if idx is None else self.pause[idx]
        cycle = self.cycle if idx is None else self.cycle[idx]
        phase = self.phase if idx is None else self.phase[idx]
        u = np.mod(t + phase, cycle)
        going = u < travel
        wait_b = ~going & (u < travel + pause)
        back = ~going & ~wait_b & (u < 2 * travel + pause)
        s = np.where(going, u / travel, np.where(wait_b, 1.0, np.where(back, 1.0 - (u - travel - pause) / travel, 0.0)))
        direction = np.where(going, 1.0, np.where(back, -1.0, 0.0))
        return s, direction

    def positions(self, t: float, idx=None):
        s, _ = self._progress(t, idx)
        a = self.a if idx is None else self.a[idx]
        d = self.d if idx is None else self.d[idx]
        return a + d * s[:, None]

    def positions_velocities(self, t: float, idx=None):
        s, direction = self._progress(t, idx)
        a = self.a if idx is None else self.a[idx]
        d = self.d if idx is None else self.d[idx]
        travel = self.travel if idx is None else self.travel[idx]
        static = self.static if idx is None else self.static[idx]
        pos = a + d * s[:, None]
        vel = d * (direction / travel)[:, None]
        vel[static] = 0.0
        return pos, vel

    def near(self, x: float, y: float, margin: float) -> np.ndarray:
        """Indices of the monsters whose patrol passes within `margin` (+ reach) of (x, y)."""
        if self.n == 0:
            return np.zeros(0, dtype=np.int64)
        inside = ((x >= self.box_lo[:, 0] - margin) & (x <= self.box_hi[:, 0] + margin)
                  & (y >= self.box_lo[:, 1] - margin) & (y <= self.box_hi[:, 1] + margin))
        return np.nonzero(inside)[0]
