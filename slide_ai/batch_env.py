"""Batch simulation: N games of the same level advance together in numpy, in a single process.

Same physics and same observation as `SlideEnv` (checked by tests/test_batch.py), but without
round trips between processes. numpy only: the planner uses it. The VecEnv adapter of
stable-baselines3 (an older learning approach, needs torch) is in `slide_ai/vec_env.py`.
"""
from __future__ import annotations

import math

import numpy as np

from .env import CPA_HORIZON, MONSTER_FEATURES, NEAR_SCALE, EnvConfig
from .level import Level
from .mapdata import KIND_SLIDE
from .physics import CHECK_PERIOD, PHYSICAL_ACCELERATION_DEGREES, PHYSICAL_BRAKING_DEGREES, SLIDE_PERIOD
from .terrain import CODE_KILL

DEATH_NONE, DEATH_TERRAIN, DEATH_MONSTER, DEATH_STALL = 0, 1, 2, 3
DEATH_NAMES = {DEATH_NONE: "", DEATH_TERRAIN: "terrain", DEATH_MONSTER: "monster", DEATH_STALL: "stall"}


class BatchSim:
    def __init__(self, level: Level, n: int, config: EnvConfig | None = None, seed: int = 0):
        self.level = lv = level
        self.cfg = c = config or EnvConfig()
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.m = len(lv.mon_a)
        self.reach = lv.mon_reach + lv.hero_radius
        self.obs_dim = 8 + c.n_rays + c.n_monsters_obs * MONSTER_FEATURES
        # radii (same conventions as SlideEnv)
        ray_angles = np.arange(c.n_rays) * (2 * math.pi / c.n_rays)
        self._ray_d = np.arange(c.ray_step, c.ray_length + 1e-6, c.ray_step)
        res = lv.raster_res
        self._pad = int(math.ceil(c.ray_length / res)) + 2
        kill = np.pad(lv.codes == CODE_KILL, self._pad, constant_values=True)
        self._kill_w = kill.shape[1]
        self._kill_flat = kill.ravel()
        oi = np.rint(np.cos(ray_angles)[:, None] * self._ray_d[None, :] / res).astype(np.int64)
        oj = np.rint(np.sin(ray_angles)[:, None] * self._ray_d[None, :] / res).astype(np.int64)
        self._ray_offsets = (oj * self._kill_w + oi)[None]
        # terrain: raster surrounded with CODE_KILL, read without bounds checks
        self._code_pad = 2
        codes = np.pad(lv.codes, self._code_pad, constant_values=CODE_KILL)
        self._codes_w = codes.shape[1]
        self._codes_h = codes.shape[0]
        self._codes_flat = codes.ravel()
        # state
        f = lambda v=0.0: np.full(n, v, dtype=np.float64)
        self.x, self.y, self.facing = f(), f(), f()
        self.sliding = np.zeros(n, dtype=bool)
        self.remaining, self.turn_rate = f(), f()
        self.walk_angle = f(np.nan)
        self.slide_move, self.max_turn, self.inertia, self.walk_speed = f(), f(), f(1.0), f(522.0)
        self.t, self.t0, self.next_check = f(), f(), f()
        self.check_x, self.check_y = f(), f()
        self.dead = np.zeros(n, dtype=np.int8)
        self.won = np.zeros(n, dtype=bool)
        self.full_start = np.zeros(n, dtype=bool)
        self.prev_dist, self.best_dist, self.start_dist, self.last_record_t = f(), f(), f(), f()
        self.last_target = f(np.nan)
        # monsters, per game
        m = self.m
        self.mon_a = np.zeros((n, m, 2))
        self.mon_d = np.zeros((n, m, 2))
        self.mon_travel = np.ones((n, m))
        self.mon_pause = np.zeros((n, m))
        self.mon_cycle = np.ones((n, m))
        self.mon_phase = np.zeros((n, m))

    # ------------------------------------------------------------------ monstres
    def _randomize_monsters(self, i: int):
        c, lv, rng = self.cfg, self.level, self.rng
        if c.domain_randomization:
            j = int(c.monster_jitter)
            a = lv.mon_a + (rng.integers(-j, j + 1, size=lv.mon_a.shape) if j else 0)
            b = lv.mon_b + (rng.integers(-j, j + 1, size=lv.mon_b.shape) if j else 0)
            speed = lv.mon_speed * rng.uniform(*c.monster_speed_range)
            pause = rng.uniform(*c.monster_pause_range, size=self.m)
        else:
            a, b, speed, pause = lv.mon_a.copy(), lv.mon_b.copy(), lv.mon_speed.copy(), np.full(self.m, 0.12)
        d = b - a
        length = np.linalg.norm(d, axis=1)
        travel = np.maximum(length / np.maximum(speed, 1e-6), 1e-6)
        self.mon_a[i], self.mon_d[i], self.mon_travel[i], self.mon_pause[i] = a, d, travel, pause
        self.mon_cycle[i] = 2.0 * (travel + pause)
        self.mon_phase[i] = rng.uniform(0.0, 1.0, size=self.m) * self.mon_cycle[i]

    def monster_state(self, rows=None, with_velocity=False):
        """Positions (and velocities) of the monsters at the current time of each game."""
        sl = slice(None) if rows is None else rows
        t = self.t[sl][:, None]
        travel, pause = self.mon_travel[sl], self.mon_pause[sl]
        u = np.mod(t + self.mon_phase[sl], self.mon_cycle[sl])
        going = u < travel
        wait_b = ~going & (u < travel + pause)
        back = ~going & ~wait_b & (u < 2 * travel + pause)
        s = np.where(going, u / travel, np.where(wait_b, 1.0, np.where(back, 1.0 - (u - travel - pause) / travel, 0.0)))
        pos = self.mon_a[sl] + self.mon_d[sl] * s[..., None]
        if not with_velocity:
            return pos
        direction = np.where(going, 1.0, np.where(back, -1.0, 0.0))
        vel = self.mon_d[sl] * (direction / travel)[..., None]
        vel[np.linalg.norm(self.mon_d[sl], axis=2) < 1e-6] = 0.0
        return pos, vel

    # ------------------------------------------------------------------ remise a zero
    def reset_one(self, i: int, random_start=None):
        c, lv, rng = self.cfg, self.level, self.rng
        self._randomize_monsters(i)
        self.t[i] = rng.uniform(0.0, 1000.0)
        self.t0[i] = self.t[i]
        self.next_check[i] = self.t[i] + CHECK_PERIOD
        self.sliding[i] = False
        self.remaining[i] = self.turn_rate[i] = 0.0
        self.walk_angle[i] = np.nan
        self.slide_move[i] = self.max_turn[i] = 0.0
        self.inertia[i] = 1.0
        self.walk_speed[i] = 522.0
        self.dead[i] = DEATH_NONE
        self.won[i] = False
        self.last_target[i] = np.nan
        if random_start is None:
            random_start = rng.random() < c.random_start_prob and len(lv.start_samples) > 0
        self.full_start[i] = not random_start
        for _ in range(20):
            if random_start:
                sx, sy, sa = lv.start_samples[rng.integers(len(lv.start_samples))]
                x, y, facing = float(sx), float(sy), float(sa + rng.normal(0.0, 15.0))
            else:
                r = lv.start_rect
                x, y, facing = rng.uniform(r[0], r[2]), rng.uniform(r[1], r[3]), rng.uniform(0.0, 360.0)
            self.x[i], self.y[i], self.facing[i] = x, y, facing
            pos = self.monster_state(np.array([i]))[0]
            if not np.any(np.hypot(pos[:, 0] - x, pos[:, 1] - y) < 250.0):
                break
            self.mon_phase[i] = rng.uniform(0.0, 1.0, size=self.m) * self.mon_cycle[i]
        self.check_x[i], self.check_y[i] = self.x[i], self.y[i]
        self._apply_terrain(np.array([i]))
        d = self.distance_to_end(self.x[i:i + 1], self.y[i:i + 1])[0]
        self.start_dist[i] = self.prev_dist[i] = self.best_dist[i] = d
        self.last_record_t[i] = self.t[i]

    # ------------------------------------------------------------------ terrain
    def _codes_at(self, x, y):
        lv = self.level
        i = np.floor((x - lv.raster_origin[0]) / lv.raster_res + 0.5).astype(np.int64) + self._code_pad
        j = np.floor((y - lv.raster_origin[1]) / lv.raster_res + 0.5).astype(np.int64) + self._code_pad
        inside = (i >= 0) & (i < self._codes_w) & (j >= 0) & (j < self._codes_h)
        # Level.code_at also leaves out the points left of / below the origin of the raster
        inside &= (x >= lv.raster_origin[0]) & (y >= lv.raster_origin[1])
        flat = np.where(inside, j * self._codes_w + i, 0)
        return np.where(inside, self._codes_flat[flat], CODE_KILL).astype(np.int64)

    def _apply_terrain(self, rows):
        lv = self.level
        code = self._codes_at(self.x[rows], self.y[rows])
        kill = code == CODE_KILL
        self.dead[rows[kill]] = DEATH_TERRAIN
        ok = rows[~kill]
        code = code[~kill]
        slide = lv.code_kind[code] == KIND_SLIDE
        r_s, c_s = ok[slide], code[slide]
        self.slide_move[r_s] = lv.code_slide_move[c_s]
        self.max_turn[r_s] = lv.code_max_turn[c_s]
        self.inertia[r_s] = lv.code_inertia[c_s]
        start = r_s[~self.sliding[r_s]]
        self.sliding[start] = True
        self.remaining[start] = 0.0
        self.turn_rate[start] = 0.0
        r_w, c_w = ok[~slide], code[~slide]
        stop = r_w[self.sliding[r_w]]
        self.sliding[stop] = False
        self.remaining[stop] = 0.0
        self.turn_rate[stop] = 0.0
        self.walk_angle[stop] = np.nan
        self.walk_speed[r_w] = lv.code_walk_speed[c_w]

    def distance_to_end(self, x, y):
        lv = self.level
        gx = (x - lv.grid_origin[0]) / lv.grid_cell - 0.5
        gy = (y - lv.grid_origin[1]) / lv.grid_cell - 0.5
        i0 = np.floor(gx).astype(np.int64)
        j0 = np.floor(gy).astype(np.int64)
        fx, fy = gx - i0, gy - j0
        h, w = lv.dist.shape
        num = np.zeros(len(x))
        den = np.zeros(len(x))
        best = np.full(len(x), np.inf)
        for dj, di, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            j, i = j0 + dj, i0 + di
            inside = (j >= 0) & (j < h) & (i >= 0) & (i < w)
            v = np.full(len(x), np.inf)
            v[inside] = lv.dist[j[inside], i[inside]]
            fin = np.isfinite(v)
            num += np.where(fin, v * wgt, 0.0)
            den += np.where(fin, wgt, 0.0)
            best = np.minimum(best, v)
        out = np.where(den >= 1e-6, num / np.maximum(den, 1e-12), best)
        return out

    def path_direction(self, x, y):
        lv = self.level
        i = np.floor((x - lv.grid_origin[0]) / lv.grid_cell).astype(np.int64)
        j = np.floor((y - lv.grid_origin[1]) / lv.grid_cell).astype(np.int64)
        h, w = lv.dist.shape
        inside = (j >= 0) & (j < h) & (i >= 0) & (i < w)
        out = np.zeros((len(x), 2))
        out[inside] = lv.path_dir[j[inside], i[inside]]
        return out

    # ------------------------------------------------------------------ dynamique
    def order(self, angles):
        """One click per game (angles in degrees)."""
        self.last_target[:] = angles
        rem = np.mod(angles, 360.0) - np.mod(self.facing, 360.0)
        rem = np.where(rem < -180.0, rem + 360.0, rem)
        rem = np.where(rem > 180.0, rem - 360.0, rem)
        rem = np.where(np.abs(rem) < 0.01, 0.0, rem)
        turnable = self.sliding & (self.max_turn > 0)
        self.remaining = np.where(turnable, rem, self.remaining)
        self.walk_angle = np.where(self.sliding, self.walk_angle, angles)

    def advance(self, ticks: int):
        acc = PHYSICAL_ACCELERATION_DEGREES
        brk = PHYSICAL_BRAKING_DEGREES
        for _ in range(ticks):
            alive = (self.dead == DEATH_NONE) & ~self.won
            if not alive.any():
                return
            self.t = np.where(alive, self.t + SLIDE_PERIOD, self.t)
            # rotation (computeSlideTurnForOnePeriod)
            rem, mt, cur = self.remaining, self.max_turn, self.turn_rate
            abs_cap = np.minimum(np.abs(rem), np.abs(mt))
            active = alive & self.sliding & (rem != 0.0) & (abs_cap > 0.05)
            if active.any():
                inertia = np.where(self.inertia > 0, self.inertia, 1.0)
                sens = np.where(rem * mt > 0, 1.0, -1.0)
                max_sq = mt * mt
                max_change = max_sq / (2.0 * acc * inertia)
                bc = max_sq / (2.0 * brk * inertia)
                brake_turn = -bc / 2.0 + np.sqrt(bc * bc / 4.0 + 2.0 * bc * np.abs(rem))
                aimed = sens * np.minimum(np.abs(mt), brake_turn)
                diff = aimed - cur
                new = np.where(np.abs(diff) <= max_change, aimed, cur + np.sign(diff) * max_change)
                step = np.where(sens > 0, np.minimum(new, abs_cap), np.maximum(new, -abs_cap))
                step = np.where(active, step, 0.0)
                self.turn_rate = np.where(active, step, cur)
                rem2 = rem - step
                self.remaining = np.where(active & (np.abs(rem2) < 0.01), 0.0, np.where(active, rem2, rem))
                self.facing = np.where(active, np.mod(self.facing + step, 360.0), self.facing)
            # deplacement
            walking = alive & ~self.sliding & ~np.isnan(self.walk_angle)
            self.facing = np.where(walking, self.walk_angle, self.facing)
            a = np.radians(self.facing)
            dist = np.where(alive & self.sliding, self.slide_move,
                            np.where(walking, self.walk_speed * SLIDE_PERIOD, 0.0))
            self.x = self.x + dist * np.cos(a)
            self.y = self.y + dist * np.sin(a)
            # checks every 20 ms
            checking = alive & (self.t >= self.next_check)
            if checking.any():
                rows = np.nonzero(checking)[0]
                self.next_check[rows] += CHECK_PERIOD
                self._check(rows)

    def _check(self, rows):
        lv = self.level
        self._apply_terrain(rows)
        rows = rows[self.dead[rows] == DEATH_NONE]
        if len(rows) == 0:
            return
        if self.m:
            pos = self.monster_state(rows)
            fx, fy = self.check_x[rows][:, None], self.check_y[rows][:, None]
            sx = self.x[rows][:, None] - fx
            sy = self.y[rows][:, None] - fy
            l2 = sx * sx + sy * sy
            r = np.where(l2 > 0, ((pos[..., 0] - fx) * sx + (pos[..., 1] - fy) * sy) / np.where(l2 > 0, l2, 1.0), 0.0)
            r = np.clip(r, 0.0, 1.0)
            cx = fx + r * sx - pos[..., 0]
            cy = fy + r * sy - pos[..., 1]
            hit = np.any(cx * cx + cy * cy <= self.reach[None, :] ** 2, axis=1)
            self.dead[rows[hit]] = DEATH_MONSTER
            rows = rows[~hit]
        x0, y0, x1, y1 = lv.end_region
        xs, ys = self.x[rows], self.y[rows]
        self.won[rows[(xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)]] = True
        self.check_x[rows] = self.x[rows]
        self.check_y[rows] = self.y[rows]

    # ------------------------------------------------------------------ pas complet
    def step(self, actions):
        c = self.cfg
        self.order(np.asarray(actions, dtype=np.float64) * 360.0 / c.n_directions)
        self.advance(c.decision_ticks)
        dist = self.distance_to_end(self.x, self.y)
        fin = np.isfinite(dist)
        both = fin & np.isfinite(self.prev_dist)
        reward = np.full(self.n, c.reward_time)
        reward += np.where(both, c.reward_progress_per_1000 * (self.prev_dist - np.where(both, dist, 0.0)) / 1000.0, 0.0)
        self.prev_dist = np.where(fin, dist, self.prev_dist)
        record = fin & ((dist < self.best_dist - 1.0) | ~np.isfinite(self.best_dist))
        self.best_dist = np.where(record, dist, self.best_dist)
        self.last_record_t = np.where(record, self.t, self.last_record_t)
        stall = (self.dead == DEATH_NONE) & ~self.won & (self.t - self.last_record_t > c.stall_time)
        self.dead[stall] = DEATH_STALL
        dead = self.dead != DEATH_NONE
        reward += np.where(dead, c.reward_death, np.where(self.won, c.reward_win, 0.0))
        terminated = dead | self.won
        truncated = ~terminated & ((self.t - self.t0) >= c.max_episode_time)
        return reward, terminated, truncated

    def info(self, i: int) -> dict:
        lv = self.level
        progress = 0.0
        if lv.path_length and math.isfinite(lv.path_length) and math.isfinite(self.best_dist[i]):
            progress = 1.0 - self.best_dist[i] / lv.path_length
        return {"win": bool(self.won[i]), "death": DEATH_NAMES[int(self.dead[i])], "progress": float(progress),
                "time": float(self.t[i] - self.t0[i]), "full_start": bool(self.full_start[i])}

    # ------------------------------------------------------------------ observation
    def observe(self):
        c, lv = self.cfg, self.level
        n = self.n
        obs = np.zeros((n, self.obs_dim), dtype=np.float32)
        a = np.radians(self.facing)
        dist = self.distance_to_end(self.x, self.y)
        pdir = self.path_direction(self.x, self.y)
        mt = np.where(self.max_turn > 0, self.max_turn, 1.0)
        obs[:, 0] = np.cos(a)
        obs[:, 1] = np.sin(a)
        obs[:, 2] = self.turn_rate / mt
        obs[:, 3] = self.remaining / 180.0
        obs[:, 4] = self.sliding
        obs[:, 5:7] = pdir
        obs[:, 7] = np.where(np.isfinite(dist), np.minimum(dist / 5000.0, 3.0), 3.0)
        # rayons
        ci = np.floor((self.x - lv.raster_origin[0]) / lv.raster_res + 0.5).astype(np.int64) + self._pad
        cj = np.floor((self.y - lv.raster_origin[1]) / lv.raster_res + 0.5).astype(np.int64) + self._pad
        center = cj * self._kill_w + ci
        valid = (ci >= 0) & (ci < self._kill_w) & (center >= 0) & (center < len(self._kill_flat) - self._pad * self._kill_w)
        if valid.any():
            kill = self._kill_flat[center[valid][:, None, None] + self._ray_offsets]
            hit = kill.any(axis=2)
            first = np.argmax(kill, axis=2)
            ray = np.where(hit, self._ray_d[first] - c.ray_step, c.ray_length)
            obs[valid, 8:8 + c.n_rays] = np.sqrt(ray / c.ray_length)
        # monstres
        if self.m == 0:
            return obs
        base = 8 + c.n_rays
        R = c.monster_obs_radius
        K = c.n_monsters_obs
        pos, vel = self.monster_state(with_velocity=True)
        rel = pos - np.stack([self.x, self.y], axis=1)[:, None, :]
        d = np.hypot(rel[..., 0], rel[..., 1])
        d_masked = np.where(d < R, d, np.inf)
        k = min(K, self.m)
        part = np.argpartition(d_masked, k - 1, axis=1)[:, :k] if self.m > k else np.tile(np.arange(self.m), (n, 1))
        pd = np.take_along_axis(d_masked, part, axis=1)
        order = np.argsort(pd, axis=1, kind="stable")
        sel = np.take_along_axis(part, order, axis=1)          # (n, k) indices of the monsters
        sel_d = np.take_along_axis(pd, order, axis=1)
        present = np.isfinite(sel_d)
        rows = np.arange(n)[:, None]
        p = rel[rows, sel]
        v = vel[rows, sel]
        reach = self.reach[sel]
        speed = np.where(self.sliding, self.slide_move / SLIDE_PERIOD,
                         np.where(~np.isnan(self.walk_angle), self.walk_speed, 0.0))
        hv = np.stack([np.cos(a), np.sin(a)], axis=1) * speed[:, None]
        vr = v - hv[:, None, :]
        vr2 = np.maximum((vr * vr).sum(axis=2), 1e-6)
        t_cpa = np.clip(-(p * vr).sum(axis=2) / vr2, 0.0, CPA_HORIZON)
        d_cpa = np.hypot(p[..., 0] + vr[..., 0] * t_cpa, p[..., 1] + vr[..., 1] * t_cpa)
        hero = np.stack([self.x, self.y], axis=1)[:, None, :]
        feats = np.empty((n, k, MONSTER_FEATURES))
        feats[..., 0:2] = p / R
        feats[..., 2:4] = np.clip(p / NEAR_SCALE, -1.0, 1.0)
        feats[..., 4:6] = v / 400.0
        feats[..., 6:8] = (self.mon_a[rows, sel] - hero) / R
        feats[..., 8:10] = (self.mon_a[rows, sel] + self.mon_d[rows, sel] - hero) / R
        feats[..., 10] = np.clip((np.where(present, sel_d, 0.0) - reach) / NEAR_SCALE, -0.5, 3.0)
        feats[..., 11] = t_cpa / CPA_HORIZON
        feats[..., 12] = np.clip((d_cpa - reach) / NEAR_SCALE, -0.5, 3.0)
        feats[..., 13] = d_cpa < reach
        feats[..., 14] = 1.0
        feats[~present] = 0.0
        obs[:, base:base + k * MONSTER_FEATURES] = feats.reshape(n, -1)
        return obs
