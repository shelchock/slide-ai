"""A planner that "cheats": it knows the state of the level and tries plans in the simulator.

At each decision it simulates a few hundred plans in parallel over a short horizon (~2 s), and
applies the first step of the best one, then starts again at the next decision (model predictive control).
A plan is a sequence of directions, one per decision (-1: follow the path). Families of plans:
  - "hold direction a for k decisions, then follow the path";
  - the best plan of the previous decision, shifted (a good idea is not lost), and variants of it;
  - random plans in 2 or 3 segments (go round, wait by circling, then go on).
Ranking: survive the horizon, then arrive, then progress the most. With margins, it plans
first with bigger monsters and thicker walls; if no plan survives them, at exact sizes.
"""
from __future__ import annotations

import numpy as np

from .batch_env import DEATH_NONE, BatchSim
from .env import EnvConfig, SlideEnv
from .physics import SLIDE_PERIOD
from .terrain import CODE_KILL, _any_within

_STATE = ["x", "y", "facing", "remaining", "turn_rate", "slide_move", "max_turn", "inertia", "walk_speed",
          "t", "t0", "next_check", "check_x", "check_y", "prev_dist", "best_dist", "start_dist", "last_record_t"]
FOLLOW = -1


def soft_from_values(values: np.ndarray, temperature: float = 100.0) -> np.ndarray:
    """Probability distribution over the directions: the safe ones, weighted by progress (in units).

    If none is safe, everything goes to the one(s) that die the latest.
    """
    safe = values > -1e6
    if safe.any():
        v = np.where(safe, values, -np.inf)
        w = np.exp((v - v.max()) / temperature)
    else:
        w = (values == values.max()).astype(np.float64)
    return w / w.sum()


class Planner:
    BATCH_SIMS = True            # the numpy simulators (reference planner); the compiled planner does without them

    def __init__(self, level, config: EnvConfig | None = None, horizon: int = 22, hold_lengths=(2, 6, 22),
                 monster_margin: float = 0.0, wall_margin: float = 0.0, n_mutations: int = 31,
                 n_random: int = 64, seed: int = 0, smooth_cost: float = 0.0):
        self.cfg = config or EnvConfig()
        self.level = level
        self.horizon = horizon
        self.hold = hold_lengths
        self.rng = np.random.default_rng(seed)
        nd = self.cfg.n_directions
        # family 1, fixed: hold a for k, then follow the path
        rows = []
        for a in range(nd):
            for k in hold_lengths:
                r = np.full(horizon, FOLLOW)
                r[:min(k, horizon)] = a
                rows.append(r)
        self.base_plans = np.array(rows, dtype=np.int64)
        self.plans = [(a, k) for a in range(nd) for k in hold_lengths]
        self.n_mutations = n_mutations
        # cost per step of direction (22.5 deg) changed, in progress units: at equal safety, a
        # smooth trajectory rather than zigzags (more natural to watch, and less hesitation)
        self.smooth_cost = smooth_cost
        self.last_dir = None
        self.n_random = n_random
        self.n_plans = len(self.base_plans) + 1 + n_mutations + n_random
        self.reach = level.mon_reach + level.hero_radius
        self.sim = self.safe_sim = None
        self.margin = monster_margin
        self.wall_margin = wall_margin
        self.has_margin = monster_margin > 0 or wall_margin > 0
        if self.BATCH_SIMS:
            self.sim = BatchSim(level, self.n_plans, self.cfg)
        if self.BATCH_SIMS and self.has_margin:
            self.safe_sim = BatchSim(level, self.n_plans, self.cfg)
            if wall_margin > 0:
                k = int(np.ceil(wall_margin / level.raster_res))
                codes = level.codes.copy()
                codes[_any_within(codes == CODE_KILL, k)] = CODE_KILL
                padded = np.pad(codes, self.safe_sim._code_pad, constant_values=CODE_KILL)
                self.safe_sim._codes_flat = padded.ravel()
        self.used_margin = False
        self.step_time = self.cfg.decision_ticks * SLIDE_PERIOD
        self.prev_plan = None        # previous best plan (directions actually simulated)
        self.prev_t = None
        self.best_plan = None
        self.first_action = None
        self.last_values = np.zeros(self.cfg.n_directions)

    # ------------------------------------------------------------------ plans
    def reset(self):
        """New game / respawn: forget the previous plan."""
        self.prev_plan = None
        self.prev_t = None

    def _candidates(self, t: float) -> np.ndarray:
        H, nd, rng = self.horizon, self.cfg.n_directions, self.rng
        out = [self.base_plans]
        # family 2: previous plan, shifted, and its variants
        if self.prev_plan is not None and self.prev_t is not None:
            shift = max(1, int(round((t - self.prev_t) / self.step_time)))
            warm = np.full(H, FOLLOW)
            if shift < H:
                warm[:H - shift] = self.prev_plan[shift:]
        else:
            warm = self.base_plans[rng.integers(len(self.base_plans))].copy()
        muts = np.repeat(warm[None], self.n_mutations, axis=0)
        resolved_dir = np.where(warm >= 0, warm, rng.integers(nd))
        for i in range(self.n_mutations):
            p = rng.integers(H)
            L = rng.integers(1, 8)
            base = resolved_dir[p]
            muts[i, p:p + L] = (base + rng.choice((-2, -1, 1, 2))) % nd if rng.random() < 0.6 else rng.integers(nd)
        out += [warm[None], muts]
        # family 3: 2 or 3 random segments
        rnd = np.full((self.n_random, H), FOLLOW)
        for i in range(self.n_random):
            pos = 0
            for seg in range(rng.integers(2, 4)):
                L = rng.integers(1, 10)
                rnd[i, pos:pos + L] = rng.integers(nd)
                pos += L
                if pos >= H:
                    break
            if rng.random() < 0.5 and pos < H:          # else: follow the path
                rnd[i, pos:] = rng.integers(nd)
        out.append(rnd)
        return np.concatenate(out, axis=0)

    # ------------------------------------------------------------------ simulation
    def _load(self, env: SlideEnv, s: BatchSim, margin: float):
        p = env.patrols
        # only the monsters reachable during the horizon (the cost depends a lot on it)
        R = self.horizon * self.step_time * 650.0 + 100.0 + margin
        lo = np.minimum(p.a, p.a + p.d) - (self.reach + margin)[:, None]
        hi = np.maximum(p.a, p.a + p.d) + (self.reach + margin)[:, None]
        sel = np.nonzero((env.x >= lo[:, 0] - R) & (env.x <= hi[:, 0] + R)
                         & (env.y >= lo[:, 1] - R) & (env.y <= hi[:, 1] + R))[0]
        n = s.n
        s.m = len(sel)
        s.mon_a = np.repeat(p.a[sel][None], n, axis=0)
        s.mon_d = np.repeat(p.d[sel][None], n, axis=0)
        s.mon_travel = np.repeat(p.travel[sel][None], n, axis=0)
        s.mon_pause = np.repeat(p.pause[sel][None], n, axis=0)
        s.mon_cycle = np.repeat(p.cycle[sel][None], n, axis=0)
        s.mon_phase = np.repeat(p.phase[sel][None], n, axis=0)
        s.reach = self.reach[sel] + margin
        for name in _STATE:
            getattr(s, name)[:] = getattr(env, name)
        s.sliding[:] = env.sliding
        s.walk_angle[:] = np.nan if env.walk_angle is None else env.walk_angle
        s.dead[:] = DEATH_NONE
        s.won[:] = False

    def _run(self, env, s, plans, margin):
        """Scores of the plans and directions actually played (the path followed, resolved)."""
        self._load(env, s, margin)
        nd = self.cfg.n_directions
        n = s.n
        executed = np.empty_like(plans)
        death_step = np.full(n, self.horizon + 1)
        won_step = np.full(n, self.horizon + 1)
        for k in range(self.horizon):
            col = plans[:, k]
            if (col == FOLLOW).any():
                d = s.path_direction(s.x, s.y)
                follow = np.mod(np.rint(np.degrees(np.arctan2(d[:, 1], d[:, 0])) / (360.0 / nd)), nd).astype(np.int64)
                col = np.where(col == FOLLOW, follow, col)
            executed[:, k] = col
            s.step(col)
            dead = (s.dead != DEATH_NONE) & (death_step > self.horizon)
            death_step[dead] = k
            won = s.won & (won_step > self.horizon)
            won_step[won] = k
        # survive first, then arrive, then progress the most
        progress = np.where(np.isfinite(s.best_dist), -s.best_dist, -1e9)
        # progress relative to the start of the plan, so that the temperature has a meaning (game units)
        progress = progress + env.best_dist if np.isfinite(env.best_dist) else progress
        if self.smooth_cost > 0:
            seq = executed if self.last_dir is None else np.concatenate(
                [np.full((n, 1), self.last_dir), executed], axis=1)
            step = np.abs(np.diff(seq, axis=1))
            step = np.minimum(step, nd - step)
            if self.last_dir is not None:
                step[:, 0] *= 2          # changing the current command counts double (hesitations)
            progress = progress - self.smooth_cost * step.sum(axis=1)
        scores = np.where(death_step <= self.horizon, -1e7 + death_step * 1e4,
                          np.where(won_step <= self.horizon, 1e5 - won_step, progress))
        if self.prev_plan is not None:
            # on a tie (in particular if everything dies), keep the rest of the previous plan
            scores[len(self.base_plans)] += 1.0
        return scores, executed

    def action_values(self, env: SlideEnv, last_dir=None) -> np.ndarray:
        """Score of the best plan starting with each direction (> -1e6: survives the horizon).
        last_dir: direction commanded at the moment (for the cost of changing direction)."""
        self.last_dir = last_dir
        plans = self._candidates(env.t)
        result = None
        if self.safe_sim is not None:
            scores, executed = self._run(env, self.safe_sim, plans, self.margin)
            if (scores > -1e6).any():
                self.used_margin = True
                result = scores, executed
        if result is None:
            self.used_margin = False
            result = self._run(env, self.sim, plans, 0.0)
        scores, executed = result
        best = int(np.argmax(scores))
        self.best_plan = executed[best].copy()
        self.prev_plan, self.prev_t = self.best_plan, env.t
        self.first_action = executed[:, 0]
        out = np.full(self.cfg.n_directions, -np.inf)
        np.maximum.at(out, executed[:, 0], scores)
        self.last_values = out
        return out

    def act(self, env: SlideEnv, last_dir=None) -> int:
        self.action_values(env, last_dir)
        return int(self.best_plan[0])

    def soft_target(self, env: SlideEnv, temperature: float = 100.0) -> np.ndarray:
        return soft_from_values(self.action_values(env), temperature)
