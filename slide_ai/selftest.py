"""A small made-up level (no map needed): an ice corridor between two platforms, crossed by patrols. Used to compile the
planner at installation time (tools/warmup.py) and to check that an installation works (tests/test_selftest.py)."""
from __future__ import annotations

import numpy as np

from .env import EnvConfig, SlideEnv
from .level import Level
from .mapdata import KIND_NONE, KIND_SLIDE, KIND_WALK
from .physics import SLIDE_PERIOD, max_turn_per_period
from .terrain import CODE_KILL, CODE_NONE, geodesic_field

ICE, GRASS = 0, 1


def toy_level(monsters: bool = True) -> Level:
    res = 4.0
    nx, ny = 800, 240                                   # 3200 x 960 units
    codes = np.full((ny, nx), CODE_KILL, dtype=np.uint8)
    codes[40:200, 20:780] = ICE                         # the corridor: 640 units wide
    codes[70:170, 20:80] = GRASS                        # start platform
    codes[70:170, 720:780] = GRASS                      # end platform
    codes[90:150, 300:330] = CODE_KILL                  # an island of deadly ground in the middle
    kind = np.full(256, KIND_WALK, dtype=np.int16)
    move, turn, inertia = np.zeros(256), np.zeros(256), np.ones(256)
    walk = np.full(256, 522.0)
    kind[ICE], move[ICE], turn[ICE] = KIND_SLIDE, 550.0 * SLIDE_PERIOD, max_turn_per_period(0.9549)
    kind[CODE_NONE], kind[CODE_KILL] = KIND_NONE, -1
    start = (100.0, 300.0, 300.0, 660.0)
    end = (2900.0, 300.0, 3100.0, 660.0)
    dist, path_dir, g_origin, g_cell = geodesic_field(codes, (0.0, 0.0), res, end)
    xs = np.array([700.0, 1000.0, 1500.0, 1800.0, 2200.0, 2500.0] if monsters else [])
    mon_a = np.stack([xs, np.full(len(xs), 200.0)], axis=1)
    mon_b = np.stack([xs, np.full(len(xs), 760.0)], axis=1)
    level = Level("selftest", 0, codes, (0.0, 0.0), res, kind, move, turn, inertia, walk, dist, path_dir, g_origin,
                  g_cell, start, end, (0.0, 0.0, nx * res, ny * res), mon_a, mon_b, np.full(len(xs), 375.0),
                  np.full(len(xs), 60.0), 25.0, 0.0)
    level.mon_ids = np.arange(len(xs), dtype=np.int64)
    level.relief, level.slides, level.lane_links = None, None, []
    level.path_loops, level.haz_a, level.haz_b, level.haz_reach = [], mon_a, mon_b, level.mon_reach
    level.path_length = level.distance_to_end(200.0, 480.0)
    return level


def play(level, version="v17", seconds=40.0, seed=1):
    """The planner plays the level in the simulator (perfect commands): (finished, time, decisions)."""
    from . import versions
    cfg = EnvConfig(domain_randomization=False, max_episode_time=1e9, **versions.env_options(version))
    env = SlideEnv(level, cfg)
    env.reset(seed=seed, options={"random_start": False})
    planner = versions.make_planner(version, level, cfg)
    t0, n, last = env.t, 0, None
    while not (env.dead or env.won) and env.t - t0 < seconds:
        a = planner.act(env, last)
        n += 1
        if a < cfg.n_directions:
            last = a
            env.order(a * 360.0 / cfg.n_directions)
        else:
            env.order(-1.0)
        env.advance(cfg.decision_ticks)
    return bool(env.won), env.t - t0, n


def compile_all(level) -> int:
    """Runs every compiled function the companion uses once (same argument types as in a game)."""
    from . import versions
    n = 0
    for version in sorted(versions.VERSIONS):
        won, _, k = play(level, version, seconds=12.0)
        n += k
    return n
