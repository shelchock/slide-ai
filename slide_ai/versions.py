"""Versions of the planner used in the game (piloter.py, profiles.py). The name is the one typed in the chat
(-ai v17). Only the two current versions are kept: the older ones (v1 to v16) and the bench trial variants were removed,
their results are in docs/DEVLOG.md.

    v17  the "best" planner: robust plans, walking measured in game, plans weaving along the path, repair search
    v18  v17 with smaller margins around the monsters (the "rusher" profile)
"""
from __future__ import annotations

# Settings common to every version
COMMON = dict(monster_margin=12.0, wall_margin=8.0, smooth_cost=6.0)

# Walk measured in the game (-probe walk, 2026-11-16, 50 trials): an order is applied after
# 0.005 + max(0, |order - facing| - 10 deg) / 1050 deg/s (+-0.012 s), standing or walking. Bench: deaths x0.51, deaths on
# foot 58 -> 4 (see docs/DEVLOG.md).
WALK_MODEL = dict(walk_rate=1050.0, walk_free=10.0, walk_delay=0.005)
WALK_ENV = dict(walk_start_delay=0.005, walk_turn_rate=1050.0, walk_turn_free=10.0)

END_WEIGHT = 0.3       # walking: of two plans that reach the same point, the one that gets there first wins (fast_planner._scores). Bench 2026-11-12, exit of the level 6 platform: 0: slow (median 7.6 s, up to 23 s), 0.3: 6.3 s, max 15 s, 1 death in 96; 0.5: faster but ordinary levels lose (tryhard 0.8 deaths/min against 0.5), 1.0: 9 deaths at the bush

VERSIONS = {
    # walking keeps 56 units from the deadly ground when it can; the planner falls back to the exact sizes when no plan
    # survives that margin (a platform too small for it). Lattice: candidate plans relative to the path (lane changes,
    # slaloms); dither: headings in between by alternating two directions; repair: reworks the plans that die latest.
    "v17": dict(desc="robust plans, a hero on foot may stop, plans weaving along the path, headings in between, "
                     "repair of the plans that die; walk measured in game",
                kw=dict(chain=True, monster_margin=4.0, walk_margin=56.0,
                        robust_scenarios=((-0.04, 0.0), (0.0, 0.01), (0.04, 0.03)),
                        clearance_weight=0.75, clearance_cap=40.0, walk_stop=True, lattice=True, dither=True,
                        end_weight=END_WEIGHT, repair=True, **WALK_MODEL),
                env=dict(WALK_ENV)),
    "v18": dict(desc="v17 with smaller margins around the monsters (rusher profile)",
                kw=dict(chain=True, monster_margin=2.0, walk_margin=16.0,
                        robust_scenarios=((-0.02, 0.0), (0.02, 0.01)),
                        clearance_weight=0.3, clearance_cap=40.0, walk_stop=True, lattice=True, dither=True,
                        end_weight=END_WEIGHT, repair=True, **WALK_MODEL),
                env=dict(WALK_ENV)),
}
DEFAULT = "v17"


def resolve(name: str) -> str:
    if name not in VERSIONS:
        raise ValueError("unknown planner: %s (versions: %s)" % (name, ", ".join(VERSIONS)))
    return name


def make_planner(name: str, level, cfg, parallel=False):
    """Planner of version `name` for a level. parallel: plans spread over the cores (bench);
    in the game, one core per hero."""
    from .fast_planner import FastPlanner
    kw = dict(COMMON, **VERSIONS[resolve(name)]["kw"])
    return FastPlanner(level, cfg, **kw, parallel=parallel)


def env_options(name: str) -> dict:
    """Model of the world the version assumes (to project the state to when the command applies)."""
    return dict(VERSIONS[resolve(name)]["env"])


def chained(name: str) -> bool:
    return VERSIONS[resolve(name)]["kw"].get("chain", False)
