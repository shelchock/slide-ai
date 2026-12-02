"""AI profiles: what each AI of the team is for (typed in the game: -ai coop best rusher guardian).

A profile is a planner version plus a way of staying with the player (the "leash") and a rescue policy.

    best      the best planner (v17), 1000 to 2000 units ahead of the player (the chain starts with the player).
    rusher    takes more risks (planner v18, less margin around the monsters) and runs a bit further ahead:
              1200 to 2400 units ahead of the AI in front of it. Dies more often.
    guardian  v17 again (nothing safer was found: see README), kept within 1000 units of the player along the course,
              in front or behind: it plays normally, waits when it is more than 1000 ahead and resumes when the player
              has caught up with it. It goes to every dead teammate.
    rival     versus: the best planner; waits for the player at the end of each level and starts again with the
              player when the player dies (what -ai versus has always done).
    racer     versus: the best planner; plays the whole map on its own, level after level, and only waits at the end
              of the last level (-ai race, or -ai versus racer rival for one of each).

Ahead profiles form a chain: the first follows the player, the next one follows the first, and so on. A "vN" token
(-ai coop v3) is a profile of the best kind with that planner version.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import versions


@dataclass(frozen=True)
class Profile:
    name: str            # token typed in the game
    label: str           # shown above the hero
    version: str         # planner version (versions.py)
    anchor: str          # "ahead": ahead of the previous ahead-AI (or of the player); "near": around the player
    far: float           # path units. ahead: goes back above this lead; near: waits above this lead over the player
    go: float            # ahead: moves on below this lead; near: moves on when it is no longer ahead of the player (0)
    rescues: str         # "passing": a dead teammate only if it is on the way; "all": every dead teammate
    race: bool = False   # versus: plays the whole map on its own (passes the levels without waiting for the player)


RUSHER_VERSION = "v18"   # v17 with less margin around the monsters
BEST_VERSION = "v17"     # docs/DEVLOG.md

PROFILES = {
    "best": Profile("best", "Best", BEST_VERSION, "ahead", 2000.0, 1000.0, "passing"),
    "rusher": Profile("rusher", "Rusher", RUSHER_VERSION, "ahead", 2400.0, 1200.0, "passing"),
    "guardian": Profile("guardian", "Guardian", BEST_VERSION, "near", 1000.0, 0.0, "all"),
    # versus (in co-op they behave like "best"):
    "rival": Profile("rival", "Rival", BEST_VERSION, "ahead", 2000.0, 1000.0, "passing"),
    "racer": Profile("racer", "Racer", BEST_VERSION, "ahead", 2000.0, 1000.0, "passing", race=True),
}
DEFAULT_ORDER = ("best", "guardian", "rusher")        # profile of AI 1, AI 2, AI 3 when none is asked


def resolve(token: str, slot: int = 1) -> Profile:
    """Profile of a token typed in the game: a profile name, or a planner version (vN: behaves like the best)."""
    token = (token or "").strip().lower()
    if token in PROFILES:
        return PROFILES[token]
    if token in versions.VERSIONS:
        base = PROFILES["best"]
        return Profile(token, "AI %d" % slot, versions.resolve(token), base.anchor, base.far, base.go, base.rescues,
                       base.race)
    raise ValueError("unknown AI profile or planner: %s (profiles: %s)" % (token, ", ".join(PROFILES)))
