"""Roles of the AIs: what each one of the team is for (typed in the game: -ai coop best rusher guardian, -ai rusher 2).

A role is a way of staying with the player (the "leash"). Who goes back for a dead teammate: rescue_share.py. The planner is the same for all of them
(versions.py; until 2026-12-22 the rusher had one with smaller margins, which only made it die more).

    best      1000 to 2000 units ahead of the player (the chain starts with the player).
    rusher    a bit further ahead: 1200 to 2400 units ahead of the AI in front of it.
    guardian  within 1000 units of the player along the course, in front or behind: it plays normally, waits when it is more
              than 1000 ahead and resumes when the player has caught up with it. It turns back for a dead teammate more readily.
    rival     race: waits for the player at the end of each level and starts again with the player when the player dies.
    racer     race: plays the whole map on its own, level after level, and only waits at the end of the last level.

Ahead roles form a chain: the first follows the player, the next one follows the first, and so on.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str            # word typed in the game
    label: str           # shown above the hero
    anchor: str          # "ahead": ahead of the previous ahead-AI (or of the player); "near": around the player
    far: float           # path units. ahead: goes back above this lead; near: waits above this lead over the player
    go: float            # ahead: moves on below this lead; near: moves on when it is no longer ahead of the player (0)
    turn: float          # what going back for a dead teammate costs it, when it accompanies players (rescue_share.py)
    race: bool = False   # race: plays the whole map on its own (passes the levels without waiting for the player)


PROFILES = {
    "best": Profile("best", "Best", "ahead", 2000.0, 1000.0, 1.0),
    "rusher": Profile("rusher", "Rusher", "ahead", 2400.0, 1200.0, 1.0),
    "guardian": Profile("guardian", "Guardian", "near", 1000.0, 0.0, 0.5),
    # race (in co-op they behave like "best"):
    "rival": Profile("rival", "Rival", "ahead", 2000.0, 1000.0, 1.0),
    "racer": Profile("racer", "Racer", "ahead", 2000.0, 1000.0, 1.0, race=True),
}
DEFAULT_ORDER = ("best", "guardian", "rusher")        # role of AI 1, AI 2, AI 3 when none is asked


def resolve(token: str) -> Profile:
    """The role of a word of the state (a map built before 2026-12-22 may still send the name of a planner, v17: best)."""
    return PROFILES.get((token or "").strip().lower(), PROFILES["best"])
