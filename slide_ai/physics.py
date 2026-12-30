"""Physics of the hero, ported from the map's script (Slide.ts, SlidingMax.ts, Constants.ts).

Units: positions in game units, angles in degrees, times in seconds.
"""
from __future__ import annotations

import math

SLIDE_PERIOD = 0.0075          # Constants.SLIDE_PERIOD: one slide step
CHECK_PERIOD = 0.02            # CheckTerrain et ContactCheck
HERO_ROTATION_SPEED = 0.9549   # turns/s by default (the slide grounds give their own)
PHYSICAL_ACCELERATION_DEGREES = 15.0
PHYSICAL_BRAKING_DEGREES = 50.0


def angles_diff(end_angle: float, start_angle: float) -> float:
    """AnglesDiff: signed difference from start to end, in [-180, 180]."""
    d = (end_angle % 360.0) - (start_angle % 360.0)
    if d < -180.0:
        d += 360.0
    if d > 180.0:
        d -= 360.0
    return d


def max_turn_per_period(rotation_speed: float) -> float:
    """Escaper.setRotationSpeed: maximum degrees per slide step."""
    return rotation_speed * SLIDE_PERIOD * 360.0


def turn_one_period(remaining: float, max_turn: float, current: float, inertia: float):
    """computeSlideTurnForOnePeriod (mode "max", inertie physique).

    Returns the degrees to turn during this step, or None if the hero does not turn
    (the game then leaves the current turn rate unchanged).
    """
    if remaining == 0.0:
        return None
    abs_cap = min(abs(remaining), abs(max_turn))
    if abs_cap <= 0.05:
        return None
    inertia = inertia if inertia > 0 else 1.0
    sens = 1.0 if remaining * max_turn > 0 else -1.0
    max_sq = max_turn * max_turn
    max_change = max_sq / (2.0 * PHYSICAL_ACCELERATION_DEGREES * inertia)
    braking_change = max_sq / (2.0 * PHYSICAL_BRAKING_DEGREES * inertia)
    braking_turn = -braking_change / 2.0 + math.sqrt(
        braking_change * braking_change / 4.0 + 2.0 * braking_change * abs(remaining))
    aimed = sens * min(abs(max_turn), braking_turn)
    diff = aimed - current
    if abs(diff) <= max_change:
        new_turn = aimed
    else:
        new_turn = current + (1.0 if diff > 0 else -1.0) * max_change
    return min(new_turn, abs_cap) if sens > 0 else max(new_turn, -abs_cap)


def time_to_turn(degrees: float, rotation_speed: float = HERO_ROTATION_SPEED, inertia: float = 1.0) -> float:
    """Time to turn by `degrees` from standing (for the tests)."""
    remaining, current, t = float(degrees), 0.0, 0.0
    max_turn = max_turn_per_period(rotation_speed)
    for _ in range(100000):
        step = turn_one_period(remaining, max_turn, current, inertia)
        if step is None:
            break
        current = step
        remaining -= step
        if abs(remaining) < 0.01:
            remaining = 0.0
        t += SLIDE_PERIOD
    return t


# MEC (To_turn_on_slide.ts): after the slide turned the hero half a turn (onto ice that slides backwards, or off it onto other
# ice, or onto it from the ground), an order asking for about that half turn back is ignored for this long; else the order
# the hero had before (the click, the AI's command sent a moment before) would undo the reversal
SWITCH_HOLD = 0.5
SWITCH_HALF_TURN = 165.0      # degrees: an order this far from the facing is "a half turn back"

# Off the ice, the game stops the hero. MEC sends a player's hero on to its last click when that is not a sharp turn
# (AutoContinueAfterSliding: 45 degrees); the script of the map does the same for an AI's hero, with its last order.
KEEP_ON_ANGLE = 45.0

# On ice, an order (about) opposite to the facing turns the hero one way or the other depending on the last degree of its
# facing when the order applies (anglesDiff: 180.5 is -179.5): the model turned it one way, the game the other, and the
# hero slid into a wall or a patrol (Troll Slide level 7, 2026-11-25, two deaths). No order is given further than this from
# the facing: beyond, it is brought back to this, on the side the model turns to (the next decision, 0.09 s later, aims
# where it wanted, the hero having turned)
MAX_ORDER_TURN = 165.0


def bounded_turn(r):
    """The turn (degrees, -180 .. 180] an order asks for, at most MAX_ORDER_TURN either way."""
    if r > MAX_ORDER_TURN:
        return MAX_ORDER_TURN
    if r < -MAX_ORDER_TURN:
        return -MAX_ORDER_TURN
    return r
