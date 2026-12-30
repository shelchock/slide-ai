"""Compiled planner (numba): the same plans and the same physics as planner.Planner, 20 to 50 times cheaper.

The numpy planner (planner.Planner) moves the plans all together, tick by tick: its cost
comes mostly from the hundreds of numpy operations per decision, not from the computation itself. Here each plan is
simulated by a compiled loop, and stops as soon as it dies or arrives.

Besides the patrols, it knows the "straight-line" monsters (monster spawners): position
p0 at time t0, velocity v, present until t1 (they vanish leaving their area).
tests/test_fast_planner.py checks that it gives the same scores as planner.Planner.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .lava import SIDE, TIGHT, goal_table, margins, widest
from .mapdata import KIND_SLIDE
from .physics import (CHECK_PERIOD, KEEP_ON_ANGLE, PHYSICAL_ACCELERATION_DEGREES, PHYSICAL_BRAKING_DEGREES, SLIDE_PERIOD,
                      MAX_ORDER_TURN, SWITCH_HALF_TURN, SWITCH_HOLD, max_turn_per_period)
from .planner import FOLLOW, Planner
from .relief import CONTACT_HEIGHT, gravity_pair, z_at
from .slides import MAX_FORCED_STEPS
from .terrain import CODE_KILL, CODE_NONE

# The game lets a revived hero walk 0.2 to 0.5 s after the revival (logs of 2026-11-16); the planner freezes it 1.4 s on foot too.
# Freeing it was tried at the bench (194 games, with and without counting the invulnerability 0.6 s shorter): 57 and 66 deaths
# against 54, deaths within 5 s of a revival 9 against 4: not better; left off until a game says otherwise.
FREEZE_ON_FOOT_FIX = False
WALK_FACE_RATE, WALK_FACE_K, WALK_FACE_RAMP = 330.0, 8.0, 0.08    # facing of a walking hero (fit of -probe walk: rms 3.5 deg)
ACC = PHYSICAL_ACCELERATION_DEGREES
BRK = PHYSICAL_BRAKING_DEGREES
PAD = 2                     # cells of deadly terrain added around the raster of a level


SURVIVE = object()           # set_goal(next_level=SURVIVE): after the arrival the plan has only to stay alive
SURVIVE_STEPS = 4            # steps of a plan (about 0.4 s) it has to live after the finish, on the ground alone


def padded_codes(level, margin: float = 0.0):
    """Terrain codes of the level as the compiled kernel reads them (flat, surrounded by deadly cells), with the deadly
    terrain grown by `margin` units. Computed once per level and margin and shared by all the planners of the level
    (three AIs used to hold three copies of each, as 64-bit integers: 50 to 190 MB per level and AI)."""
    from .terrain import _any_within
    cache = level.__dict__.setdefault("_padded_codes", {})
    k = int(np.ceil(margin / level.raster_res)) if margin > 0 else 0
    if k not in cache:
        codes = _grown(level.codes, k, level.raster_res, _finish_cells(level))
        cache[k] = np.ascontiguousarray(np.pad(codes, PAD, constant_values=CODE_KILL).astype(np.uint8).ravel())
    return cache[k]


def _finish_cells(level):
    """Rows and columns (j0, j1, i0, i1) of the level's own finish in the raster (not of a goal's copy of the level)."""
    x0, y0, x1, y1 = level.__dict__.setdefault("_finish_rect", tuple(float(v) for v in level.end_region))
    if not (math.isfinite(x0 + y0 + x1 + y1) and x0 <= x1 and y0 <= y1):
        return None
    (ox, oy), res, (ny, nx) = level.raster_origin, level.raster_res, level.codes.shape
    i0, i1 = int(math.ceil((x0 - ox) / res)), int(math.floor((x1 - ox) / res)) + 1
    j0, j1 = int(math.ceil((y0 - oy) / res)), int(math.floor((y1 - oy) / res)) + 1
    i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, nx), min(j1, ny)
    return (j0, j1, i0, i1) if i0 < i1 and j0 < j1 else None


def _grown(codes, k, res, finish=None):
    """The codes with the deadly ground grown by k cells (the small deadly blobs by less: terrain.SMALL_KILL_MARGIN).
    finish (rows, columns): when nothing safe is left of it, the deadly ground inside it is not grown. A hero entering the
    finish has won: what lies behind its edge does not matter (Slideme4official level 9, 2026-12-23: 16 units of safe ground
    in the finish, the AIs stood 40 units from it until the bridge closed under them)."""
    from .terrain import SMALL_KILL_MARGIN, _any_within, small_kill_mask
    if k <= 0:
        return codes
    if finish is not None:
        out = _grown(codes, k, res)
        j0, j1, i0, i1 = finish
        inside = codes[j0:j1, i0:i1]
        if (out[j0:j1, i0:i1] != CODE_KILL).any() or not (inside != CODE_KILL).any():
            return out
        free = codes.copy()
        free[j0:j1, i0:i1][inside == CODE_KILL] = CODE_NONE
        out = _grown(free, k, res)
        out[j0:j1, i0:i1][inside == CODE_KILL] = CODE_KILL
        return out
    small = small_kill_mask(codes, res)
    codes = codes.copy()
    codes[_any_within((codes == CODE_KILL) & ~small, k)] = CODE_KILL
    codes[_any_within(small, min(k, int(np.ceil(SMALL_KILL_MARGIN / res))))] = CODE_KILL
    return codes


def _grown_no_ice(level, codes, k):
    """The codes with the deadly ground AND the ice grown by k cells (padded_codes_no_ice)."""
    from .terrain import _any_within
    bad = (codes == CODE_KILL) | ((level.code_kind[codes] == KIND_SLIDE) & (codes != CODE_KILL))
    codes = codes.copy()
    codes[_any_within(bad, k)] = CODE_KILL
    return codes


def refresh_padded_window(level, j0, j1, i0, i1):
    """level.codes changed in rows j0..j1, columns i0..i1 (both included): the padded copies already computed are made
    again there, and only there (scripted.py: a trigger of the map repaints a few tiles; the whole level took 0.4 s per
    copy)."""
    ny, nx = level.codes.shape
    hp, wp = ny + 2 * PAD, nx + 2 * PAD
    for key, flat in level.__dict__.get("_padded_codes", {}).items():
        ice = not isinstance(key, int)
        k = key[1] if ice else key
        m = k + 8                               # (the growth and the small blobs read this far around)
        fin, (cj0, cj1, ci0, ci1) = None if ice else _finish_cells(level), (j0, j1, i0, i1)
        if fin is not None and not (fin[1] + m < j0 or fin[0] - m > j1 or fin[3] + m < i0 or fin[2] - m > i1):
            j0, j1, i0, i1 = min(j0, fin[0]), max(j1, fin[1] - 1), min(i0, fin[2]), max(i1, fin[3] - 1)
        else:
            fin = None
        wj0, wj1 = max(j0 - m, 0), min(j1 + m, ny - 1)
        wi0, wi1 = max(i0 - m, 0), min(i1 + m, nx - 1)
        sub = level.codes[wj0:wj1 + 1, wi0:wi1 + 1]
        if fin is not None:
            fin = (fin[0] - wj0, fin[1] - wj0, fin[2] - wi0, fin[3] - wi0)
        g = _grown_no_ice(level, sub, k) if ice else _grown(sub, k, level.raster_res, fin)
        # rows / columns written: the change and k cells around it
        a0, a1 = max(j0 - k, 0), min(j1 + k, ny - 1)
        b0, b1 = max(i0 - k, 0), min(i1 + k, nx - 1)
        view = flat.reshape(hp, wp)
        view[a0 + PAD:a1 + PAD + 1, b0 + PAD:b1 + PAD + 1] = g[a0 - wj0:a1 - wj0 + 1, b0 - wi0:b1 - wi0 + 1]
        j0, j1, i0, i1 = cj0, cj1, ci0, ci1


@njit(cache=True, nogil=True)
def _code_at(x, y, codes, w, h, pad, ox, oy, res):
    if x < ox or y < oy:
        return CODE_KILL
    i = int(math.floor((x - ox) / res + 0.5)) + pad
    j = int(math.floor((y - oy) / res + 0.5)) + pad
    if i < 0 or i >= w or j < 0 or j >= h:
        return CODE_KILL
    return codes[j * w + i]


@njit(cache=True, nogil=True)
def _burning(x, y, t, lava, lava_p):
    """Is the tile under (x, y) on fire at time t? lava: tiles from the source (0: never burns), on the map's vertices; lava_p: origin
    (x, y), time the fire was lit, tick, ticks a tile burns, ticks of a period, margins (s) before and after, and (units) around."""
    j = int(math.floor((y - lava_p[1]) / 128.0 + 0.5))
    i = int(math.floor((x - lava_p[0]) / 128.0 + 0.5))
    if j < 0 or i < 0 or j >= lava.shape[0] or i >= lava.shape[1] or lava[j, i] <= 0:
        return False
    age = t - lava_p[2] - lava_p[3] * lava[j, i] + lava_p[6]        # since this tile first caught fire (the margin before it)
    return age >= 0.0 and age % (lava_p[3] * lava_p[5]) < lava_p[3] * lava_p[4] + lava_p[6] + lava_p[7]


@njit(cache=True, nogil=True)
def _dist_to_end(x, y, dist, gox, goy, cell):
    gx = (x - gox) / cell - 0.5
    gy = (y - goy) / cell - 0.5
    i0 = int(math.floor(gx))
    j0 = int(math.floor(gy))
    fx = gx - i0
    fy = gy - j0
    h, w = dist.shape
    num = 0.0
    den = 0.0
    best = math.inf
    for k in range(4):
        dj = k // 2
        di = k % 2
        wgt = (fx if di else 1.0 - fx) * (fy if dj else 1.0 - fy)
        j = j0 + dj
        i = i0 + di
        v = math.inf
        if 0 <= j < h and 0 <= i < w:
            v = dist[j, i]
        if math.isfinite(v):
            num += v * wgt
            den += wgt
        if v < best:
            best = v
    if den >= 1e-6:
        return num / max(den, 1e-12)
    return best


ISLAND_CELLS = 400           # cells looked at around a place without a way, at most


@njit(cache=True, nogil=True)
def _island(i0, j0, dist, gox, goy, cell, ground, w, h, pad, ox, oy, res):
    """The cell (i0, j0) is safe ground without a way to the goal: an island, no cell near it has one either (True), or a hole in the
    field, the place of a still monster (False: the way is beside)?"""
    gh, gw = dist.shape
    R = 64
    seen = np.zeros((2 * R + 1, 2 * R + 1), dtype=np.bool_)
    li, lj = np.empty(ISLAND_CELLS + 9, dtype=np.int64), np.empty(ISLAND_CELLS + 9, dtype=np.int64)
    li[0], lj[0] = i0, j0
    seen[R, R] = True
    n, q = 1, 0
    while q < n and n < ISLAND_CELLS:
        i, j = li[q], lj[q]
        q += 1
        for v in range(max(j - 1, 0), min(j + 2, gh)):
            for u in range(max(i - 1, 0), min(i + 2, gw)):
                a, b = v - j0 + R, u - i0 + R
                if a < 0 or a > 2 * R or b < 0 or b > 2 * R or seen[a, b]:
                    continue
                seen[a, b] = True
                if math.isfinite(dist[v, u]):
                    return False
                if _code_at(gox + (u + 0.5) * cell, goy + (v + 0.5) * cell, ground, w, h, pad, ox, oy, res) != CODE_KILL:
                    li[n], lj[n] = u, v
                    n += 1
    return True


@njit(cache=True, nogil=True)
def _no_way(x, y, dist, gox, goy, cell, ground, w, h, pad, ox, oy, res):
    """(x, y), from which no cell around has a way to the goal: 2 on an island, 1 elsewhere."""
    gh, gw = dist.shape
    i0 = int(math.floor((x - gox) / cell - 0.5))
    j0 = int(math.floor((y - goy) / cell - 0.5))
    got = 1
    for j in range(max(j0, 0), min(j0 + 2, gh)):
        for i in range(max(i0, 0), min(i0 + 2, gw)):
            if _code_at(gox + (i + 0.5) * cell, goy + (j + 0.5) * cell, ground, w, h, pad, ox, oy, res) != CODE_KILL:
                if not _island(i, j, dist, gox, goy, cell, ground, w, h, pad, ox, oy, res):
                    return 1
                got = 2
    return got


@njit(cache=True, nogil=True)
def _follow_dir(x, y, path_dir, gox, goy, cell, nd):
    i = int(math.floor((x - gox) / cell))
    j = int(math.floor((y - goy) / cell))
    h = path_dir.shape[0]
    w = path_dir.shape[1]
    dx = 0.0
    dy = 0.0
    if 0 <= j < h and 0 <= i < w:
        dx = path_dir[j, i, 0]
        dy = path_dir[j, i, 1]
    a = np.rint(math.degrees(math.atan2(dy, dx)) / (360.0 / nd))
    return int(a) % nd


REL = 100                   # plan entries >= REL: direction of the path + (entry - REL) steps of 22.5 degrees
PACE_BACK = 3.0             # regulated pace: cost of each unit of retreat from the best point of the plan...
PACE_BACK_FREE = 40.0       # ... beyond this (weaving across the corridor moves the path distance a little both ways)


def paint_kill_disc(level, x: float, y: float, r: float):
    """Makes a disc of the level deadly (a place found deadly by the heroes: piloter.LevelBrain.sync_learned): in the codes
    and, in place, in every padded copy already computed (padded_codes, padded_codes_no_ice), each grown by its own margin.
    Dropping the copies made every planner of the level compute them again, over the whole level: 0.4 to 0.6 s without a
    decision for every AI at once (The Slide Garden level 4, 2026-11-21: one AI touched the edge of the ground, the two
    others slid into the wall during that pause)."""
    from .terrain import _any_within
    res = level.raster_res
    ox, oy = level.raster_origin
    ny, nx = level.codes.shape
    i0, i1 = max(int((x - r - ox) / res), 0), min(int((x + r - ox) / res) + 2, nx)
    j0, j1 = max(int((y - r - oy) / res), 0), min(int((y + r - oy) / res) + 2, ny)
    if i0 >= i1 or j0 >= j1:
        return
    xs = ox + res * np.arange(i0, i1)
    ys = oy + res * np.arange(j0, j1)
    disc = np.hypot(xs[None, :] - x, ys[:, None] - y) <= r
    level.codes[j0:j1, i0:i1][disc] = CODE_KILL
    hp, wp = ny + 2 * PAD, nx + 2 * PAD
    for key, flat in level.__dict__.get("_padded_codes", {}).items():
        k = key if isinstance(key, int) else key[1]
        grown = np.pad(disc, k)
        if k > 0:
            grown = _any_within(grown, k)
        # rows / columns of `grown` in the padded raster
        pj0, pi0 = j0 - k + PAD, i0 - k + PAD
        a0, b0 = max(0, -pj0), max(0, -pi0)
        a1, b1 = min(grown.shape[0], hp - pj0), min(grown.shape[1], wp - pi0)
        if a0 >= a1 or b0 >= b1:
            continue
        view = flat.reshape(hp, wp)
        view[pj0 + a0:pj0 + a1, pi0 + b0:pi0 + b1][grown[a0:a1, b0:b1]] = CODE_KILL


def _held_heading(seq, nd):
    """The plans' actions with each STOP (nd) replaced by the heading held before it (-1 at the start: none)."""
    out = np.array(seq, dtype=np.int64, copy=True)
    out[out == nd] = -1
    for j in range(1, out.shape[1]):
        col = out[:, j]
        hold = col < 0
        col[hold] = out[hold, j - 1]
    return out


def padded_codes_no_ice(level, margin: float):
    """Like padded_codes, with the ice made deadly as well, `margin` units around: the terrain of a walking hero's plans that
    must stay on the platform (fast_planner, `sequential`)."""
    from .terrain import _any_within
    from .mapdata import KIND_SLIDE
    cache = level.__dict__.setdefault("_padded_codes", {})
    k = int(np.ceil(margin / level.raster_res))
    key = ("ice", k)
    if key not in cache:
        codes = _grown_no_ice(level, level.codes, k)
        cache[key] = np.ascontiguousarray(np.pad(codes, PAD, constant_values=CODE_KILL).astype(np.uint8).ravel())
    return cache[key]


@njit(cache=True, nogil=True)
def _monster_table(t0, next_check, n_ticks, t_shift, hx, hy, vmax, slack,
                   mon_a, mon_d, mon_travel, mon_pause, mon_cycle, mon_phase, mon_reach, mon_z,
                   lin_p0, lin_v, lin_t0, lin_t1, lin_reach):
    """Where every monster is at each contact check of the horizon, computed once per decision instead of once per
    plan: all the plans of a decision run on the same clock (the checks fall at the same instants), only the hero
    differs. And at check number c the hero is at most vmax x (time since the start) away from where it started:
    the monsters further than that (plus their reach and `slack`) cannot touch any plan and are left out.

    Returns two lists in "start index per check" form (patrols, then straight-line monsters):
    start (C + 1), x, y, reach of each monster kept at each check. Same instants and same positions as the loop this
    replaces (the scores are identical, tests/test_fast_planner.py); on a dense level the monsters were 80 % of the
    cost of a decision (Impossible Slide, level 7: 150 patrols + 30 spawned monsters, 48 ms per decision)."""
    m = mon_a.shape[0]
    q = lin_p0.shape[0]
    times = np.empty(n_ticks)
    C = 0
    t = t0
    nc = next_check
    for _ in range(n_ticks):
        t += SLIDE_PERIOD
        if t >= nc:
            nc += CHECK_PERIOD
            times[C] = t
            C += 1
    m_start = np.zeros(C + 1, dtype=np.int64)
    l_start = np.zeros(C + 1, dtype=np.int64)
    m_x = np.empty(max(C * m, 1))
    m_y = np.empty(max(C * m, 1))
    m_r = np.empty(max(C * m, 1))
    m_z = np.empty(max(C * m, 1))
    l_x = np.empty(max(C * q, 1))
    l_y = np.empty(max(C * q, 1))
    l_r = np.empty(max(C * q, 1))
    nm = 0
    nl = 0
    for c in range(C):
        tm = times[c] + t_shift
        far = vmax * (times[c] - t0) + slack
        for i in range(m):
            u = (tm + mon_phase[i]) % mon_cycle[i]
            tr = mon_travel[i]
            if u < tr:
                sgm = u / tr
            elif u < tr + mon_pause[i]:
                sgm = 1.0
            elif u < 2 * tr + mon_pause[i]:
                sgm = 1.0 - (u - tr - mon_pause[i]) / tr
            else:
                sgm = 0.0
            px = mon_a[i, 0] + mon_d[i, 0] * sgm
            py = mon_a[i, 1] + mon_d[i, 1] * sgm
            lim = far + mon_reach[i]
            if (px - hx) * (px - hx) + (py - hy) * (py - hy) <= lim * lim:
                m_x[nm] = px
                m_y[nm] = py
                m_r[nm] = mon_reach[i]
                m_z[nm] = mon_z[i]
                nm += 1
        m_start[c + 1] = nm
        for i in range(q):
            if tm < lin_t0[i] or tm > lin_t1[i]:
                continue
            px = lin_p0[i, 0] + lin_v[i, 0] * (tm - lin_t0[i])
            py = lin_p0[i, 1] + lin_v[i, 1] * (tm - lin_t0[i])
            lim = far + lin_reach[i]
            if (px - hx) * (px - hx) + (py - hy) * (py - hy) <= lim * lim:
                l_x[nl] = px
                l_y[nl] = py
                l_r[nl] = lin_reach[i]
                nl += 1
        l_start[c + 1] = nl
    return m_start, m_x, m_y, m_r, m_z, l_start, l_x, l_y, l_r, times


PAD_REPEAT = 1.0             # s: MEC repeats a contact with the same monster (a jump pad too) only after this
LAND_PAIRS = 1500             # pairs of slide steps (15 ms each) a flight is followed for after the end of a plan
LAND_ROOM, LAND_DRIFT, LAND_ROOM_MAX = 24.0, 0.06, 96.0       # units of good ground wanted before and behind a landing: 24 + 6 % of the way
LAND_TIGHT = 1200.0           # units: what a landing without that room costs
PORTAL_START_GRACE = 0.45     # s: a plan that starts on a portal's end may stay there this long (see _simulate_py)

def _simulate_py(plans, hero, codes, wcodes, cw, ch, pad, ox, oy, res,
              kind_t, move_t, turn_t, inertia_t, walk_t,
              dist, path_dir, gox, goy, cell, end_region, dist2, path_dir2, end2, has_next,
              m_start, m_x, m_y, m_r, m_z, l_start, l_x, l_y, l_r,
              decision_ticks, nd, zgrid, zox, zoy, zg, turn_air, use_relief, walk_delay, clear_cap,
              s_ent, s_ext, s_ang, s_mv, s_cta, s_box, mates, mate_time, pace_step, wide_codes, walk_free, walk_rate,
              pad_x, pad_y, pad_r, pad_j, pad_free, p_ax, p_ay, p_bx, p_by, p_one, p_r, p_frz, p_off,
              pm_ax, pm_ay, pm_bx, pm_by, lava, lava_p, lava_i, lava_ok, ground):
    """Simulates each plan; returns (step of death, step of arrival, best distance, best distance to
    the next goal, smallest gap to the monsters, directions played, mean gap to the pace asked,
    smallest gap to the teammates).
    pace_step (>= 0: regulated pace): progress wanted per step, in path units; at the end of each step the plan is
    compared with a hero advancing at that constant pace (mean gap, in units), and each unit
    of retreat from the best point of the plan costs PACE_BACK (else the best plan was often "go back, then catch up",
    and the hero, which plays only its first step, went back for ever).
    m_* / l_*: positions of the monsters at each check (_monster_table).
    mates (k, 4): x, y, vx, vy of the other heroes at the start of the plan; their gap to the hero is measured once,
    mate_time seconds later (beyond, their course is no longer predictable; sooner, no plan has had the
    time to move away: measured over the whole duration, the gap at the start counted for every plan and told
    none apart).
    Entry of a plan: direction 0..nd-1, nd = stop (on foot), -1 = follow the path, REL + k = direction of the path
    turned by k steps (plans "weaving", relative to the corridor).
    use_relief: ground with relief (relief.py): flight, without check of the ground nor turning in the air.
    has_next (versions >= v2): after the arrival the plan goes on towards the next goal (dist2, path_dir2);
    a death after the arrival counts (before, diving into a dead end just after the target was free).
    walk_delay (>= v3): a standing hero given a walking order starts only after this delay (s).
    t_shift (>= v4): monsters t_shift seconds ahead (robustness scenarios).
    clear_cap (>= v4): the gap to the monsters (edge of the deadly radius) is measured up to clear_cap.
    s_* (lanes, slides.py): entry, exit, angle, step per period, free angle, box; a hero taken by a
    lane goes straight to its exit whatever the orders: the simulation therefore goes on after
    the horizon (without orders) while it is in a lane, to see the monsters of the whole way.
    pm_* (C + 1, number of portals): the ends of the portals at each contact check (portals.PortalMovers: an end carried
    by a patrolling monster moves); a single row: the ends stand still (p_ax...).
    lava, lava_p: the ground that burns in waves (lava.py), see _burning; lava_i, lava_ok: the places and moments from where the
    goal can still be reached (lava.reach_table): elsewhere the hero is taken for dead (it will be)."""
    P, H = plans.shape
    death = np.full(P, H + 1, dtype=np.int64)
    won = np.full(P, H + 1, dtype=np.int64)
    best_out = np.empty(P)
    best2_out = np.full(P, math.inf)
    clear_out = np.full(P, clear_cap)
    dev_out = np.zeros(P)
    mate_out = np.full(P, math.inf)
    end_out = np.full(P, math.inf)
    slid_out = np.zeros(P, dtype=np.bool_)
    off_out = np.zeros(P, dtype=np.int8)
    near_out = np.zeros(P)
    executed = np.empty((P, H), dtype=np.int64)
    nmates = mates.shape[0]
    t_begin = hero[11]
    d_begin = _dist_to_end(hero[0], hero[1], dist, gox, goy, cell)      # (pace: progress is counted from here)
    if not math.isfinite(d_begin):
        pace_step = -1.0
    ex0, ey0, ex1, ey1 = end_region[0], end_region[1], end_region[2], end_region[3]
    ns = s_ang.shape[0]
    nbe = s_ent.shape[0]          # squares of the entries (x1, y1, x2, y2, lane): slides.ent_boxes
    nbx = s_ext.shape[0]
    extra = MAX_FORCED_STEPS if ns > 0 else 0
    lava_on = lava.shape[0] > 1
    for p in prange(P):                     # independent plans: in parallel on the cores
        x, y, facing, rem, cur = hero[0], hero[1], hero[2], hero[3], hero[4]
        sliding = hero[5] > 0.5
        walk = hero[6]
        smove, mt, inert, wspeed = hero[7], hero[8], hero[9], hero[10]
        t, next_check, cx, cy = hero[11], hero[12], hero[13], hero[14]
        best = hero[15]
        fly, speed_z, last_z, old_dz, zpair = hero[16], hero[17], hero[18], hero[19], int(hero[20])
        wwait = hero[21]
        wturn = 1.0                 # s since the walking order in force (the ramp of the facing's turn)
        keep_on = True              # the last order is a direction, not STOP: it goes on when the hero leaves the ice
        freeze = hero[22]          # revival in co-op: MEC keeps the hero in place 1.4 s (it can turn)
        invul = hero[23]            # ... and the monsters do not kill it for 2 s (freeze + 0.6 s)
        # portals (portals.portal_table): touched, an end carries the hero to the other one (MEC PortalMob.activate), frozen
        # p_frz s, then not again for 0.5 s. A hero that starts the plan on an end has just landed there: MEC touches it again
        # once its cooldown is over (ContactCheck: a contact with a monster is repeated every second; a teleport clears that
        # memory, the landing is touched at once during the cooldown, then again 1 s later). It has some 0.45 s left to step
        # off (the pilot sees the landing 0.1 to 0.2 s late, of a 0.5 to 1 s freeze + 0.5 s cooldown). Ignored for good
        # until it left (before 2026-11-19), the plans stood on the landing and the game sent the hero back (Slide Chaos
        # level 3: back to a row of triggers by deadly ground, 9 to 13 deaths a game).
        pcool = hero[26]            # cooldown of the portal just taken (no portal takes the hero before its end)
        sw_until = t + hero[27]     # backward ice just turned the hero: half-turn-back orders ignored until then
        pfree = pad_free.copy()     # each jump pad touches again only 1 s after its last contact (MEC CONTACT_REPEAT_CHECKS)
        # a region of the map's script that teleports (triggers.portal_rows, p_frz < 0): -p_frz s after the hero entered it, which
        # goes on meanwhile; pend_t: what is left of it
        pend_t, pend_x, pend_y = hero[28], hero[29], hero[30]
        p_skip = -1
        c_q = -1                    # portal whose monster was last touched (MEC repeats a contact after 1 s), and when
        c_t = -1e9
        for q in range(p_ax.shape[0]):
            if p_frz[q] < 0.0:
                continue
            if (math.hypot(x - pm_ax[0, q], y - pm_ay[0, q]) < p_r[q] + 5.0
                    or (p_one[q] < 0.5 and math.hypot(x - pm_bx[0, q], y - pm_by[0, q]) < p_r[q] + 5.0)):
                pcool = max(pcool, PORTAL_START_GRACE + freeze)     # (frozen there first: freeze, then the grace)
        ss = int(hero[24])          # lane carrying the hero (-1: none)
        # step at which the hero entered the lane it is in: a death in a lane is counted from there (nothing can be done
        # once in it; counted at its end, after the horizon, the death looked the latest of all and a plan with no way out
        # took the lane: The Slide Garden level 2, lane 4 lands in the disc of a monster still alive)
        lane_k = 0
        align = hero[25] > 0.5      # lane with a free angle: the hero aligns first
        # the entries the hero is inside (bit s: lane s): a lane takes the hero when it ENTERS the entry (a region of the
        # engine: an "enter" event), not while it stays in it (Northrend Slide level 4: lane 4 releases the hero inside the
        # entry of lane 5, which goes back; taken by it at once, lane 4 was a trap and the AI went round in circles)
        s_in = 0
        for b in range(nbe):
            if s_ent[b, 0] <= x <= s_ent[b, 2] and s_ent[b, 1] <= y <= s_ent[b, 3] and s_ent[b, 4] < 62:
                s_in |= 1 << int(s_ent[b, 4])
        a = 0                       # (undefined after the horizon: only the end of a lane)
        ang = 0.0
        do_order = True
        cur_dist = dist
        cur_dir = path_dir
        phase2 = False
        survive = has_next and end2[0] > end2[2]      # (set_goal(..., SURVIVE): an empty box after the finish)
        best2 = math.inf
        clear = clear_cap
        alive = True
        ci = 0                      # number of the next contact check (index in the monster table)
        near_mate = math.inf
        dev = 0.0
        ndev = 0
        back = 0.0
        prev_dd = d_begin
        near_n = 0                  # controls of the plan (sliding) made within the wide margin of deadly ground
        n_checks = 0
        off = 0                     # the plan ends where the distance field has no value (1: a wall of the course; 2: an island)
        slid = False                # did the plan slide at some point (it left the ground where one walks)
        sum_dd = 0.0                # mean distance to the goal over the steps of the plan (arriving early counts)
        n_dd = 0
        for k in range(H + extra):
            if k >= H:
                if ss < 0 or not alive:         # after the horizon: only the end of a lane
                    break
            else:
                a = plans[p, k]
                # (on ice that slides backwards, slideSpeed < 0: The Slide Garden level 1, the hero goes the way opposite
                # to its facing: a plan that follows the path faces away from it)
                back = nd // 2 if (sliding and smove < 0.0) else 0
                if a == -1:
                    a = (_follow_dir(x, y, cur_dir, gox, goy, cell, nd) + back) % nd
                elif a >= REL:
                    a = (_follow_dir(x, y, cur_dir, gox, goy, cell, nd) + a - REL + back) % nd
                executed[p, k] = a
            if not alive:
                continue
            if k < H:
                # ordre (un clic)
                ang = a * 360.0 / nd
                keep_on = a != nd
                if a == nd:
                    # STOP: a walking hero stops where it is (the next order pays the start delay again); on ice
                    # nothing can stop a hero, but it will stand where it leaves it
                    if not sliding:
                        walk = math.nan
                elif sliding:
                    do_order = True
                    if ss >= 0:                 # in a lane: clicks ignored, unless the lane has a free angle
                        if s_cta[ss] > 0.0 and not align:
                            rl = (ang % 360.0) - s_ang[ss]
                            if rl < -180.0:
                                rl += 360.0
                            if rl > 180.0:
                                rl -= 360.0
                            if abs(rl) > s_cta[ss]:
                                ang = s_ang[ss] + (s_cta[ss] if rl > 0.0 else -s_cta[ss])
                        else:
                            do_order = False
                    if do_order and mt > 0:
                        r = (ang % 360.0) - (facing % 360.0)
                        if r < -180.0:
                            r += 360.0
                        if r > 180.0:
                            r -= 360.0
                        if not (t < sw_until and abs(r) >= SWITCH_HALF_TURN):
                            if r > MAX_ORDER_TURN:          # (physics.MAX_ORDER_TURN: a half turn is never asked)
                                r = MAX_ORDER_TURN
                            elif r < -MAX_ORDER_TURN:
                                r = -MAX_ORDER_TURN
                            rem = 0.0 if abs(r) < 0.01 else r
                else:
                    if walk_rate > 0.0:
                        # (measured in the game, -probe walk, 2026-11-16: the hero stops at once, turns, and goes on at full speed
                        # along the order after |order - facing| / walk_rate; the same standing or walking)
                        ref = facing if math.isnan(walk) else walk
                        dr = (ang - ref) % 360.0
                        if dr > 180.0:
                            dr = 360.0 - dr
                        if math.isnan(walk) or dr > 0.5:
                            wwait = walk_delay + max(dr - walk_free, 0.0) / walk_rate
                            wturn = 0.0
                    elif math.isnan(walk):
                        wwait = walk_delay          # standing hero: it starts only after this delay
                    walk = ang
            for _ in range(decision_ticks):
                t += SLIDE_PERIOD
                z_now = 0.0
                if use_relief and sliding:
                    z_now = z_at(x, y, zgrid, zox, zoy)          # ground before the step
                # turning (not in the air)
                abs_cap = min(abs(rem), abs(mt))
                if (sliding and rem != 0.0 and abs_cap > 0.05 and (fly < 1.0 or turn_air)
                        and not (ss >= 0 and s_cta[ss] <= 0.0)):
                    ine = inert if inert > 0 else 1.0
                    sens = 1.0 if rem * mt > 0 else -1.0
                    max_sq = mt * mt
                    max_change = max_sq / (2.0 * ACC * ine)
                    bc = max_sq / (2.0 * BRK * ine)
                    brake_turn = -bc / 2.0 + math.sqrt(bc * bc / 4.0 + 2.0 * bc * abs(rem))
                    aimed = sens * min(abs(mt), brake_turn)
                    diff = aimed - cur
                    if abs(diff) <= max_change:
                        new = aimed
                    else:
                        new = cur + (max_change if diff > 0 else -max_change)
                    if sens > 0:
                        step = min(new, abs_cap)
                    else:
                        step = max(new, -abs_cap)
                    cur = step
                    r2 = rem - step
                    rem = 0.0 if abs(r2) < 0.01 else r2
                    facing = (facing + step) % 360.0
                # deplacement
                walking = (not sliding) and not math.isnan(walk)
                if walking and walk_rate > 0.0:
                    # the hero goes along the order, its FACING follows more slowly (-probe walk, 2026-11-16: 330 deg/s at
                    # most after a ramp of 0.08 s, slower near the end: a U-turn takes it more than 0.5 s); a hero that
                    # reaches the ice meanwhile slides the way it faces, not the way it was told (level 0 of Impossible
                    # Slide: two AIs dead at the same place 0.1 s after an order to turn)
                    dr = (walk - facing) % 360.0
                    if dr > 180.0:
                        dr -= 360.0
                    tr = min(WALK_FACE_RATE * min(1.0, wturn / WALK_FACE_RAMP), WALK_FACE_K * abs(dr)) * SLIDE_PERIOD
                    wturn += SLIDE_PERIOD
                    if abs(dr) <= tr or abs(dr) < 0.3:
                        facing = walk
                    else:
                        facing = (facing + (tr if dr > 0.0 else -tr)) % 360.0
                    rad = math.radians(walk)
                else:
                    if walking:
                        facing = walk
                    rad = math.radians(facing)
                d = smove if sliding else (wspeed * SLIDE_PERIOD if walking else 0.0)
                if walking and wwait > 0.0:
                    wwait -= SLIDE_PERIOD
                    d = 0.0
                if freeze > 0.0:
                    freeze -= SLIDE_PERIOD
                    # (the freeze of a revival holds a SLIDING hero only: on foot it walks 0.2 to 0.5 s after the revival,
                    # the commands' delay; logs of 2026-11-16, 30 revivals on foot. The planner froze it 1.4 s on foot too)
                    if sliding or not FREEZE_ON_FOOT_FIX:
                        d = 0.0
                if invul > 0.0:
                    invul -= SLIDE_PERIOD
                if pcool > 0.0:
                    pcool -= SLIDE_PERIOD
                x += d * math.cos(rad)
                y += d * math.sin(rad)
                if pend_t > 0.0:
                    pend_t -= SLIDE_PERIOD
                    if pend_t <= 0.0:
                        x, y = pend_x, pend_y
                        cx, cy = x, y
                if ns > 0 and not sliding and d > 0.0:
                    # walking into an entry: not taken (StaticSlide.takeHero wants a sliding hero), nor later (no new event)
                    new_in = 0
                    for b in range(nbe):
                        if s_ent[b, 0] <= x <= s_ent[b, 2] and s_ent[b, 1] <= y <= s_ent[b, 3] and s_ent[b, 4] < 62:
                            new_in |= 1 << int(s_ent[b, 4])
                    s_in = new_in
                if ns > 0 and sliding:
                    new_in = 0
                    for b in range(nbe):
                        if s_ent[b, 0] <= x <= s_ent[b, 2] and s_ent[b, 1] <= y <= s_ent[b, 3] and s_ent[b, 4] < 62:
                            new_in |= 1 << int(s_ent[b, 4])
                    entered = new_in & ~s_in
                    s_in = new_in
                    if ss < 0:
                        for s in range(min(ns, 62)):       # entry of a lane: the hero is taken as it enters it
                            if (entered >> s) & 1:
                                ss = s
                                lane_k = k              # (a death in this lane was decided here)
                                smove = s_mv[s]
                                if s_cta[s] > 0.0:
                                    rr = s_ang[s] - (facing % 360.0)
                                    if rr < -180.0:
                                        rr += 360.0
                                    if rr > 180.0:
                                        rr -= 360.0
                                    rem = rr
                                    align = True
                                else:
                                    rem = 0.0
                                    cur = 0.0
                                    facing = s_ang[s]
                                    align = False
                                break
                    else:
                        if align:
                            ra = s_ang[ss] - (facing % 360.0)
                            if ra < -180.0:
                                ra += 360.0
                            if ra > 180.0:
                                ra -= 360.0
                            if rem == 0.0 or abs(ra) <= 0.5:
                                align = False
                        if not (s_box[ss, 0] <= x <= s_box[ss, 2] and s_box[ss, 1] <= y <= s_box[ss, 3]):
                            alive = False                  # left the lane by its side
                            death[p] = min(lane_k if ss >= 0 else k, H)
                            break
                        out_now = False
                        for b in range(nbx):
                            if int(s_ext[b, 4]) == ss and s_ext[b, 0] <= x <= s_ext[b, 2] and s_ext[b, 1] <= y <= s_ext[b, 3]:
                                out_now = True
                                break
                        if out_now:
                            ss = -1                        # exit: the ground is read again at the next check
                            align = False
                if use_relief and sliding:
                    zpair += 1
                    if zpair >= 2:
                        zpair = 0
                        fly, speed_z, last_z, old_dz = gravity_pair(z_now, fly, speed_z, last_z, old_dz, zg)
                # checks every 20 ms
                if t >= next_check:
                    next_check += CHECK_PERIOD
                    if fly < 1.0 and ss < 0:            # in the air or in a lane: no check of the ground
                        # on foot: ground seen with a wider margin (uncertain start)
                        code = _code_at(x, y, codes if sliding else wcodes, cw, ch, pad, ox, oy, res)
                        if lava_on and code != CODE_KILL:
                            e = lava_p[8]
                            if _burning(x, y, t, lava, lava_p) or (e > 0.0 and (
                                    _burning(x - e, y, t, lava, lava_p) or _burning(x + e, y, t, lava, lava_p)
                                    or _burning(x, y - e, t, lava, lava_p) or _burning(x, y + e, t, lava, lava_p))):
                                code = CODE_KILL
                            elif lava_ok.shape[1] > 1:
                                lj = int(math.floor((y - lava_p[10]) / 64.0))
                                li = int(math.floor((x - lava_p[9]) / 64.0))
                                if 0 <= lj < lava_i.shape[0] and 0 <= li < lava_i.shape[1] and lava_i[lj, li] >= 0:
                                    lq = int(math.floor((t - lava_p[2]) / lava_p[11])) % lava_ok.shape[0]
                                    if lava_ok[lq, lava_i[lj, li]] == 0:
                                        code = CODE_KILL
                        if sliding:
                            n_checks += 1
                            if _code_at(x, y, wide_codes, cw, ch, pad, ox, oy, res) == CODE_KILL:
                                near_n += 1
                        if code == CODE_KILL:
                            alive = False
                            death[p] = min(lane_k if ss >= 0 else k, H)
                            break
                        if kind_t[code] == KIND_SLIDE:
                            # (MEC escaper.reverse: onto or off ice sliding backwards, half a turn at once)
                            if (sliding and smove < 0.0) != (move_t[code] < 0.0):
                                facing = (facing + 180.0) % 360.0
                                sw_until = t + SWITCH_HOLD
                            smove = move_t[code]
                            mt = turn_t[code]
                            inert = inertia_t[code]
                            if not sliding:
                                sliding = True
                                rem = 0.0
                                cur = 0.0
                                if use_relief:
                                    last_z = z_at(x, y, zgrid, zox, zoy) + fly
                        else:
                            if sliding:
                                walk = math.nan
                                if smove < 0.0:
                                    facing = (facing + 180.0) % 360.0
                                elif keep_on and abs(rem) <= KEEP_ON_ANGLE:
                                    # (the script of the map gives the hero its order again: it walks on)
                                    walk = (facing + rem) % 360.0
                                    wwait = walk_delay
                                    if walk_rate > 0.0:
                                        wwait = walk_delay + max(abs(rem) - walk_free, 0.0) / walk_rate
                                        wturn = 0.0
                                sliding = False
                                rem = 0.0
                                cur = 0.0
                            wspeed = walk_t[code]
                    # contact: does the way since the last check pass near a monster?
                    sx = x - cx
                    sy = y - cy
                    l2 = sx * sx + sy * sy
                    # jump pads (portals.jump_pads): touched, oldDiffZ = their strength; the next gravity_pair takes off
                    if fly < CONTACT_HEIGHT:
                        # (pad_x, pad_y: one row per contact check, a pad of a turning ring moving with it; one row when
                        # none moves)
                        pq = min(ci, pad_x.shape[0] - 1)
                        for q in range(pad_x.shape[1]):
                            rq = 0.0
                            if l2 > 0:
                                rq = ((pad_x[pq, q] - cx) * sx + (pad_y[pq, q] - cy) * sy) / l2
                                if rq < 0.0:
                                    rq = 0.0
                                elif rq > 1.0:
                                    rq = 1.0
                            qx = cx + rq * sx - pad_x[pq, q]
                            qy = cy + rq * sy - pad_y[pq, q]
                            if qx * qx + qy * qy <= pad_r[q] * pad_r[q] and t >= pfree[q]:
                                pfree[q] = t + PAD_REPEAT
                                if pad_j[q] > old_dz:
                                    old_dz = pad_j[q]
                    hit = False
                    e0 = m_start[ci]
                    e1 = m_start[ci + 1]
                    f0 = l_start[ci]
                    f1 = l_start[ci + 1]
                    ci += 1
                    if invul > 0.0:
                        e1 = e0                         # safe from the monsters
                        f1 = f0
                    elif fly >= CONTACT_HEIGHT:
                        f1 = f0                         # too high for the monsters on the ground
                    for e in range(e0, e1):
                        # MEC (TAILLE_UNITE): a contact only within 100 of height; a flying monster (m_z: its flight
                        # height, Troll Slide's batriders) touches only a hero in the air
                        if abs(fly - m_z[e]) >= CONTACT_HEIGHT:
                            continue
                        px = m_x[e]
                        py = m_y[e]
                        rr = 0.0
                        if l2 > 0:
                            rr = ((px - cx) * sx + (py - cy) * sy) / l2
                            rr = min(max(rr, 0.0), 1.0)
                        qx = cx + rr * sx - px
                        qy = cy + rr * sy - py
                        q2 = qx * qx + qy * qy
                        if q2 <= m_r[e] * m_r[e]:
                            hit = True
                            break
                        if clear_cap > 0.0 and q2 < (m_r[e] + clear_cap) ** 2:
                            c = math.sqrt(q2) - m_r[e]
                            if c < clear:
                                clear = c
                    if not hit:
                        for e in range(f0, f1):
                            px = l_x[e]
                            py = l_y[e]
                            rr = 0.0
                            if l2 > 0:
                                rr = ((px - cx) * sx + (py - cy) * sy) / l2
                                rr = min(max(rr, 0.0), 1.0)
                            qx = cx + rr * sx - px
                            qy = cy + rr * sy - py
                            if qx * qx + qy * qy <= l_r[e] * l_r[e]:
                                hit = True
                                break
                    if nmates > 0 and near_mate == math.inf and t - t_begin >= mate_time:
                        for e in range(nmates):
                            qx = mates[e, 0] + mates[e, 2] * (t - t_begin) - x
                            qy = mates[e, 1] + mates[e, 3] * (t - t_begin) - y
                            q2 = qx * qx + qy * qy
                            if q2 < near_mate:
                                near_mate = q2
                    if hit and phase2 and survive:
                        hit = False        # (after the finish: the old level's monsters go with it, only the ground counts)
                    if hit:
                        alive = False
                        death[p] = min(lane_k if ss >= 0 else k, H)
                        break
                    if phase2 and survive and k >= won[p] + SURVIVE_STEPS:
                        alive = False      # (alive long enough after the finish to stop or turn: arrived)
                        break
                    if not phase2 and ex0 <= x <= ex1 and ey0 <= y <= ey1:
                        won[p] = min(k, H)
                        if has_next:           # goes on towards the next goal
                            phase2 = True
                            cur_dist = dist2
                            cur_dir = path_dir2
                        else:
                            alive = False      # arrive : on arrete la simulation
                            break
                    pr = min(ci, pm_ax.shape[0] - 1)       # (row of the portal ends at this check)
                    if p_skip >= 0 and (math.hypot(x - pm_ax[pr, p_skip], y - pm_ay[pr, p_skip]) > p_r[p_skip] + 20.0
                                        and math.hypot(x - pm_bx[pr, p_skip], y - pm_by[pr, p_skip]) > p_r[p_skip] + 20.0):
                        p_skip = -1
                    if fly < CONTACT_HEIGHT and p_ax.shape[0] > 0:
                        # MEC ContactCheck: a contact with a monster is acted on, then not again for 1 s while it lasts.
                        # A trigger touched during the cooldown of the portal just taken is spent: it takes the hero only
                        # 1 s later (Alpha Slide level 3, islands 265 units apart, 0.5 s freeze + 0.5 s cooldown: the AIs
                        # walked through the trigger onto the deadly strip behind it, and were taken 1 s later, doomed)
                        back_hit = False
                        for q in range(p_ax.shape[0]):
                            if q == p_skip or (q == c_q and t - c_t < 1.0) or t < p_off[q]:
                                continue                # (p_off: a block of a switch that is on, off until then)
                            moved = False
                            for end in range(2):
                                if end == 1 and p_one[q] > 0.5:
                                    break
                                pex = pm_ax[pr, q] if end == 0 else pm_bx[pr, q]
                                pey = pm_ay[pr, q] if end == 0 else pm_by[pr, q]
                                rq = 0.0
                                if l2 > 0:
                                    rq = ((pex - cx) * sx + (pey - cy) * sy) / l2
                                    rq = min(max(rq, 0.0), 1.0)
                                qx = cx + rq * sx - pex
                                qy = cy + rq * sy - pey
                                if qx * qx + qy * qy <= p_r[q] * p_r[q]:
                                    if p_frz[q] < 0.0:              # (a region of the script: no cooldown)
                                        if pend_t <= 0.0:
                                            pend_t = -p_frz[q]
                                            pend_x, pend_y = pm_bx[pr, q], pm_by[pr, q]
                                        break
                                    c_q = q
                                    c_t = t
                                    if pcool > 0.0:
                                        moved = True            # (spent: no teleport)
                                        break
                                    if p_one[q] > 1.5:
                                        back_hit = True         # (a portal that sends back: as bad as a death)
                                        moved = True
                                        break
                                    c_q = -1                    # (a teleport clears the memory of the contacts)
                                    x = pm_bx[pr, q] if end == 0 else pm_ax[pr, q]
                                    y = pm_by[pr, q] if end == 0 else pm_ay[pr, q]
                                    if p_frz[q] > freeze:
                                        freeze = p_frz[q]
                                    pcool = p_frz[q] + 0.5
                                    p_skip = q
                                    moved = True
                                    break
                            if moved:
                                break
                        if back_hit:
                            alive = False
                            death[p] = min(lane_k if ss >= 0 else k, H)
                            break
                    cx = x
                    cy = y
            if ss >= 0:
                continue                    # in a lane: the progress is measured at its exit
            if phase2 and alive:
                dd = _dist_to_end(x, y, dist2, gox, goy, cell)
                if math.isfinite(dd) and dd < best2:
                    best2 = dd
                continue
            if death[p] <= H or won[p] <= H:
                # end of step: distance (only for a plan that arrived; a dead one no longer counts)
                if won[p] <= H:
                    dd = _dist_to_end(x, y, dist, gox, goy, cell)
                    if math.isfinite(dd) and (dd < best - 1.0 or not math.isfinite(best)):
                        best = dd
                continue
            if sliding:
                slid = True
            dd = _dist_to_end(x, y, dist, gox, goy, cell)
            off = 0 if math.isfinite(dd) else 1
            if math.isfinite(dd):
                sum_dd += dd
                n_dd += 1
            if pace_step >= 0.0 and math.isfinite(dd) and k < H:
                dev += abs((d_begin - dd) - pace_step * (k + 1))
                ndev += 1
                if dd < prev_dd:            # (prev_dd: the nearest to the goal the plan has been)
                    prev_dd = dd
                elif dd - prev_dd > back:   # how far back from there: a paced hero weaves, it does not turn back
                    back = dd - prev_dd
            if math.isfinite(dd) and (dd < best - 1.0 or not math.isfinite(best)):
                best = dd
        if off and alive and ss < 0 and won[p] > H:
            off = _no_way(x, y, dist, gox, goy, cell, ground, cw, ch, pad, ox, oy, res)
        if use_relief and alive and sliding and fly >= 1.0 and ss < 0 and freeze <= 0.0 and not phase2 and death[p] > H and won[p] > H:
            # The plan ends in the air: the flight goes on straight ahead to its landing. A jump may last 5 s, three times the
            # horizon, and there is no distance over the void: the AI flew without knowing where it would come down, and where
            # one can turn in the air (Doodad Slide) it turned back in the middle of the jump, again and again (2026-12-23)
            rad = math.radians(facing + (rem if turn_air else 0.0))
            ux, uy = smove * math.cos(rad), smove * math.sin(rad)
            n_air = 0
            for _ in range(LAND_PAIRS):
                n_air += 1
                x += ux
                y += uy
                z_now = z_at(x, y, zgrid, zox, zoy)
                x += ux
                y += uy
                fly, speed_z, last_z, old_dz = gravity_pair(z_now, fly, speed_z, last_z, old_dz, zg)
                if fly < 1.0:
                    break
            if fly < 1.0:
                # (room before and behind the landing, more of it the longer the flight: judged at the landing alone, the AI turned
                # towards the corner nearest to the goal and came down 40 to 60 units short of it, Doodad Slide level 4)
                room = min(LAND_ROOM + LAND_DRIFT * n_air * 2.0 * abs(smove), LAND_ROOM_MAX) / max(abs(smove), 1e-9)
                if _code_at(x, y, codes, cw, ch, pad, ox, oy, res) == CODE_KILL:
                    death[p] = H
                else:
                    dd = _dist_to_end(x, y, dist, gox, goy, cell)
                    if (_code_at(x - room * ux, y - room * uy, codes, cw, ch, pad, ox, oy, res) == CODE_KILL
                            or _code_at(x + room * ux, y + room * uy, codes, cw, ch, pad, ox, oy, res) == CODE_KILL):
                        dd += LAND_TIGHT        # (refused, a narrow strip was never jumped to: slideme12 level 3)
                    off = 0 if math.isfinite(dd) else _no_way(x, y, dist, gox, goy, cell, ground, cw, ch, pad, ox, oy, res)
                    if math.isfinite(dd) and (dd < best - 1.0 or not math.isfinite(best)):
                        best = dd
        best_out[p] = best
        best2_out[p] = best2
        clear_out[p] = clear
        if ndev > 0:
            dev_out[p] = dev / ndev + PACE_BACK * max(back - PACE_BACK_FREE, 0.0)
        mate_out[p] = math.sqrt(near_mate)
        if n_dd > 0:
            end_out[p] = sum_dd / n_dd
        slid_out[p] = slid
        off_out[p] = off
        if n_checks > 0:
            near_out[p] = near_n / n_checks
    return death, won, best_out, best2_out, clear_out, executed, dev_out, mate_out, end_out, slid_out, off_out, near_out


# One core (the pilot: in the game, several cores fought for the processor with Warcraft and each
# decision waited for the slowest, 49 ms instead of 11); several cores (bench, on request).
_simulate = njit(cache=True, nogil=True)(_simulate_py)
_simulate_par = njit(nogil=True, parallel=True)(_simulate_py)


class FastPlanner(Planner):
    BATCH_SIMS = False
    WALK_NARROW = 24.0       # on foot: margin tried when the wide one (walk_margin) leaves no way forward
    ARRIVE_EARLY = 3.0       # on foot, cost of each step (0.09 s) before the goal is reached
    WALK_LAST, WALK_ARRIVES = 64.0, 1e4     # ... this close to the goal, no margin at all, for a plan that arrives (its score)
    WALK_STUCK = 60.0        # ... that is, when its best plan scores less than this (standing scores about 20)
    WALK_GAIN = 60.0         # ... and taken if its best plan beats the wide margin's by this much
    WALK_GAIN_MIN = 8.0      # ... (or by half of what is left to the goal, at least this)
    # A change of goal (rescue, next leg) keeps the plan in progress as a candidate: it was keeping the hero alive. Forgotten (until
    # 2026-12-22), it left the hero with no plan that survives: 5 of the 14 AI deaths within 3 s of a teammate's death (Impossible
    # Slide, games of 2026-12-04) came right after a change of goal, 1 of the 39 others. Bench, the same decision taken twice at 522
    # changes of goal on ice: with the plan kept, 39 times a plan survives (or survives the margins) where none did, 5 times the reverse.
    KEEP_PLAN_ON_GOAL = True
    NO_WAY = -5e5            # score of a plan that survives where the goal cannot be reached from (above -1e6: "alive")
    LOST = 2e5               # cost of a plan that ends on an island the goal cannot be reached from, while it can be from here
    STOP_LIMIT = 30         # steps (0.09 s) of waiting in a row before the STOP action is forbidden for a while
    STOP_BLOCK = 14          # steps of forced moves (which stay within FORCED_NET steps of where the hero is)
    FORCED_NET = 3.0
    NEAR_MARGIN = 48.0       # a sliding plan is charged near_weight x (share of its time within this distance of deadly ground)
    LAUNCH = True            # the departure from a platform is searched among path-relative plans (False: the full random search)
    OFF_FIELD_PENALTY = 400.0   # a walking hero's plan that ends in a wall of the course (a bush's halo) is not the way
    SEQ_WAIT_MAX = 40        # decisions standing in a row (3.6 s) after which the full search is used for SEQ_FREE_STEPS decisions
    SEQ_FREE_STEPS = 25
    SEQ_ICE_MARGIN = 40.0    # the ground where it stops keeps this far from the ice (and from the deadly ground)
    SEQ_ARRIVED = 40.0       # the best plan that stays on the platform gains less than this on standing: the hero is where it leaves from
    IMPATIENT_AFTER = 0      # steps of standing (STOP) in a row before arriving early counts (end_weight): 0 = always (bench: a gate of 8 lost most of the gain)
    GO_THEN_STOP = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20)
    DIR_THEN_STOP = (1, 2, 3, 5)
    """planner.Planner with the compiled simulation. env.movers (optional): straight-line monsters,
    array (k, 7): x0, y0, vx, vy, t0, t1, reach."""

    CROWD_DIST = 120.0       # units: closer than this to another hero costs (soft: never worth dying for)
    CROWD_WEIGHT = 1.0       # progression units per unit of distance below CROWD_DIST
    CROWD_TIME = 1.0         # s: when the distance to the other heroes is judged (they are extrapolated straight)
    PACE_WEIGHT = 2.0        # cost of one unit of mean distance to the hero "at the asked pace" (see `pace`)
    PACE_SMOOTH = 0.5        # a paced plan weaves: its changes of direction cost less

    def __init__(self, level, config=None, chain=False, walk_delay=0.0, clearance_weight=0.0, clearance_cap=0.0,
                 parallel=False, robust_scenarios=None, walk_margin=0.0, walk_stop=False, lattice=False, end_weight=0.0, near_weight=0.0, sequential=False,
                 lattice_cost=0.0, dither=False, n_relative_random=None, walk_rate=0.0, walk_free=0.0, repair=False, value_weight=0.0, **kw):
        """Options of the versions (slide_ai/versions.py).
        chain: next goal after the arrival (set_goal(level, next)); walk_delay: start of the
        walk; robust_scenarios: (shift of the monsters in s, start of the walk in s), the plan is judged on the
        worst; clearance_weight / cap: bonus (progress units per unit of gap) for keeping one's distance;
        walk_margin: wider margin near the deadly ground on foot; walk_stop: a hero on foot may stop;
        lattice: candidate plans relative to the path (weaving, lane changes) instead of random plans."""
        super().__init__(level, config, **kw)
        if n_relative_random is not None:       # (number of path-relative plans drawn at random at each decision)
            self.N_RELATIVE_RANDOM = int(n_relative_random)
        # walk: delay of an order = walk_delay (scenario) + max(0, angle to the facing - walk_free) / walk_rate; walk_rate 0: the
        # older model (walk_delay from standing only, none on a turn)
        self.walk_rate, self.walk_free = float(walk_rate), float(walk_free)
        self.repair = bool(repair)      # repair search when the usual plans do not advance (see _repair_plans)
        self.repairs = 0                # (rounds of repair made: bench)
        self.value_weight = float(value_weight)     # > 0: the end of the best plans is judged (see _terminal_value)
        self.value_calls = 0
        self.lattice = bool(lattice)
        # dither: when the usual plans are stuck, plans that alternate two neighbouring directions, one command per step:
        # the hero's heading settles between the two (it turns up to 31 degrees in a step of 0.09 s, the directions are
        # 22.5 apart), which gives headings in between: 1/4, 1/2 or 3/4 of the way. Threading a gap of 35 units
        # (Murloc Slide v6.0 level 8) needs a heading to a few degrees, from 300 units away.
        self.dither = bool(dither)
        self.end_weight = float(end_weight)
        self.near_weight = float(near_weight)
        self._dither_plans = self._make_dither() if self.dither else None
        # (a path-relative plan must beat the usual ones by this much, in progression units; 0: no handicap)
        self.lattice_cost = float(lattice_cost)
        self.used_relative = False  # the plan chosen at the last decision is a path-relative one
        self.mates = None           # (k, 4) x, y, vx, vy of the other heroes (pilot): kept at a distance, softly
        self.this_side = False      # True: the plans that end where the goal cannot be reached from are the worst (one-way passage)
        self.pace = None            # None: go as fast as is safe; else path units of progress wanted over the horizon
        self._lattice_plans = self._make_lattice() if self.lattice else None
        # plans "stop for k steps, then follow the path": a walking hero can wait for a safe moment instead of
        # moving all the time as if it were sliding (back and forth on a platform, deaths in the grass, 2026-11-09)
        self.walk_stop = bool(walk_stop)
        self._stopped, self._stop_block = 0, 0
        self.sequential = bool(sequential)
        self._seq_wait, self._seq_free = 0, 0
        self._last_slid = None
        self._seq_codes = None          # (set while the sequential plans are evaluated: the ice is deadly then)
        self._stop_anchor = None    # where the hero stood when its wait ended (the forced moves stay near it)
        if self.walk_stop:
            nd = self.cfg.n_directions
            rows = []
            for k in (2, 4, 8, 14, 22):
                r = np.full(self.horizon, FOLLOW)
                r[:min(k, self.horizon)] = nd
                rows.append(r)
            go = []                 # "walk the path for k steps, then stand": go to the edge and wait there (walking only)
            for k in self.GO_THEN_STOP:
                r = np.full(self.horizon, nd)
                r[:min(k, self.horizon)] = FOLLOW
                go.append(r)
            self._go_stop_plans = np.array(go, dtype=np.int64)
            # "walk one way for k steps, then stand": the last steps to a point (a meteor, a throw point, the place to wait)
            # in any direction, not only along the path, whose direction is unsettled right at the goal
            dstop = []
            for d in range(nd):
                for k in self.DIR_THEN_STOP:
                    r = np.full(self.horizon, nd)
                    r[:min(k, self.horizon)] = d
                    dstop.append(r)
            self._dir_stop_plans = np.array(dstop, dtype=np.int64)
            # one step aside (path direction +-1 or 2 steps of 22.5 degrees), then follow the path or stand
            side = []
            for o in (-2, -1, 1, 2):
                for j in (2, 4, 6, 9):
                    for tail in (FOLLOW, nd):
                        r = np.full(self.horizon, tail)
                        r[:j] = REL + o % nd
                        side.append(r)
            bp = self.base_plans
            follow_rows = bp[np.all((bp == FOLLOW) | (bp == nd), axis=1)]      # follow the path / stand: no direction of its own
            self._seq_plans = np.concatenate([follow_rows, self._go_stop_plans, np.array(side, dtype=np.int64)])
            self.base_plans = np.concatenate([self.base_plans, np.array(rows, dtype=np.int64)])
            # plans for the moves a waiting hero is forced to make: a step or two, or out and back, then standing
            forced = []
            for d in range(nd):
                for out in (1, 2, 4):
                    for back in (0, out):
                        r = np.full(self.horizon, nd)
                        r[:out] = d
                        r[out:out + back] = (d + nd // 2) % nd
                        forced.append(r)
            self._forced_plans = np.array(forced, dtype=np.int64)
        self.chain = chain
        self.walk_delay = float(walk_delay)
        self.clearance_weight = float(clearance_weight)
        self.clearance_cap = float(clearance_cap)
        self.parallel = parallel           # plans spread over the cores (bench); one core in the game
        self.scenarios = tuple(robust_scenarios) if robust_scenarios is not None else ((0.0, self.walk_delay),)
        self._next = None
        lv = level
        self._lv = lv
        self._pad = PAD
        self._codes = padded_codes(lv)
        self._cw, self._ch = lv.codes.shape[1] + 2 * PAD, lv.codes.shape[0] + 2 * PAD
        self._safe_codes = padded_codes(lv, self.wall_margin) if self.has_margin else None
        # on foot, wider margin near the deadly ground (pass "with margins")
        self._safe_walk_codes = padded_codes(lv, walk_margin) if walk_margin > 0 else None
        self.walk_margin_units = float(walk_margin)
        self._walk_narrow = False
        self._narrow_walk_codes = (padded_codes(lv, self.WALK_NARROW)
                                   if self.has_margin and walk_margin > self.WALK_NARROW and self.walk_rate > 0.0 else None)
        self._wide_codes = padded_codes(lv, self.NEAR_MARGIN)
        self._tables = (lv.code_kind.astype(np.int64), lv.code_slide_move.astype(np.float64),
                        lv.code_max_turn.astype(np.float64), lv.code_inertia.astype(np.float64),
                        lv.code_walk_speed.astype(np.float64))
        self._dist_src = lv.dist
        self._goal_field = lv           # (the level whose field is the goal: lava.goal_table)
        self._dist = np.ascontiguousarray(lv.dist, dtype=np.float64)
        self._path_dir = np.ascontiguousarray(lv.path_dir, dtype=np.float64)
        self._end = np.array(lv.end_region, dtype=np.float64)
        self._no_lin = (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0))
        sl = getattr(lv, "slides", None)         # lanes (slides.py); empty arrays if there are none
        if sl is not None:
            self._slides = (np.ascontiguousarray(sl.ent_boxes), np.ascontiguousarray(sl.ext_boxes), np.ascontiguousarray(sl.ang),
                            np.ascontiguousarray(sl.mv), np.ascontiguousarray(sl.cta), np.ascontiguousarray(sl.box))
        else:
            self._slides = (np.zeros((0, 5)), np.zeros((0, 5)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 4)))
        rl = getattr(lv, "relief", None)
        if rl is not None:
            self._relief = (rl.z, float(rl.ox), float(rl.oy), float(rl.g), bool(rl.turn_in_air), True)
        else:
            self._relief = (np.zeros((2, 2)), 0.0, 0.0, 0.0, False, False)
        # (a level that flies only from its jump pads, on flat ground, keeps the plans of the flat levels: _relative_ok)
        self._jumps_only = rl is not None and not getattr(lv, "has_jumps", True)
        jp = getattr(lv, "jump_pads", None)
        jp = np.zeros((0, 4)) if jp is None or not len(jp) else np.asarray(jp, dtype=np.float64)
        self._pads = (np.ascontiguousarray(jp[:, 0]), np.ascontiguousarray(jp[:, 1]), np.ascontiguousarray(jp[:, 2]),
                      np.ascontiguousarray(jp[:, 3]))
        pt = getattr(lv, "portal_table", None)
        pt = np.zeros((0, 7)) if pt is None or not len(pt) else np.asarray(pt, dtype=np.float64).copy()
        # The portals that send the hero back (level.back_portal_walls: "to the start of the letter" on Penguin Slide
        # level 11) are as bad as a death for the plans (column one-way = 2): taken for a teleport, a plan through them
        # only lost some progress, and with the blocks of a switch on ahead nothing was better; the AI touched the switch
        # and slid on into the row of furbolgs behind it, again and again (2026-11-26)
        self._portals_open = tuple(np.ascontiguousarray(pt[:, k].copy()) for k in range(7))      # (for a goal beyond them: set_goal)
        back = getattr(lv, "back_walls", None)
        if back is not None and len(back) and len(pt):
            for q in range(len(pt)):
                if np.any(np.hypot(back[:, 0] - pt[q, 0], back[:, 1] - pt[q, 1]) < 1.0):
                    pt[q, 4] = 2.0
        self._portals = tuple(np.ascontiguousarray(pt[:, k]) for k in range(7))

        self._pmovers = getattr(lv, "portal_movers", None)      # (ends carried by a patrolling monster)
        # fastest the hero can go on this level (bounds how far a plan can get: _monster_table)
        self._vmax = float(max(float(np.max(lv.code_slide_move)) / SLIDE_PERIOD, float(np.max(lv.code_walk_speed)),
                               float(np.max(sl.speed)) if sl is not None and sl.n else 0.0))
        self._no_mates = np.zeros((0, 4))

    # On ice, circles of a few sizes, turning either way from the hero's heading: waiting for the moment while going round
    # (round the rock in the middle of a ring of monsters until its gap comes, Troll Slide level 7; the turning monsters of
    # Impossible Slide), which the other plans (headings held, zigzags, random pieces) only made by chance
    ORBITS = ((1, 1), (2, 1), (1, 2), (3, 2))     # (directions turned, every so many steps)

    def _orbit_plans(self, env):
        nd = self.cfg.n_directions
        H = self.horizon
        d0 = int(round((env.facing % 360.0) / (360.0 / nd))) % nd     # (orders are facings, on backward ice too)
        rows = []
        k = np.arange(1, H + 1)
        for turn, every in self.ORBITS:
            for side in (1, -1):
                rows.append((d0 + side * turn * (k // every)) % nd)
        return np.array(rows, dtype=np.int64)

    _no_table = (np.zeros((1, 1), dtype=np.int32), np.ones((1, 1), dtype=np.uint8))
    _no_lava = (np.zeros((1, 1), dtype=np.int32), np.zeros(12)) + _no_table

    def _lava_rows(self, env, margin):
        """The fire of the level for the kernel (_burning): lit at env.lava_lit (lava.LavaClock)."""
        f = getattr(self._lv, "lava", None)
        lit = getattr(env, "lava_lit", math.inf)
        if f is None or not math.isfinite(lit):
            return self._no_lava
        o = self._lv.lava_origin
        before, after, table, more = TIGHT, TIGHT, self._no_table, (0.0, 0.0, 1.0)
        if margin > 0.0:
            before, after = margins(f, o, env.x, env.y, env.t - lit)
            got = widest(goal_table(self._lv, self._goal_field), env.x, env.y, env.t - lit)
            if got is not None:                     # (too late: the plans that last the longest)
                table, more = got[1:3], got[3:]
        return (f.dist, np.array([o[0], o[1], lit, f.tick, f.burn, f.burn + f.rest, before, after,
                                  SIDE if margin > 0.0 else 0.0, *more], dtype=np.float64)) + table

    def _pad_free(self, env):
        """Time from which each jump pad touches the hero again (env.pad_free: its last contact + PAD_REPEAT)."""
        n = len(self._pads[2])
        f = getattr(env, "pad_free", None)
        if f is None or len(f) != n:
            return np.full(n, -1e18)
        return np.ascontiguousarray(f, dtype=np.float64)

    def _tables_for(self, env):
        """The terrain tables of the kernel for this hero: those of the level, or, with a slide speed / rotation a command
        of MEC forces on it (env.speed_cmd, env.rotation_cmd: -se, -ss), every ice at that speed / rotation (the sign of a
        backward ice kept). Fullskill Renewal with -se 1, 2026-11-27: the hero slid at 800 on ice of 525 and turned at 1.34
        turns a second instead of 0.95, the plans were for another hero, and the AIs died often."""
        spd = getattr(env, "speed_cmd", None)
        rot = getattr(env, "rotation_cmd", None)
        if spd is None and rot is None:
            return self._tables
        key = (spd, rot)
        cache = self.__dict__.setdefault("_edit_tables", {})
        got = cache.get(key)
        if got is None:
            kind, move, turn, inertia, walk = self._tables
            move, turn = move.copy(), turn.copy()
            ice = kind == KIND_SLIDE
            if spd is not None:
                move[ice] = np.where(move[ice] < 0.0, -1.0, 1.0) * spd * SLIDE_PERIOD
            if rot is not None:
                turn[ice & (turn > 0.0)] = max_turn_per_period(rot)
            got = cache[key] = (kind, move, turn, inertia, walk)
        return got

    def _pad_rows(self, env, n_ticks):
        """(pad_x, pad_y, pad_r, pad_j) for the kernel: positions at each contact check of the horizon when a pad turns with
        a ring (env.pad_track(times) -> {pad index: (len(times), 2)}), else one row, where the map has them."""
        px, py, pr, pj = self._pads
        track = getattr(env, "pad_track", None)
        if track is None or not len(pr):
            return px[None, :], py[None, :], pr, pj
        times = []
        t, nc = float(env.t), float(env.next_check)
        for _ in range(n_ticks):
            t += SLIDE_PERIOD
            if t >= nc:
                nc += CHECK_PERIOD
                times.append(t)
        times.append(t)
        moving = track(times)
        if not moving:
            return px[None, :], py[None, :], pr, pj
        X = np.repeat(px[None, :], len(times), axis=0)
        Y = np.repeat(py[None, :], len(times), axis=0)
        for k, xy in moving.items():
            X[:, k], Y[:, k] = xy[:, 0], xy[:, 1]
        return np.ascontiguousarray(X), np.ascontiguousarray(Y), pr, pj

    def _portal_ends(self, env, portals, n_ticks):
        """The ends of the portals at each contact check of the horizon (the kernel's pm_*): one row when none moves."""
        mv = self._pmovers
        phases = getattr(env, "portal_phase", None)
        if mv is None or not len(mv) or not phases:
            return tuple(np.ascontiguousarray(v[None, :]) for v in portals[:4])
        times = []
        t, nc = float(env.t), float(env.next_check)
        for _ in range(n_ticks):
            t += SLIDE_PERIOD
            if t >= nc:
                nc += CHECK_PERIOD
                times.append(t)
        times.append(t)
        return tuple(np.ascontiguousarray(a) for a in mv.ends(times, *portals[:4], phases=phases))

    # ------------------------------------------------------------------ candidate plans
    def _make_lattice(self):
        """Path-relative plans (what a driver's planner calls a lattice along the lane): the hero leaves the axis of
        the corridor at an angle for a few steps, then comes back parallel to it or crosses to the other side, then
        follows the path. In a corridor swept by monsters, the plans that get through are of that kind (change of
        "lane" between two waves, weaving to arrive later); among directions drawn at random, almost none is."""
        H, rows = self.horizon, []
        for o1 in (-3, -2, -1, 1, 2, 3):
            for k1 in (3, 5):
                for o2, k2 in ((0, 0), (-o1, k1), (-o1, 2 * k1)):
                    r = np.full(H, FOLLOW)
                    r[:k1] = REL + o1 % self.cfg.n_directions
                    if k2:
                        r[k1:k1 + k2] = REL + o2 % self.cfg.n_directions
                    rows.append(r)
        # weaving: +-o every k steps over the whole horizon (slower along the path: 8 % at 22.5 deg, 29 % at 45,
        # 62 % at 67.5, no progress at 90), starting on either side
        for o in (1, 2, 3, 4):
            for k in (2, 4, 6):
                for sign in (1, -1):
                    r = np.full(H, FOLLOW)
                    for j in range(H):
                        r[j] = REL + (sign * o * (1 if (j // k) % 2 == 0 else -1)) % self.cfg.n_directions
                    rows.append(r)
        return np.array(rows, dtype=np.int64)

    N_RELATIVE_RANDOM = 24
    DITHER_PATTERNS = ("0001", "0101", "0111")
    DITHER_HOLDS = (8, 22)
    DITHER_BELOW = 0.35      # tried when the best usual plan advances less than this share of a free run (or dies)

    def _make_dither(self) -> np.ndarray:
        H, nd, rows = self.horizon, self.cfg.n_directions, []
        for d in range(nd):
            for pat in self.DITHER_PATTERNS:
                for hold in self.DITHER_HOLDS:
                    r = np.full(H, FOLLOW)
                    for j in range(min(hold, H)):
                        r[j] = d if pat[j % len(pat)] == "0" else (d + 1) % nd
                    rows.append(r)
        return np.array(rows, dtype=np.int64)

    def _wants_dither(self, env, scores) -> bool:
        if not self.dither or not env.sliding or self.pace is not None:
            return False
        best = float(np.max(scores))
        free_run = self.horizon * self.step_time * env.slide_move / SLIDE_PERIOD
        return (not self.used_margin) or best < self.DITHER_BELOW * free_run

    # Repair search (2026-11-16). Impossible Slide level 7, a corridor swept head-on by rows of 4 monsters every 1.1 s, each row
    # leaving one gap of 150 units, at another height each time: the plans that go forward all died within the 2 s of the
    # horizon (at the second or third row), the only ones that survived turned back and ran with the monsters, and the AIs went
    # back to the entrance of the corridor again and again (62 s to reach the player's body, 1900 units in). The plans that
    # get through are a precise chain (this gap, then that one) that plans drawn at random or following the path almost
    # never hold. When the usual plans do not advance, the plans that die the latest are taken, their directions changed over
    # a few steps just before they die, and tried again; twice. Only then: no cost on an ordinary decision.
    REPAIR_BELOW = 0.35      # tried when the best plan that survives advances less than this share of a free run (or none does)
    REPAIR_KEEP = 8          # plans repaired at each round (those that die the latest)
    REPAIR_MUTANTS = 10      # variants of each
    REPAIR_ROUNDS = 2
    REPAIR_BACK = 7          # the change starts at most this many steps before the death

    def _wants_repair(self, env, scores) -> bool:
        if not env.sliding or self.pace is not None:
            return False
        free_run = self.horizon * self.step_time * env.slide_move / SLIDE_PERIOD
        return float(np.max(scores)) < self.REPAIR_BELOW * free_run

    def _repair_plans(self, scores, executed):
        """Variants of the plans that die the latest (the step of the death is read from the score: -1e7 + step x 1e4)."""
        H, nd, rng = self.horizon, self.cfg.n_directions, self.rng
        dead = np.nonzero((scores < -1e6) & (scores > -5e7))[0]
        if not len(dead):
            return None
        step = np.rint((scores[dead] + 1e7) / 1e4).astype(np.int64)
        order = dead[np.argsort(-step, kind="stable")][:self.REPAIR_KEEP]
        rows = []
        for p in order:
            d = int(np.rint((scores[p] + 1e7) / 1e4))
            if d < 2:
                continue
            base = np.minimum(executed[p], nd - 1)
            for _ in range(self.REPAIR_MUTANTS):
                pivot = int(rng.integers(max(0, d - self.REPAIR_BACK), max(1, d - 1) + 1))
                L = int(rng.integers(2, 6))
                r = base.copy()
                r[pivot:pivot + L] = (base[pivot] + rng.choice((-3, -2, -1, 1, 2, 3))) % nd
                if rng.random() < 0.5:
                    r[pivot + L:] = FOLLOW
                rows.append(r)
        return np.array(rows, dtype=np.int64) if rows else None

    # Value of the end of a plan (2026-11-16). A plan is judged on its 2 s: one that ends in a dead end is worth as much as one
    # that ends in the open, and the hero finds out one second later, when no plan survives any more ("trapped": 17 of the 25
    # AI deaths of the last game). The best plans (the best of each first action, and the best overall) are prolonged by a few
    # simple continuations of VALUE_STEPS steps (follow the path, 45 and 90 degrees on either side of it, back), simulated like
    # the plans; the share of them that die is charged value_weight units of progress. The choice is then made among the plans
    # so judged.
    VALUE_STEPS = 11         # 1 s after the horizon
    VALUE_TOP = 6            # best plans overall, and best plan of each of the VALUE_TOP best first actions
    VALUE_CONT = (FOLLOW, REL + 2, REL + 14, REL + 4, REL + 12, REL + 8)

    def _terminal_value(self, env, scores, executed):
        alive = np.nonzero(scores > -1e6)[0]
        if len(alive) < 2:
            return scores
        H, E = executed.shape[1], self.VALUE_STEPS
        order = alive[np.argsort(-scores[alive], kind="stable")]
        chosen = list(order[:self.VALUE_TOP])
        seen = set(int(executed[p, 0]) for p in chosen)
        firsts = 0
        for p in order:                              # the best plan of the other first actions
            a = int(executed[p, 0])
            if a not in seen:
                seen.add(a)
                chosen.append(p)
                firsts += 1
                if firsts >= self.VALUE_TOP:
                    break
        chosen = np.array(chosen, dtype=np.int64)
        C = len(self.VALUE_CONT)
        ext = np.empty((len(chosen) * C, H + E), dtype=np.int64)
        for i, p in enumerate(chosen):
            ext[i * C:(i + 1) * C, :H] = executed[p]
            for c, code in enumerate(self.VALUE_CONT):
                ext[i * C + c, H:] = code
        ok = self._run(env, None, ext, self.margin if self.used_margin else 0.0, warm=False, raw=True)
        frac = ok.reshape(len(chosen), C).mean(axis=1)
        out = np.where(scores > -1e6, scores - 1e5, scores)        # (the plans not judged: only if none of the judged is left)
        out[chosen] = scores[chosen] - self.value_weight * (1.0 - frac)
        self.value_calls += 1
        return out

    def _relative_plans(self) -> np.ndarray:
        """The path-relative plans: the lattice, and random sequences within +-90 degrees of the path."""
        H, nd, rng = self.horizon, self.cfg.n_directions, self.rng
        rnd = np.full((self.N_RELATIVE_RANDOM, H), FOLLOW)
        for i in range(self.N_RELATIVE_RANDOM):
            pos = 0
            for seg in range(rng.integers(2, 6)):
                L = rng.integers(2, 7)
                rnd[i, pos:pos + L] = REL + rng.integers(-4, 5) % nd
                pos += L
                if pos >= H:
                    break
        return np.concatenate([self._lattice_plans, rnd], axis=0)

    def _evaluate(self, env, plans, warm=True):
        """Scores of the plans: with the margins if a plan survives them, else at exact sizes.
        (scores, directions played, with margins?)"""
        if self.has_margin:
            scores, executed = self._run(env, None, plans, self.margin, warm)
            if (scores > -1e6).any():
                if (self._narrow_walk_codes is not None and not env.sliding and self.stay_bonus <= 0.0
                        and float(np.max(scores)) < self.WALK_STUCK):
                    # On foot, the wide margin (56 units from the deadly ground) leaves no way forward: standing survives it,
                    # so the exact sizes were never tried, and the hero stood before any passage narrower than 112 units until
                    # it was forced to move at random (Impossible Slide level 5, 2026-11-16: the walkway to the meteors; 12 s
                    # and a death). The same plans with the narrow margin, taken if they get somewhere.
                    self._walk_narrow = True
                    try:
                        s2, e2 = self._run(env, None, plans, self.margin, warm)
                    finally:
                        self._walk_narrow = False
                    # (the gain asked: WALK_GAIN, or half of what is left to the goal when that is less: the last steps to a
                    # throw point, a meteor or the edge of a platform are short, and were never worth it, the hero stood
                    # 33 units from its throw zone for 3 s with a meteor, The Slide Garden level 2, 2026-11-21)
                    lv = self._lv
                    left = _dist_to_end(float(env.x), float(env.y), self._dist, float(lv.grid_origin[0]),
                                        float(lv.grid_origin[1]), float(lv.grid_cell))
                    gain = min(self.WALK_GAIN, max(self.WALK_GAIN_MIN, 0.5 * left)) if math.isfinite(left) else self.WALK_GAIN
                    if float(np.max(s2)) > float(np.max(scores)) + gain:
                        return s2, e2, True
                    if left < self.WALK_LAST:
                        # (a goal one step away that lies along the void: a step is 47 units, the finish of Slide Is Magic level 6
                        # a strip of 44; the hero stood 22 units from it for the rest of the game, 2026-12-23)
                        s3, e3 = self._run(env, None, plans, 0.0, warm)
                        if float(np.max(s3)) > self.WALK_ARRIVES:
                            return s3, e3, True
                return scores, executed, True
        # (tried 2026-11-16, bench of 190 games: a middle margin of 24 units on foot whenever NO plan survived the 56: 1.4 times
        # more deaths, 5 % slower; removed)
        scores, executed = self._run(env, None, plans, 0.0, warm)
        return scores, executed, False

    def _wants_relative(self, env, scores) -> bool:
        """Are the path-relative plans tried for this decision? When the pace is regulated (they are the ones that
        weave); otherwise on ice, on the levels without relief.
        Benches of 2026-11-11 (v15 against v15 + relative plans, same games): level 7 of Impossible Slide, whose
        corridors are swept by monsters: 14 games finished out of 15 instead of 10 out of 21; Murloc: same deaths, a
        little faster. But on Back This (a map with jumps) 1.8 times more deaths, in every variant tried (handicap
        on the relative plans, only when the usual plans stall, only where the corridor is wide): in the air the hero
        cannot turn and the ground is not checked, and a plan that weaves towards a take-off lands elsewhere than the
        straight one. On the levels with relief the candidates are therefore exactly the old ones."""
        if not self.lattice:
            return False
        if self.pace is not None:
            return True
        return bool(env.sliding) and (not self._relief[5] or self._jumps_only)

    def _with_lanes(self, env, sel, lo, hi, R):
        """Monsters to simulate: those near the hero, plus all those of the lane the hero may enter or is in: once
        in a lane, the hero goes to its exit whatever the orders, so the whole trip must be seen."""
        sl = getattr(self._lv, "slides", None)
        if sl is None:
            return sel
        more = np.zeros(len(lo), dtype=bool)
        for k in range(sl.n):
            b = sl.box[k]
            if b[0] - R <= env.x <= b[2] + R and b[1] - R <= env.y <= b[3] + R:
                more |= (hi[:, 0] >= b[0]) & (lo[:, 0] <= b[2]) & (hi[:, 1] >= b[1]) & (lo[:, 1] <= b[3])
        return np.union1d(sel, np.nonzero(more)[0]) if more.any() else sel

    def _run(self, env, s, plans, margin, warm=True, raw=False):
        """raw: the plans may be longer than the horizon; returns which ones survive to their end in every scenario."""
        p = env.patrols
        R = plans.shape[1] * self.step_time * 650.0 + 100.0 + margin
        lo = np.minimum(p.a, p.a + p.d) - (self.reach + margin)[:, None]
        hi = np.maximum(p.a, p.a + p.d) + (self.reach + margin)[:, None]
        sel = np.nonzero((env.x >= lo[:, 0] - R) & (env.x <= hi[:, 0] + R)
                         & (env.y >= lo[:, 1] - R) & (env.y <= hi[:, 1] + R))[0]
        sel = self._with_lanes(env, sel, lo, hi, R)
        movers = getattr(env, "movers", None)
        off = getattr(env, "switched_off", None)
        if off:
            # blocks of a switch that is on (switches.py): out of the patrols, back as still monsters when it ends
            back = [(k, t) for k, t in off.items() if t > env.t]
            if back:
                sel = np.setdiff1d(sel, np.array([k for k, _ in back], dtype=np.int64))
                rows = np.array([(p.a[k, 0], p.a[k, 1], 0.0, 0.0, t, 1e18, self.reach[k]) for k, t in back
                                 if math.isfinite(t)], dtype=np.float64).reshape(-1, 7)
                movers = rows if movers is None or not len(movers) else np.concatenate(
                    [np.asarray(movers, dtype=np.float64).reshape(-1, 7), rows])
        if movers is not None and len(movers):
            mv = np.asarray(movers, dtype=np.float64)
            lin = (np.ascontiguousarray(mv[:, 0:2]), np.ascontiguousarray(mv[:, 2:4]), mv[:, 4].copy(),
                   mv[:, 5].copy(), mv[:, 6] + margin)
        else:
            lin = self._no_lin
        hero = np.array([env.x, env.y, env.facing, env.remaining, env.turn_rate, 1.0 if env.sliding else 0.0,
                         np.nan if env.walk_angle is None else env.walk_angle, env.slide_move, env.max_turn,
                         env.inertia, env.walk_speed, env.t, env.next_check, env.check_x, env.check_y,
                         env.best_dist, getattr(env, "fly", 0.0), getattr(env, "speed_z", 0.0),
                         getattr(env, "last_z", 0.0), getattr(env, "old_dz", 0.0), getattr(env, "zpair", 0),
                         getattr(env, "walk_wait", 0.0), getattr(env, "freeze", 0.0),
                         getattr(env, "invul", 0.0), float(getattr(env, "ss", -1)),
                         1.0 if getattr(env, "ss_align", False) else 0.0, max(float(getattr(env, "pcool", 0.0)), 0.0),
                         max(float(getattr(env, "switch_until", -math.inf)) - env.t, 0.0), *getattr(env, "pend", (0.0, 0.0, 0.0))],
                        dtype=np.float64)
        codes = self._codes if margin == 0.0 or self._safe_codes is None else self._safe_codes
        wcodes = codes if margin == 0.0 or self._safe_walk_codes is None else self._safe_walk_codes
        if self._walk_narrow and margin != 0.0:
            wcodes = self._narrow_walk_codes
        if self._seq_codes is not None:
            codes = wcodes = self._seq_codes
        lv = self._lv
        mons = self._monsters(env, sel, margin, R)
        nxt = self._next if self.chain else None
        if nxt is not None:
            goal2 = (nxt[0], nxt[1], nxt[2], True)
        else:
            goal2 = (self._dist, self._path_dir, self._end, False)
        H = plans.shape[1]
        nd = self.cfg.n_directions
        n = len(plans)
        worst = None
        alive_all = None
        extra = MAX_FORCED_STEPS if self._slides[0].shape[0] else 0
        n_ticks = (H + extra) * self.cfg.decision_ticks
        vmax = max(self._vmax, env.slide_move / SLIDE_PERIOD, env.walk_speed)
        mates = self._no_mates if self.mates is None else np.ascontiguousarray(self.mates, dtype=np.float64)
        plans = np.ascontiguousarray(plans, dtype=np.int64)
        portals = self._portals_open if getattr(self._goal_field, "through_back", False) else self._portals
        lag = float(getattr(env, "portal_lag", 0.0) or 0.0)
        if lag > 0.0 and len(portals[0]):
            # (the player's hero played by the companion: its contacts go through the network first, the teleport comes
            # about 30 units later than for the other heroes; a portal is aimed at as that much smaller: env.portal_lag)
            portals = portals[:5] + (np.maximum(portals[5] - lag, 1.0),) + portals[6:]
        poff = getattr(env, "portals_off", None)
        p_off = np.full(len(portals[0]), -1e18)
        if poff and len(portals[0]):
            # portals that are blocks of a switch that is on: no contact (MEC Monster.temporarilyDisable) until the moment
            # they come back (p_off). Before, they were left out only when they stayed off for the whole plan (2 s): the
            # switch of Penguin Slide level 11 opens its row of trolls for 4 s, 2 to 2.6 s from it, and when the AI got
            # there the trolls were "on" for the planner: it went round the row and into the wall (2026-11-26, 5 deaths)
            for q, t in poff.items():
                if q < len(p_off):
                    p_off[q] = t
        portals = tuple(portals) + (p_off,)
        pm = self._portal_ends(env, portals, n_ticks)
        pads = self._pad_rows(env, n_ticks)
        tables = self._tables_for(env)
        lava = self._lava_rows(env, margin)
        for shift, wdelay in self.scenarios:
            table = _monster_table(float(env.t), float(env.next_check), n_ticks, float(shift), float(env.x),
                                   float(env.y), vmax, self.clearance_cap + 40.0, *mons, *lin)[:9]
            kernel = _simulate_par if self.parallel else _simulate
            pace_step = -1.0 if self.pace is None else max(float(self.pace), 0.0) / H
            death, won, best, best2, clear, ex, dev, mate, endd, slid, offf, nearw = kernel(
                plans, hero, codes, wcodes, self._cw, self._ch, self._pad,
                float(lv.raster_origin[0]), float(lv.raster_origin[1]), float(lv.raster_res), *tables,
                self._dist, self._path_dir, float(lv.grid_origin[0]), float(lv.grid_origin[1]), float(lv.grid_cell),
                self._end, *goal2, *table,
                self.cfg.decision_ticks, self.cfg.n_directions, *self._relief, float(wdelay),
                self.clearance_cap, *self._slides, mates, self.CROWD_TIME, pace_step, self._wide_codes,
                self.walk_free, self.walk_rate, *pads, self._pad_free(env), *portals, *pm, *lava, self._codes)
            if raw:
                alive_all = (death > H) if alive_all is None else (alive_all & (death > H))
                continue
            sc = self._scores(env, death, won, best, best2, clear, ex, H, nd, n, nxt is not None, dev, mate, endd, offf)
            self._last_slid = slid
            if self.near_weight > 0.0 and env.sliding:
                sc = sc - self.near_weight * nearw
            sc = np.where((offf > 0) & (death > H) & (not env.sliding) & (won > H), sc - self.OFF_FIELD_PENALTY, sc)
            if worst is None:
                worst, executed = sc, ex
            else:
                worst = np.minimum(worst, sc)
        if raw:
            return alive_all
        scores = worst
        if warm and self.prev_plan is not None and len(scores) > len(self.base_plans):
            scores[len(self.base_plans)] += 1.0
        return scores, executed

    def action_values(self, env, last_dir=None):
        """Score of the best plan starting with each direction (the last one: STOP)."""
        self.last_dir = last_dir
        sequential = self.sequential and self.walk_stop and not env.sliding and self._seq_free <= 0
        if self._seq_free > 0:
            self._seq_free -= 1
        if sequential:
            # On foot (platforms): a few ordered plans only: follow the path, for so many steps, then stand; stand, then follow;
            # step aside, then follow. Not 70 plans drawn at random, whose best was a toss-up between ways that look the same
            # (the AIs ran about on the platforms). The full search is back when none of them survives, and after a long wait.
            self._seq_codes = padded_codes_no_ice(self._lv, self.SEQ_ICE_MARGIN)
            try:
                scores, executed, self.used_margin = self._evaluate(env, self._seq_plans, warm=False)
            finally:
                self._seq_codes = None
            relative_from = len(scores) + 1
            # Only the plans that stay on the ground where one walks: the departure (the ice, with its slide to steer) is the
            # full search's. Once the best plan that stays gains nothing on standing (the hero is at the place it leaves from) or
            # none stays alive, it is the full search that decides.
            stays = ~self._last_slid
            alive_stay = stays & (scores > -1e6)
            stand = executed[:, 0] == self.cfg.n_directions
            stand_all = np.all(executed == self.cfg.n_directions, axis=1) & alive_stay
            floor = float(np.max(scores[stand_all])) if stand_all.any() else -1e9
            if not alive_stay.any() or float(np.max(np.where(alive_stay, scores, -1e9))) < floor + self.SEQ_ARRIVED:
                sequential = False
            else:
                scores = np.where(stays, scores, -1e8)
        launch = False
        if not sequential and self.sequential and self.LAUNCH and self.walk_stop and not env.sliding and self._seq_free <= 0:
            # The departure from the platform (the hero is where it leaves from): plans along the path of the course, which goes
            # through the middle of the way out, and sidesteps of it (the lattice), not directions drawn at random.
            rel = np.concatenate([self._seq_plans, self._relative_plans()])
            scores, executed, self.used_margin = self._evaluate(env, rel, warm=False)
            relative_from = len(scores) + 1
            launch = float(np.max(scores)) > -1e6
        if not sequential and not launch:
            plans = self._candidates(env.t)
            if env.sliding and self.ORBITS:
                plans = np.concatenate([plans, self._orbit_plans(env)])
            if self.walk_stop and not env.sliding:
                # (on foot, the plans that end standing are judged with the others, at every margin: judged apart, they were
                # dropped whenever they survived the exact sizes only, while standing survived the margins, and the hero
                # stood short of the goal on the platforms; the narrow margin did not see them either)
                plans = np.concatenate([plans, self._go_stop_plans, self._dir_stop_plans])
            scores, executed, self.used_margin = self._evaluate(env, plans)
            relative_from = len(scores) + 1         # rows from there on are path-relative plans (none so far)
        if not sequential and not launch and self._wants_relative(env, scores):
            s2, e2, m2 = self._evaluate(env, self._relative_plans(), warm=False)
            if self.lattice_cost > 0.0 and self.pace is None:
                s2 = s2 - self.lattice_cost
            if m2 == self.used_margin:
                relative_from = len(scores)
                scores, executed = np.concatenate([scores, s2]), np.concatenate([executed, e2])
            elif m2 > self.used_margin:                    # only relative plans survive the margins: they are the ones to choose from
                scores, executed, self.used_margin, relative_from = s2, e2, True, 0
        if not sequential and not launch and self._wants_dither(env, scores):
            s3, e3, m3 = self._evaluate(env, self._dither_plans, warm=False)
            if m3 == self.used_margin:
                scores, executed = np.concatenate([scores, s3]), np.concatenate([executed, e3])
            elif m3 > self.used_margin:
                scores, executed, self.used_margin, relative_from = s3, e3, True, len(s3) + 1
        if not sequential and not launch and self.repair and self._wants_repair(env, scores):
            for _ in range(self.REPAIR_ROUNDS):
                plans6 = self._repair_plans(scores, executed)
                if plans6 is None:
                    break
                s6, e6, m6 = self._evaluate(env, plans6, warm=False)
                self.repairs += 1
                if m6 == self.used_margin:
                    scores, executed = np.concatenate([scores, s6]), np.concatenate([executed, e6])
                elif m6 > self.used_margin:
                    scores, executed, self.used_margin, relative_from = s6, e6, True, len(s6) + 1
                if not self._wants_repair(env, scores):
                    break
        forbid = getattr(self, "forbid", ())
        if forbid:
            # directions the pilot found blocked (the walking hero did not move under them): not as a first action, unless
            # every plan starts with one
            bad = np.isin(executed[:, 0], np.array(forbid))
            if not bad.all():
                scores = np.where(bad, -1e9, scores)
        if self.walk_stop and (env.sliding or self._stop_block > 0):
            # on ice a STOP is a no-op: do not let a plan that begins with it be chosen (the pilot would hold a hero
            # that cannot hold). After STOP_LIMIT steps of waiting in a row, no STOP for STOP_BLOCK steps: the hero
            # tries to move (2026-11-09: on the throw platform of level 6 it waited 70 s for a perfectly safe moment,
            # every restart paying the start delay of the walk)
            scores = np.where(executed[:, 0] == self.cfg.n_directions, -1e9, scores)
        if self.walk_stop and self._stop_block > 0 and not env.sliding:
            # Forced to move after a long wait (STOP forbidden): a move that stays near the place. The best plan used to be
            # taken wherever it led, and a hero that was waiting because every way out was bad ran off to the ice or to a
            # bush (Murloc v6.0 level 6, 2026-11-12: AI 3 walked out of the platform into a bush after 2.7 s of waiting).
            s4, e4, m4 = self._evaluate(env, self._forced_plans, warm=False)
            if forbid:
                bad4 = np.isin(e4[:, 0], np.array(forbid))
                if not bad4.all():
                    s4 = np.where(bad4, -1e9, s4)
            if m4 == self.used_margin:
                scores, executed = np.concatenate([scores, s4]), np.concatenate([executed, e4])
            elif m4 > self.used_margin:
                scores, executed, self.used_margin = s4, e4, True
            ang = np.radians(np.arange(self.cfg.n_directions) * 360.0 / self.cfg.n_directions)
            vec = np.concatenate([np.stack([np.cos(ang), np.sin(ang)], axis=1), [[0.0, 0.0]]])
            sx, sy = self._stop_anchor if self._stop_anchor is not None else (env.x, env.y)
            step_len = max(env.walk_speed * self.step_time, 1.0)
            off = np.array([(env.x - sx) / step_len, (env.y - sy) / step_len])   # (the steps already made from the place)
            net = np.hypot(*(vec[executed].sum(axis=1) + off).T)   # distance of the end of each plan from the place, in steps
            near = net <= self.FORCED_NET
            if (near & (scores > -1e6)).any():
                scores = np.where(near, scores, scores - 1e5)
        if self.value_weight > 0.0 and env.sliding and self.pace is None and not sequential and not launch:
            scores = self._terminal_value(env, scores, executed)
        if self.hold_first > 1:
            # slow hands (-ai skill): the next decision comes hold_first steps from now: only the plans that keep their first
            # direction until then are what this AI can really play (when one of them survives)
            n_hold = min(int(self.hold_first), executed.shape[1])
            held = np.all(executed[:, 1:n_hold] == executed[:, :1], axis=1)
            if (held & (scores > -1e6)).any():
                scores = np.where(held, scores, scores - 3e7)
        best = int(np.argmax(scores))
        self.used_relative = best >= relative_from
        self._last_scores, self._last_executed = scores, executed
        if sequential:
            self._seq_wait = self._seq_wait + 1 if executed[best, 0] == self.cfg.n_directions else 0
            if self._seq_wait >= self.SEQ_WAIT_MAX:
                self._seq_wait, self._seq_free = 0, self.SEQ_FREE_STEPS
        if self.walk_stop:
            if self._stop_block > 0:
                self._stop_block -= 1
            elif executed[best, 0] == self.cfg.n_directions:
                self._stopped += 1
                if self._stopped >= self.STOP_LIMIT:
                    self._stopped, self._stop_block = 0, self.STOP_BLOCK
                    self._stop_anchor = (env.x, env.y)
            else:
                self._stopped = 0
        self.best_plan = executed[best].copy()
        self.prev_plan, self.prev_t = self.best_plan, env.t
        self.first_action = executed[:, 0]
        out = np.full(self.cfg.n_directions + 1, -np.inf)       # (the last one: STOP)
        np.maximum.at(out, executed[:, 0], scores)
        self.last_values = out
        return out

    hold_first = 1              # steps the first direction of the chosen plan will be held (-ai skill: slow hands)
    foresight = None            # steps of the horizon in which a death counts (None: all; less: -ai skill, a weak AI)
    stay_bonus = 0.0            # > 0 (pilot "stay"): standing still is worth this much (see _scores)
    skill_tol = 0.0             # > 0 (-ai skill): act() may take a first action up to this far from the best one

    def act(self, env, last_dir=None):
        vals = self.action_values(env, last_dir)
        tol = self.skill_tol
        if tol > 0.0:
            best = float(np.max(vals))
            if 5e4 < best < 1.5e5:
                # the best plans arrive: their scores differ by one unit per step of arrival (1e5 - step), not by path units;
                # the tolerance is taken in steps (a step is ~50 units of slide). Before, every direction of an end platform
                # was within it: a weak AI drew one at random at every decision and paced about the platform until it walked
                # into the deadly ground (-ai race, skill 3, Murloc v6.0 level 0, 2026-11-17)
                # (chained goals: 2e5 - the distance left to the next goal, in path units: the tolerance as it is)
                tol = tol / 50.0
            if best > -1e6:
                ok = np.where(vals >= best - tol)[0]
                if len(ok) > 1:
                    w = np.exp((vals[ok] - best) / (tol / 2.0))
                    a = int(self.rng.choice(ok, p=w / w.sum()))
                    if a != int(self.best_plan[0]):
                        rows = np.where(self._last_executed[:, 0] == a)[0]
                        self.best_plan = self._last_executed[rows[int(np.argmax(self._last_scores[rows]))]].copy()
                        self.prev_plan = self.best_plan
        return int(self.best_plan[0])

    def _scores(self, env, death, won, best, best2, clear, executed, H, nd, n, chained, dev=None, mate=None, endd=None,
                off=None):
        # (no way to the goal from where the plan goes: a poor plan, but the hero lives. It was -1e9, worse than any death (-1e7 at
        # worst): with the player beyond a one-way lane (Impossible Slide level 2), "go back to him" and "wait" have no way from
        # here, and the AI took the plan that died the latest, for as long as the goal lasted (up to 28 s in the games of
        # 2026-11-26 to 12-04; 8 AI deaths in these spells). Found 2026-12-22)
        progress = np.where(np.isfinite(best), -best, self.NO_WAY)
        if self.this_side and off is not None:
            # (a passage nobody comes back through between the hero and somebody behind it: the plan that comes near him, then goes
            # through, is worth no more than one that has no way to him)
            progress = np.where(off > 0, self.NO_WAY, progress)
        elif off is not None and np.isfinite(env.best_dist):
            # (nor the plan that ends, or whose jump comes down, on an island the goal is out of reach of: Doodad Slide level 3, the
            # platform from which the second meteor cannot be fetched: the AI was "nearer" to it there, and stayed, 2026-12-24)
            progress = np.where(off == 2, progress - self.LOST, progress)
        progress = progress + env.best_dist if np.isfinite(env.best_dist) else progress
        if (self.end_weight > 0.0 and endd is not None and not env.sliding
                and self._stopped >= self.IMPATIENT_AFTER):
            # A walking hero: the score is the best point a plan reaches, whenever it reaches it, so "wait 1.3 s, then walk
            # there" was worth as much as "walk there now": the hero put the walk off until the end of the horizon, forever
            # (the reason for STOP_LIMIT: after 2.7 s of waiting it was forced to move, and ran about at random: Murloc v6.0
            # level 6, 2026-11-12, 10 to 20 s of back and forth on the platform, in the game and in the bench). The mean
            # distance over the plan counts too: of two plans that reach the same point, the one that gets there first wins.
            # Only once the hero has been standing for IMPATIENT_AFTER steps: a short wait for a monster to pass is fine, and
            # on the ordinary levels (bench, 20 games each) the term from the first step cost deaths (tryhard 0.5 -> 0.8 a minute).
            away = np.where(np.isfinite(endd) & np.isfinite(best), np.maximum(endd - best, 0.0), 0.0)
            progress = progress - self.end_weight * away
        paced = self.pace is not None and dev is not None and np.isfinite(env.best_dist)
        smooth = self.smooth_cost
        if paced:
            # Regulated pace (the AI is getting too far ahead of the hero it follows): the best plan is the one that
            # stays closest, step after step, to a hero advancing along the path at the asked pace (`pace` units over
            # the horizon). The plans that weave along the corridor win over the straight ones (too fast) and over
            # the ones that turn back and come again (right at the end only: judged on the end alone, the planner
            # took those, and the hero went round in circles).
            progress = -self.PACE_WEIGHT * dev
            smooth = self.smooth_cost * self.PACE_SMOOTH
        if self.smooth_cost > 0:
            seq = executed if self.last_dir is None else np.concatenate(
                [np.full((n, 1), self.last_dir), executed], axis=1)
            # STOP (nd, on foot) is no heading: standing keeps the last one, and setting off again turns from it. Counted
            # as a heading, a walk "one step, then stand" paid a turn of 4 to 8 steps of 22.5 degrees (24 to 48 units), more
            # than the last 30 units to a throw point or a meteor: the hero stood 33 units from its throw zone for 3 s
            # with a meteor (The Slide Garden level 2, 2026-11-21); on the platforms it hesitated the same way
            seq = _held_heading(seq, nd)
            step = np.abs(np.diff(seq, axis=1))
            step = np.minimum(step, nd - step)
            step = np.where((seq[:, 1:] < 0) | (seq[:, :-1] < 0), 0, step)
            if self.last_dir is not None:
                step[:, 0] *= 2
            progress = progress - smooth * step.sum(axis=1)
        if paced:
            arrived = progress              # (reaching the goal is not what is asked: only the pace counts)
        elif chained:
            # arrives, then advances towards the next goal (2e5 - distance left: always > 1e5)
            arrived = 2e5 - np.where(np.isfinite(best2), best2, 1e5)
        else:
            arrived = 1e5 - won
        if chained and not paced and not env.sliding:
            # (on foot, a plan that arrives 1.3 s from now was worth one that arrives at once: at the finish of Slide Is Magic
            # level 6 the hero walked to and fro beside it, about to arrive, until the end of the game, 2026-12-23)
            arrived = arrived - self.ARRIVE_EARLY * np.minimum(won, H)
        if mate is not None and self.mates is not None and len(self.mates):
            # the heroes keep apart (they used to slide in a pack and die on the same monster)
            crowd = self.CROWD_WEIGHT * np.maximum(self.CROWD_DIST - mate, 0.0)
            progress = progress - crowd
            arrived = arrived - crowd
        if self.clearance_weight > 0:
            bonus = self.clearance_weight * np.minimum(clear, self.clearance_cap)
            progress = progress + bonus
            arrived = arrived + bonus
        if self.stay_bonus > 0.0:
            # the AI has to wait here (platform, teammate to wait for): plans that stand still win over any plan that
            # survives, even one that reaches the goal (dying still costs more: -1e7)
            still = (executed == nd).sum(axis=1) / float(H)
            progress = progress + self.stay_bonus * still
            arrived = arrived + self.stay_bonus * still
        # (foresight, -ai skill: a weak AI does not see the deaths beyond its first steps: a plan that dies later is as good
        # as one that lives)
        sight = H if self.foresight is None else min(H, max(1, int(self.foresight)))
        return np.where(death <= sight, -1e7 + death * 1e4, np.where(won <= H, arrived, progress))

    def _monsters(self, env, sel, margin, R):
        """Patrols to simulate: those within reach, plus the "ghosts" of the tracking (U-turn sooner
        as long as an end has not been seen), avoided as well."""
        p = env.patrols
        a, d, tr, pa, cy, ph = p.a[sel], p.d[sel], p.travel[sel], p.pause[sel], p.cycle[sel], p.phase[sel]
        reach = self.reach[sel] + margin
        zs = self._mon_z()
        z = zs[sel]
        g = getattr(env, "ghosts", None)
        if g is not None and len(g[0]):
            gi, ga, gd, gt, gp, gc, gph = g
            gr = self.reach[gi] + margin
            lo = np.minimum(ga, ga + gd) - gr[:, None]
            hi = np.maximum(ga, ga + gd) + gr[:, None]
            k = np.nonzero((env.x >= lo[:, 0] - R) & (env.x <= hi[:, 0] + R)
                           & (env.y >= lo[:, 1] - R) & (env.y <= hi[:, 1] + R))[0]
            if len(k):
                a, d = np.concatenate([a, ga[k]]), np.concatenate([d, gd[k]])
                tr, pa = np.concatenate([tr, gt[k]]), np.concatenate([pa, gp[k]])
                cy, ph = np.concatenate([cy, gc[k]]), np.concatenate([ph, gph[k]])
                reach = np.concatenate([reach, gr[k]])
                z = np.concatenate([z, zs[gi][k]])
        return (np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(d, dtype=np.float64),
                np.ascontiguousarray(tr, dtype=np.float64), np.ascontiguousarray(pa, dtype=np.float64),
                np.ascontiguousarray(cy, dtype=np.float64), np.ascontiguousarray(ph, dtype=np.float64),
                np.ascontiguousarray(reach, dtype=np.float64), np.ascontiguousarray(z, dtype=np.float64))

    def _mon_z(self):
        """Flight height of each monster of the level (level.monster_fly_heights; 0: on the ground)."""
        z = getattr(self._lv, "mon_z", None)
        if z is None or len(z) != len(self.reach):
            z = np.zeros(len(self.reach))
        return z

    def refresh_terrain(self):
        """The terrain of the level changed (cells found deadly by the pilot): take the new codes."""
        lv = self._lv
        self._codes = padded_codes(lv)
        self._safe_codes = padded_codes(lv, self.wall_margin) if self.has_margin else None
        self._safe_walk_codes = padded_codes(lv, self.walk_margin_units) if self.walk_margin_units > 0 else None
        if self._narrow_walk_codes is not None:
            self._narrow_walk_codes = padded_codes(lv, self.WALK_NARROW)
        self._wide_codes = padded_codes(lv, self.NEAR_MARGIN)

    def reset(self):
        """Death, respawn or new goal: also forget the course the guide committed to."""
        super().reset()
        self._committed = None

    def set_goal(self, goal_level, next_level=None):
        """Changes the goal: distance field (and direction of the path) of a level of goals.LevelGoals.
        next_level: next goal (versions with chain: the plans go on after the arrival); SURVIVE: the finish of the level,
        after which the plan has only to stay alive (no progress counted, nothing more to reach)."""
        if next_level is SURVIVE:
            # MEC moves every hero to the start of the next level except the one that finished, which slides on where it
            # is (Level.checkPointReviveHeroes). slideme13 level 11 (2026-11-27): a finish 64 units wide with deadly ground
            # just behind it; "arrived" ended the plans, the AI crossed it at speed and died behind it as level 12 began
            if self._next is None or self._next[3] is not SURVIVE:
                flat = np.zeros_like(self._dist if goal_level.dist is self._dist_src else goal_level.dist, dtype=np.float64)
                self._next = (np.ascontiguousarray(flat), np.zeros(flat.shape + (2,), dtype=np.float64),
                              np.array((1e18, 1e18, -1e18, -1e18), dtype=np.float64), SURVIVE)
        elif next_level is not None:
            if self._next is None or self._next[3] is not next_level.dist:
                self._next = (np.ascontiguousarray(next_level.dist, dtype=np.float64),
                              np.ascontiguousarray(next_level.path_dir, dtype=np.float64),
                              np.array(next_level.end_region, dtype=np.float64), next_level.dist)
        else:
            self._next = None
        if goal_level.dist is self._dist_src:
            return
        self._dist_src = goal_level.dist
        self._goal_field = goal_level
        self._dist = np.ascontiguousarray(goal_level.dist, dtype=np.float64)
        self._path_dir = np.ascontiguousarray(goal_level.path_dir, dtype=np.float64)
        self._end = np.array(goal_level.end_region, dtype=np.float64)
        if self.KEEP_PLAN_ON_GOAL:
            self._committed = None      # the plan in progress stays a candidate: it was safe, whatever the new goal
        else:
            self.reset()
