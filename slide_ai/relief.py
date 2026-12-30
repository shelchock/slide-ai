"""Relief of the ground and flight of the hero, after the map's script (Slide.ts, Gravity.ts, Escaper.ts).

Every 2 slide steps (2 x 7.5 ms), the game compares the height of the ground under the hero (GetLocationZ, read at the
position before the step) with that of the previous check:
  - on the ground (flight height < 1): if the slope "breaks" downwards faster than gravity (diffZ - oldDiffZ
    < g), the hero takes off: vertical speed = oldDiffZ + g, flight height = -diffZ + speed;
  - in the air: speed += g, height += previous speed - diffZ (at least 0).
g = gravity x 0.0075 x 2 (-45 by default: -0.675 per pair of steps). In the air (height >= 1): no
check of the ground (neither death nor change of ground), no turning (unless CAN_TURN_IN_AIR), and the monsters
touch only if the height difference is < 100. On entering the ice (enableSlide), lastZ = height of the hero.

`jump_links` finds where these flights lead: the shortest path may go over deadly ground.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .physics import SLIDE_PERIOD

TILE = 128.0
CONTACT_HEIGHT = 100.0      # TAILLE_UNITE: beyond this height difference a monster does not touch


@njit(cache=True, nogil=True)
def z_at(x, y, z, ox, oy):
    """GetLocationZ: bilinear interpolation of the heights of the 4 vertices."""
    h, w = z.shape
    fx = (x - ox) / TILE
    fy = (y - oy) / TILE
    i0 = int(math.floor(fx))
    j0 = int(math.floor(fy))
    tx = fx - i0
    ty = fy - j0
    i0 = min(max(i0, 0), w - 1)
    j0 = min(max(j0, 0), h - 1)
    i1 = min(i0 + 1, w - 1)
    j1 = min(j0 + 1, h - 1)
    a = z[j0, i0] * (1.0 - tx) + z[j0, i1] * tx
    b = z[j1, i0] * (1.0 - tx) + z[j1, i1] * tx
    return a * (1.0 - ty) + b * ty


@njit(cache=True, nogil=True)
def gravity_pair(z_now, fly, speed_z, last_z, old_dz, g):
    """One update of Slide_Actions (every 2 steps). z_now: ground at the position before the step.
    Returns (flight height, vertical speed, lastZ, oldDiffZ)."""
    dz = z_now - last_z
    if fly > 1.0:
        new_speed = speed_z + g
        fly = fly + (speed_z - dz)
        if fly < 0.0:
            fly = 0.0
        speed_z = new_speed
    else:
        if dz - old_dz < g:
            speed_z = old_dz + g
            fly = -dz + speed_z
            if fly < 0.0:
                fly = 0.0
    return fly, speed_z, z_now, dz


class Relief:
    """Heights of a map and the constants of the flight."""

    def __init__(self, md):
        self.z = np.ascontiguousarray(md.z if md.z is not None else np.zeros((2, 2)), dtype=np.float64)
        self.ox, self.oy = md.origin
        self.g = md.gravity * SLIDE_PERIOD * 2.0
        self.turn_in_air = md.can_turn_in_air
        self.flat = bool(np.ptp(self.z) < 1e-6)

    def at(self, x, y):
        return z_at(float(x), float(y), self.z, self.ox, self.oy)


def has_relief(relief, bbox) -> bool:
    """The ground of the level (bbox) is not flat."""
    if relief.flat:
        return False
    x0, y0, x1, y1 = bbox
    i0, i1 = int((x0 - relief.ox) // TILE), int((x1 - relief.ox) // TILE) + 2
    j0, j1 = int((y0 - relief.oy) // TILE), int((y1 - relief.oy) // TILE) + 2
    sub = relief.z[max(j0, 0):max(j1, 0), max(i0, 0):max(i1, 0)]
    return sub.size > 0 and float(np.ptp(sub)) > 1e-6


@njit(cache=True, nogil=True)
def _flights(starts, dirs, move, z, ox, oy, g, codes, cw, ch, cox, coy, res, kill, max_pairs):
    """Slides in a straight line from each start (a little before the cell, for the slope), without turning.
    Returns for each: (x, y) of the landing and the distance covered if the hero took off, flew over at
    least one deadly ground and landed on ground that does not kill; otherwise distance -1."""
    n = starts.shape[0]
    out = np.full((n, 3), -1.0)
    for k in range(n):
        x, y = starts[k, 0], starts[k, 1]
        ux, uy = dirs[k, 0], dirs[k, 1]
        # on the ground, already sliding that way: lastZ and oldDiffZ of the slope (the game reads the ground at the
        # start of the second step of each pair)
        last_z = z_at(x - move * ux, y - move * uy, z, ox, oy)
        old_dz = last_z - z_at(x - 3.0 * move * ux, y - 3.0 * move * uy, z, ox, oy)
        fly = 0.0
        speed = 0.0
        flew = False
        crossed = False
        travelled = 0.0
        for pair in range(max_pairs):
            z_now = z_at(x + move * ux, y + move * uy, z, ox, oy)
            x += 2.0 * move * ux
            y += 2.0 * move * uy
            travelled += 2.0 * move
            fly, speed, last_z, old_dz = gravity_pair(z_now, fly, speed, last_z, old_dz, g)
            i = int(math.floor((x - cox) / res + 0.5))
            j = int(math.floor((y - coy) / res + 0.5))
            code = kill
            if 0 <= i < cw and 0 <= j < ch:
                code = codes[j, i]
            if fly >= 1.0:
                flew = True
                if code == kill:
                    crossed = True
                continue
            if code == kill:
                break                      # on the ground, on deadly ground: no link
            if flew:
                if crossed:
                    out[k, 0] = x
                    out[k, 1] = y
                    out[k, 2] = travelled
                break
            if pair * 2.0 * move > 400.0:
                break                      # no take-off near the start
    return out


def jump_links(codes, origin, res, kill_code, slide_move_of_code, is_slide_code, relief, cell=32.0, n_dirs=32):
    """Possible jumps, on the distance grid (cells of `cell`): list of (start cell (j, i), landing
    cell (j, i), length). Starts: ice cells whose ground is not flat within 256 units."""
    ny, nx = codes.shape
    x0, y0 = origin
    gx = int(((nx - 1) * res) // cell)
    gy = int(((ny - 1) * res) // cell)
    cx = x0 + cell * (np.arange(gx) + 0.5)
    cy = y0 + cell * (np.arange(gy) + 0.5)
    ci = np.clip(np.round((cx - x0) / res).astype(int), 0, nx - 1)
    cj = np.clip(np.round((cy - y0) / res).astype(int), 0, ny - 1)
    cell_codes = codes[cj[:, None], ci[None, :]]
    slide = is_slide_code[cell_codes]
    # relief: height difference 256 units around the cell
    Z = np.vectorize(lambda x, y: relief.at(x, y))
    X, Y = np.meshgrid(cx, cy)
    z0 = Z(X, Y)
    bumpy = np.zeros_like(slide)
    for dx, dy in ((256, 0), (-256, 0), (0, 256), (0, -256)):
        bumpy |= np.abs(Z(X + dx, Y + dy) - z0) > 1.0
    jj, ii = np.nonzero(slide & bumpy)
    if not len(jj):
        return []
    ang = np.arange(n_dirs) * (2 * math.pi / n_dirs)
    dirs1 = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    starts = np.stack([cx[ii], cy[jj]], axis=1)
    S = np.repeat(starts, n_dirs, axis=0)
    D = np.tile(dirs1, (len(jj), 1))
    # (backward ice, a negative speed: the hero goes the way it does not face, every direction is tried all the same. Taken with its
    # sign, the lengths came out negative and no jump from such ice was ever found: Dinosaur Slide levels 3 and 6, 2026-12-23)
    move = np.array([abs(slide_move_of_code[cell_codes[j, i]]) for j, i in zip(jj, ii)])
    M = np.repeat(move, n_dirs)
    links = []
    codes_c = np.ascontiguousarray(codes)
    for m in np.unique(M):
        sel = np.nonzero(M == m)[0]
        res_k = _flights(np.ascontiguousarray(S[sel]), np.ascontiguousarray(D[sel]), float(m), relief.z,
                         float(relief.ox), float(relief.oy), float(relief.g), codes_c, nx, ny, float(x0),
                         float(y0), float(res), int(kill_code), 400)
        for k, (lx, ly, length) in zip(sel, res_k):
            if length < 0:
                continue
            li = int((lx - x0) // cell)
            lj = int((ly - y0) // cell)
            if 0 <= li < gx and 0 <= lj < gy:
                links.append(((int(jj[k // n_dirs]), int(ii[k // n_dirs])), (lj, li), float(length)))
    return links


@njit(cache=True, nogil=True)
def _pad_flights(starts, dirs, move, strength, z, ox, oy, g, codes, cw, ch, cox, coy, res, kill, max_pairs):
    """Flights in a straight line from a jump pad touched at each start (oldDiffZ = its strength): (x, y) of the landing and the
    distance covered, or distance -1 (landed on deadly ground, or nothing deadly was flown over: no link is needed)."""
    n = starts.shape[0]
    out = np.full((n, 3), -1.0)
    for k in range(n):
        x, y = starts[k, 0], starts[k, 1]
        ux, uy = dirs[k, 0], dirs[k, 1]
        last_z = z_at(x, y, z, ox, oy)
        old_dz, fly, speed = strength, 0.0, 0.0
        crossed = flew = False
        travelled = 0.0
        for pair in range(max_pairs):
            z_now = z_at(x + move * ux, y + move * uy, z, ox, oy)
            x += 2.0 * move * ux
            y += 2.0 * move * uy
            travelled += 2.0 * move
            fly, speed, last_z, old_dz = gravity_pair(z_now, fly, speed, last_z, old_dz, g)
            i = int(math.floor((x - cox) / res + 0.5))
            j = int(math.floor((y - coy) / res + 0.5))
            code = codes[j, i] if 0 <= i < cw and 0 <= j < ch else kill
            if fly >= 1.0:
                flew = True
                crossed = crossed or code == kill
                continue
            if flew and code != kill and crossed:
                out[k, 0], out[k, 1], out[k, 2] = x, y, travelled
            break
    return out


def pad_links(codes, origin, res, kill_code, slide_move_of_code, pads, relief, cell=32.0, n_dirs=48):
    """Links of the distance grid for the jump pads (portals.jump_pads: x, y, reach, strength): from the cells of ice around each
    pad to where a flight in each direction lands beyond deadly ground."""
    ny, nx = codes.shape
    x0, y0 = origin
    gx, gy = int(((nx - 1) * res) // cell), int(((ny - 1) * res) // cell)
    ang = np.arange(n_dirs) * (2 * math.pi / n_dirs)
    dirs = np.ascontiguousarray(np.stack([np.cos(ang), np.sin(ang)], axis=1))
    codes_c = np.ascontiguousarray(codes)
    best = {}
    for px, py, reach, strength in np.asarray(pads, dtype=np.float64).reshape(-1, 4):
        ci, cj, m = int((px - x0) // cell), int((py - y0) // cell), int(reach // cell) + 1
        for j in range(max(cj - m, 0), min(cj + m, gy - 1) + 1):
            for i in range(max(ci - m, 0), min(ci + m, gx - 1) + 1):
                x, y = x0 + cell * (i + 0.5), y0 + cell * (j + 0.5)
                move = float(slide_move_of_code[codes[int(round((y - y0) / res)), int(round((x - x0) / res))]])
                if math.hypot(x - px, y - py) > reach + 0.5 * cell or move <= 0.0:
                    continue
                got = _pad_flights(np.full((n_dirs, 2), (x, y)), dirs, move, float(strength), relief.z, float(relief.ox), float(relief.oy),
                                   float(relief.g), codes_c, nx, ny, float(x0), float(y0), float(res), int(kill_code), 600)
                for lx, ly, d in got:
                    li, lj = int((lx - x0) // cell), int((ly - y0) // cell)
                    if d > 0.0 and 0 <= li < gx and 0 <= lj < gy:
                        key = ((j, i), (lj, li))
                        best[key] = min(best.get(key, math.inf), float(d))
    return [(a, b, d) for (a, b), d in best.items()]
