"""Refuges: places where the hero can stay for ever without dying ("invariably safe" states).

On ice the hero never stops: to wait, it goes round in a circle (turning radius ~92 units at
550 u/s and 0.95 turn/s). A refuge is the centre of such a circle:
  - no deadly ground in a disc of radius (turning radius + 16) around the centre;
  - no monster patrol within (turning radius + deadly reach + 24) of the centre (the
    patrols are known: this holds at every moment).
On the ground where one walks, one can stop: a point more than 40 units from deadly ground and far from
monsters is a refuge.

An idea from the literature (inevitable collision states, Fraichard; invariably safe sets,
Pek & Althoff 2018): a plan must not end in a state from which nothing saves the hero any more. It is checked by
prolonging the best plans with "go to the nearest refuge and circle there" (field of directions
computed here), instead of random continuations (v8, too pessimistic).
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import load_npz, savez_atomic
from .mapdata import KIND_SLIDE, KIND_WALK
from .terrain import CODE_KILL, _any_within, geodesic_field

CACHE_VERSION = 2            # 2: the paths of the monsters that follow polylines count
TERRAIN_MARGIN = 16.0
MONSTER_MARGIN = 24.0


def turning_radius(level) -> float:
    """Radius of the smallest circle at full speed and turn rate, on the ice grounds of the level."""
    r = []
    for code in range(len(level.code_kind)):
        if level.code_kind[code] == KIND_SLIDE and level.code_max_turn[code] > 0:
            r.append(level.code_slide_move[code] / math.radians(level.code_max_turn[code]))
    return max(r) if r else 92.0


def _seg_dist(px, py, a, b):
    """Distance of each point (px, py) (n,) to the nearest of the segments [a, b] (m, 2)."""
    out = np.full(px.shape, np.inf)
    d = b - a
    L2 = np.maximum((d * d).sum(axis=1), 1e-9)
    for s in range(0, len(a), 32):
        aa, dd, ll = a[s:s + 32], d[s:s + 32], L2[s:s + 32]
        rx = px[:, None] - aa[None, :, 0]
        ry = py[:, None] - aa[None, :, 1]
        t = np.clip((rx * dd[None, :, 0] + ry * dd[None, :, 1]) / ll[None, :], 0.0, 1.0)
        qx = rx - t * dd[None, :, 0]
        qy = ry - t * dd[None, :, 1]
        out = np.minimum(out, np.sqrt(qx * qx + qy * qy).min(axis=1))
    return out


def compute(level):
    """(centres (gy, gx) bool, zone (gy, gx) bool, champ de directions (gy, gx, 2), distance (gy, gx))."""
    R = turning_radius(level)
    res, ox, oy = level.raster_res, level.raster_origin[0], level.raster_origin[1]
    kill = level.codes == CODE_KILL
    gy, gx = level.dist.shape
    cell = level.grid_cell
    gox, goy = level.grid_origin
    cx = gox + cell * (np.arange(gx) + 0.5)
    cy = goy + cell * (np.arange(gy) + 0.5)
    ci = np.clip(np.round((cx - ox) / res).astype(int), 0, kill.shape[1] - 1)
    cj = np.clip(np.round((cy - oy) / res).astype(int), 0, kill.shape[0] - 1)
    near_kill_disk = _any_within(kill, int(math.ceil((R + TERRAIN_MARGIN) / res)))[cj[:, None], ci[None, :]]
    near_kill_walk = _any_within(kill, int(math.ceil(40.0 / res)))[cj[:, None], ci[None, :]]
    codes = level.codes[cj[:, None], ci[None, :]]
    kind = level.code_kind[codes]
    X, Y = np.meshgrid(cx, cy)
    ha, hb = level.haz_a, level.haz_b            # patrols and the paths of the polyline monsters
    reach = float(np.max(level.haz_reach) + level.hero_radius) if len(level.haz_reach) else 50.0
    md = _seg_dist(X.ravel(), Y.ravel(), ha, hb).reshape(gy, gx) if len(ha) else np.full((gy, gx), np.inf)
    slide_center = (kind == KIND_SLIDE) & ~near_kill_disk & (md > R + reach + MONSTER_MARGIN)
    walk_ref = (kind == KIND_WALK) & (codes != CODE_KILL) & ~near_kill_walk & (md > reach + 60.0)
    centers = slide_center | walk_ref
    # zone: where the hero goes when circling a centre (disc of radius R), plus the refuges on foot
    k = int(math.ceil(R / cell))
    zone = (_any_within(slide_center, k) & (kind != KIND_WALK) & (codes != CODE_KILL)) | walk_ref
    direction = np.zeros((gy, gx, 2))
    dist = np.full((gy, gx), np.inf)
    if not zone.any():
        return centers, zone, direction, dist
    dist, direction, _, _ = geodesic_field(level.codes, level.raster_origin, res, (0, 0, 0, 0), cell=cell,
                                           target=lambda _x, _y: zone)
    # in the zone: circle (counter-clockwise) around the nearest centre
    zj, zi = np.nonzero(zone & ~walk_ref)
    sj, si = np.nonzero(slide_center)
    if len(zj) and len(sj):
        sx, sy = cx[si], cy[sj]
        for s in range(0, len(zj), 2048):
            px, py = cx[zi[s:s + 2048]], cy[zj[s:s + 2048]]
            d2 = (px[:, None] - sx[None, :]) ** 2 + (py[:, None] - sy[None, :]) ** 2
            n = np.argmin(d2, axis=1)
            vx, vy = -(py - sy[n]), px - sx[n]
            norm = np.hypot(vx, vy)
            ok = norm > 1e-6
            direction[zj[s:s + 2048][ok], zi[s:s + 2048][ok], 0] = vx[ok] / norm[ok]
            direction[zj[s:s + 2048][ok], zi[s:s + 2048][ok], 1] = vy[ok] / norm[ok]
    return centers, zone, direction, dist


def load(level, cache_dir=None):
    """Field of the refuges of the level (cached): (distance, directions, zone)."""
    dead = getattr(level, "dead_sig", 0)                # (level.close_dead_ends)
    repainted = getattr(level, "repainted", False)      # (laid on a terrain of its own, hidden.py: not the fields of the file's)
    cache = None
    if cache_dir:
        cache = os.path.join(cache_dir, level.map_name, "level_%02d_refuges.npz" % level.index)
        if os.path.exists(cache):
            c = load_npz(cache)
            if c is not None and int(c["version"]) == CACHE_VERSION and (not repainted or "repainted" in c.files) \
                    and (int(c["dead"]) if "dead" in c.files else 0) == dead:
                return c["dist"], c["dir"], c["zone"]
    centers, zone, direction, dist = compute(level)
    if cache:
        savez_atomic(cache, version=CACHE_VERSION, dist=dist, dir=direction, zone=zone, dead=dead, **({"repainted": 1} if repainted else {}))
    return dist, direction, zone
