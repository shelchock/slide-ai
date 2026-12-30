"""Terrain under the hero, reproduced after the map's script (MEC, "vToto" logic on).

- `TerrainQuery.terrain_type`: TerrainTypeArray.getTerrainType with USE_VTOTO_SLIDE_LOGIC
  (tile corners rounded into diamonds, then a diagonal search).
- `build_effective_raster`: what CheckTerrain concludes at each point, the tolerance of the deadly
  terrain included (rings of samples at 20, 40... units, every 5 degrees).
- `geodesic_field`: distance to the finish staying on what does not kill (for the reward
  and the direction of the path given to the agent).
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from numba import njit

from .mapdata import KIND_DEATH, KIND_NONE, MapData

CODE_NONE = 254   # ground unknown to MEC: taken as ground where one walks
CODE_KILL = 255   # deadly terrain that kills (beyond the tolerance), or outside the level's area

TOLERANCE_FIRST_RADIUS = 20.0
TOLERANCE_RADIUS_STEP = 20.0
TOLERANCE_ANGLE_STEP = 5


def _wc3_floor(n):
    # vToto's floor(): R2I truncates towards 0, and it takes 1 off the negatives.
    return np.where(n < 0, np.trunc(n - 1), np.trunc(n))


# --- the same, compiled, one point at a time (2026-11-19): the numpy version made a dozen arrays as large as the raster for
# each of the 5 samples per cell, and the ground of a level took 15 to 47 s on Impossible Slide (98 % of the time of a level;
# the whole build of the 41 maps: 30 to 40 min). Same results to the point (tests/test_terrain_speed.py).
@njit(cache=True, nogil=True)
def _raw_nb(tex, ox, oy, x, y):
    h, w = tex.shape
    i = int(math.floor((x - ox) / 128.0 + 0.5))
    j = int(math.floor((y - oy) / 128.0 + 0.5))
    i = min(max(i, 0), w - 1)
    j = min(max(j, 0), h - 1)
    return tex[j, i]


@njit(cache=True, nogil=True)
def _hv_nb(tex, ox, oy, x, y):
    rel_x = (x - 64.0) % 128.0
    rel_y = (y - 64.0) % 128.0
    t = _raw_nb(tex, ox, oy, x, y)
    c1 = rel_y > rel_x + 64.0
    c2 = (not c1) and rel_y > 192.0 - rel_x
    c3 = (not c1) and (not c2) and rel_y < 64.0 - rel_x
    c4 = (not c1) and (not c2) and (not c3) and rel_y < rel_x - 64.0
    if c1 or c3:
        left = _raw_nb(tex, ox, oy, x - 128.0, y)
        if left == t:
            return t
        other = _raw_nb(tex, ox, oy, x, y + 128.0) if c1 else _raw_nb(tex, ox, oy, x, y - 128.0)
        return -1 if other != t else t
    if c2 or c4:
        right = _raw_nb(tex, ox, oy, x + 128.0, y)
        if right == t:
            return t
        other = _raw_nb(tex, ox, oy, x, y + 128.0) if c2 else _raw_nb(tex, ox, oy, x, y - 128.0)
        return -1 if other != t else t
    return t


@njit(cache=True, nogil=True)
def _wc3_floor_nb(n):
    return math.trunc(n - 1.0) if n < 0 else math.trunc(n)


@njit(cache=True, nogil=True)
def _diagonal_nb(tex, ox, oy, x, y, upward):
    rel_x = (x - 64.0) % 128.0
    rel_y = (y - 64.0) % 128.0
    mid_x = _wc3_floor_nb((x + 64.0) / 128.0) * 128.0
    mid_y = _wc3_floor_nb((y + 64.0) / 128.0) * 128.0
    if upward:
        b = mid_y - mid_x + (128.0 if rel_y > rel_x else 0.0)
    else:
        b = mid_y + mid_x + (128.0 if rel_y > 128.0 - rel_x else 0.0)
    for i in range(2):
        if upward:
            off = (x - y + b + 128.0 * i) / 2.0
            t1 = _hv_nb(tex, ox, oy, x - off, y + off)
            off2 = 128.0 - off
            t2 = _hv_nb(tex, ox, oy, x + off2, y - off2)
        else:
            off = (-x - y + b + 128.0 * i) / 2.0
            t1 = _hv_nb(tex, ox, oy, x + off, y + off)
            off2 = 128.0 - off
            t2 = _hv_nb(tex, ox, oy, x - off2, y - off2)
        if t1 != -1 and t1 == t2:
            return t1
    return -1


@njit(cache=True, nogil=True)
def _tiles_nb(tex, ox, oy, vtoto, xs, ys):
    n = xs.shape[0]
    out = np.empty(n, np.int16)
    for k in range(n):
        x, y = xs[k], ys[k]
        if not vtoto:
            out[k] = _raw_nb(tex, ox, oy, x, y)
            continue
        tid = _hv_nb(tex, ox, oy, x, y)
        if tid == -1:
            up = _diagonal_nb(tex, ox, oy, x, y, True)
            down = _diagonal_nb(tex, ox, oy, x, y, False)
            if up == down:
                tid = up
            elif up == -1:
                tid = down
            elif down == -1:
                tid = up
            else:
                tid = -1
        if tid == -1:
            tid = _raw_nb(tex, ox, oy, x, y)
        out[k] = tid
    return out


class TerrainQuery:
    def __init__(self, md: MapData):
        self.tex = md.tex.astype(np.int16)
        self.h, self.w = self.tex.shape
        self.ox, self.oy = md.origin
        self.types = md.terrain_types
        self.tile_to_type = np.full(len(md.ground_tiles), -1, dtype=np.int16)
        for gi, tile in enumerate(md.ground_tiles):
            for ti, tt in enumerate(md.terrain_types):
                if tt.tile_id == tile:
                    self.tile_to_type[gi] = ti
        self.type_kind = np.array([t.kind for t in md.terrain_types] + [KIND_NONE], dtype=np.int16)
        self.vtoto = md.vtoto        # false: native GetTerrainType (nearest vertex)

    # Native GetTerrainType: the ground of the nearest vertex.
    def raw(self, x, y):
        i = np.clip(np.floor((x - self.ox) / 128.0 + 0.5).astype(np.int64), 0, self.w - 1)
        j = np.clip(np.floor((y - self.oy) / 128.0 + 0.5).astype(np.int64), 0, self.h - 1)
        return self.tex[j, i]

    def hv(self, x, y):
        rel_x = np.mod(x - 64.0, 128.0)
        rel_y = np.mod(y - 64.0, 128.0)
        t = self.raw(x, y)
        left, right = self.raw(x - 128.0, y), self.raw(x + 128.0, y)
        top, bot = self.raw(x, y + 128.0), self.raw(x, y - 128.0)
        c1 = rel_y > rel_x + 64.0
        c2 = ~c1 & (rel_y > 192.0 - rel_x)
        c3 = ~c1 & ~c2 & (rel_y < 64.0 - rel_x)
        c4 = ~c1 & ~c2 & ~c3 & (rel_y < rel_x - 64.0)
        bad = ((c1 & (left != t) & (top != t)) | (c2 & (right != t) & (top != t))
               | (c3 & (left != t) & (bot != t)) | (c4 & (right != t) & (bot != t)))
        return np.where(bad, -1, t)

    def diagonal(self, x, y, upward: bool):
        rel_x = np.mod(x - 64.0, 128.0)
        rel_y = np.mod(y - 64.0, 128.0)
        mid_x = _wc3_floor((x + 64.0) / 128.0) * 128.0
        mid_y = _wc3_floor((y + 64.0) / 128.0) * 128.0
        result = np.full(np.shape(x), -1, dtype=np.int16)
        if upward:
            b = mid_y - mid_x + np.where(rel_y > rel_x, 128.0, 0.0)
        else:
            b = mid_y + mid_x + np.where(rel_y > 128.0 - rel_x, 128.0, 0.0)
        for i in (0, 1):
            if upward:
                off = (x - y + b + 128.0 * i) / 2.0
                t1 = self.hv(x - off, y + off)
                off2 = 128.0 - off
                t2 = self.hv(x + off2, y - off2)
            else:
                off = (-x - y + b + 128.0 * i) / 2.0
                t1 = self.hv(x + off, y + off)
                off2 = 128.0 - off
                t2 = self.hv(x - off2, y - off2)
            found = (t1 != -1) & (t1 == t2) & (result == -1)
            result = np.where(found, t1, result)
        return result

    def tile_at(self, x, y):
        """Ground index chosen by getTerrainType at (x, y) (compiled: _tiles_nb; tile_at_np is the reference)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        shape = np.broadcast(x, y).shape
        xs = np.ascontiguousarray(np.broadcast_to(x, shape).ravel())
        ys = np.ascontiguousarray(np.broadcast_to(y, shape).ravel())
        out = _tiles_nb(np.ascontiguousarray(self.tex), float(self.ox), float(self.oy), bool(self.vtoto), xs, ys)
        return out.reshape(shape)

    def tile_at_np(self, x, y):
        """Ground index chosen by getTerrainType at (x, y): the numpy version (reference of the tests)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if not self.vtoto:
            return self.raw(x, y).astype(np.int16)
        tid = self.hv(x, y).astype(np.int16)
        nil = tid == -1
        if np.any(nil):
            xs, ys = x[nil], y[nil]
            up = self.diagonal(xs, ys, True)
            down = self.diagonal(xs, ys, False)
            r = np.where(up == down, up, np.where(up == -1, down, np.where(down == -1, up, -1)))
            tid[nil] = r
        nil = tid == -1
        if np.any(nil):
            tid[nil] = self.raw(x[nil], y[nil])
        return tid

    def type_at(self, x, y):
        """Index of the MEC terrain type (or -1 if the ground is not a MEC type)."""
        return self.tile_to_type[self.tile_at(x, y)]

    def kind_of_type(self, type_index):
        return self.type_kind[np.where(type_index < 0, len(self.type_kind) - 1, type_index)]


@njit(cache=True, nogil=True)
def _any_within_nb(mask, k):
    h, w = mask.shape
    rows = np.zeros((h, w), np.bool_)
    for j in range(h):                      # along each row: a cell of the mask within k columns
        cnt = 0
        for i in range(min(k, w)):
            if mask[j, i]:
                cnt += 1
        for i in range(w):
            if i + k < w and mask[j, i + k]:
                cnt += 1
            if i - k - 1 >= 0 and mask[j, i - k - 1]:
                cnt -= 1
            rows[j, i] = cnt > 0
    out = np.zeros((h, w), np.bool_)
    for i in range(w):                      # then along each column
        cnt = 0
        for j in range(min(k, h)):
            if rows[j, i]:
                cnt += 1
        for j in range(h):
            if j + k < h and rows[j + k, i]:
                cnt += 1
            if j - k - 1 >= 0 and rows[j - k - 1, i]:
                cnt -= 1
            out[j, i] = cnt > 0
    return out


def _any_within(mask: np.ndarray, k: int) -> np.ndarray:
    """True where a cell of `mask` lies in the square of half-side k. (Compiled, without the lock of
    Python: the numpy version, with cumulative sums, took 0.2 s per call on a large level, twice per
    planner.)"""
    return _any_within_nb(np.ascontiguousarray(mask, dtype=np.bool_), int(k))


def _any_within_np(mask: np.ndarray, k: int) -> np.ndarray:
    """Reference numpy de _any_within (tests)."""
    padded = np.pad(mask.astype(np.int32), k)
    ii = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = 2 * k + 1
    s = ii[n:, n:] - ii[:-n, n:] - ii[n:, :-n] + ii[:-n, :-n]
    return s > 0


def build_effective_raster(q: TerrainQuery, bbox, res: float):
    """Code of the effective terrain on a grid: MEC type index, CODE_NONE or CODE_KILL."""
    x0, y0, x1, y1 = bbox
    nx = int(math.ceil((x1 - x0) / res)) + 1
    ny = int(math.ceil((y1 - y0) / res)) + 1
    xs = x0 + res * np.arange(nx)
    ys = y0 + res * np.arange(ny)
    X, Y = np.meshgrid(xs, ys)
    types = q.type_at(X.ravel(), Y.ravel()).reshape(ny, nx)
    kinds = q.kind_of_type(types)
    death = kinds == KIND_DEATH
    # A cell is deadly if ANY point of it is: deadly ground has slivers and wedge tips thinner than a cell (the diagonals of
    # the tiles), the hero that touches one is lost (it stops sliding, cannot move, and dies timeToKill later), and sampling the
    # cell at one point missed them (Crab Slide, 2026-11-12: 12 of the 30 deaths of the AIs, at the tip of a wedge
    # the raster did not have). Four more samples, half a cell away.
    h = 0.5 * res
    for dx, dy in ((-h, -h), (h, -h), (-h, h), (h, h)):
        t2 = q.type_at((X + dx).ravel(), (Y + dy).ravel()).reshape(ny, nx)
        death |= q.kind_of_type(t2) == KIND_DEATH
    # Maps that read the ground with vToto and have (almost) no death tolerance (Crab Slide: 10): every hero that stopped sliding
    # in the open ice and died 2.0 s later (the animation of a touch of death terrain: it cannot be escaped) stood on a point
    # where the NATIVE ground (nearest vertex) is deadly and vToto's diagonals say ice (8 of 8 in the log of 2026-11-12, 20:50;
    # sliding survivors on such points: 0.6 % of the states). Those points are deadly here.
    own = [t.tolerance_dist for t in q.types if t.kind == KIND_DEATH]
    if q.vtoto and own and max(own) < TOLERANCE_FIRST_RADIUS:
        nat_type = q.tile_to_type[q.raw(X.ravel(), Y.ravel())].reshape(ny, nx)
        death |= q.kind_of_type(nat_type) == KIND_DEATH

    codes = np.where(types < 0, CODE_NONE, types).astype(np.uint8)
    codes[death] = CODE_KILL

    max_tol = max([t.tolerance_dist for t in q.types if t.kind == KIND_DEATH] + [0.0])
    if max_tol >= TOLERANCE_FIRST_RADIUS:
        # A cell made deadly only by a sample half a cell away (its centre is not deadly ground): on a map whose deadly
        # ground has a tolerance, that sliver is within the tolerance of the ground at the centre. Left deadly, the edge of
        # every band of snow had a line 4 units wide on the ice side (Alpha Slide level 3: the teleporter 13 lands the hero
        # on it, where the player stood; the planner thought the teleporter killed and the AIs went round the island)
        edge = death & (kinds != KIND_DEATH)
        codes[edge] = np.where(types[edge] < 0, CODE_NONE, types[edge]).astype(np.uint8)
        reach_cells = int(math.ceil((max_tol + 2 * res) / res))
        candidates = death & _any_within(~death, reach_cells)
        for ti, tt in enumerate(q.types):
            if tt.kind != KIND_DEATH or tt.tolerance_dist < TOLERANCE_FIRST_RADIUS:
                continue
            radii = np.arange(TOLERANCE_FIRST_RADIUS, tt.tolerance_dist + 1e-6, TOLERANCE_RADIUS_STEP)
            angles = np.deg2rad(np.arange(0, 360, TOLERANCE_ANGLE_STEP))
            # order of the game's samples: radius by radius, angle by angle
            dx = (radii[:, None] * np.cos(angles)[None, :]).ravel()
            dy = (radii[:, None] * np.sin(angles)[None, :]).ravel()
            jj, ii = np.nonzero(candidates & (types == ti))
            for s in range(0, len(jj), 20000):
                cj, ci = jj[s:s + 20000], ii[s:s + 20000]
                sx = xs[ci][:, None] + dx[None, :]
                sy = ys[cj][:, None] + dy[None, :]
                st = q.type_at(sx.ravel(), sy.ravel()).reshape(sx.shape)
                not_death = q.kind_of_type(st) != KIND_DEATH
                has = not_death.any(axis=1)
                first = np.argmax(not_death, axis=1)
                found_type = st[np.arange(len(cj)), first]
                new_codes = np.where(found_type < 0, CODE_NONE, found_type).astype(np.uint8)
                codes[cj[has], ci[has]] = new_codes[has]
    return codes, (float(x0), float(y0)), float(res)


@njit(cache=True, nogil=True)
def _dijkstra_nb(passable, in_end, cell, link_off, link_sj, link_si, link_len, pen):
    """Dijkstra on the grid (8 neighbours, no corner cutting), plus the jumps (CSR list per
    landing cell). Same processing order as _geodesic_field_py: identical results."""
    gy, gx = passable.shape
    dist = np.full((gy, gx), np.inf)
    via_j = np.full((gy, gx), -1, np.int64)
    via_i = np.full((gy, gx), -1, np.int64)
    heap = [(0.0, np.int64(0), np.int64(0))]
    heap.pop()
    for j in range(gy):
        for i in range(gx):
            if in_end[j, i]:
                dist[j, i] = 0.0
                heap.append((0.0, np.int64(j), np.int64(i)))
    heapq.heapify(heap)
    sq2 = math.sqrt(2.0)
    sdj = (-1, -1, -1, 0, 0, 1, 1, 1)
    sdi = (-1, 0, 1, -1, 1, -1, 0, 1)
    sc = (sq2, 1.0, sq2, 1.0, 1.0, sq2, 1.0, sq2)
    while len(heap) > 0:
        d, j, i = heapq.heappop(heap)
        if d > dist[j, i]:
            continue
        cid = j * gx + i
        for k in range(link_off[cid], link_off[cid + 1]):
            sj, si = link_sj[k], link_si[k]
            nd = d + link_len[k]
            nd += pen[sj, si]
            if passable[sj, si] and nd < dist[sj, si]:
                dist[sj, si] = nd
                via_j[sj, si] = j
                via_i[sj, si] = i
                heapq.heappush(heap, (nd, sj, si))
        for s in range(8):
            dj, di = sdj[s], sdi[s]
            nj, ni = j + dj, i + di
            if 0 <= nj < gy and 0 <= ni < gx and passable[nj, ni]:
                if dj != 0 and di != 0 and not (passable[j, ni] and passable[nj, i]):
                    continue
                nd = d + sc[s] * cell + pen[nj, ni]
                if nd < dist[nj, ni]:
                    dist[nj, ni] = nd
                    via_j[nj, ni] = -1
                    via_i[nj, ni] = -1
                    heapq.heappush(heap, (nd, nj, ni))
    return dist, via_j, via_i


@njit(cache=True, nogil=True)
def _direction_nb(dist, via_j, via_i):
    """Direction of the path: towards the neighbour nearest the finish, smoothed over 5x5 (wrapped edges, like
    np.roll); start of a jump: towards the landing."""
    gy, gx = dist.shape
    sq2 = math.sqrt(2.0)
    sdj = (-1, -1, -1, 0, 0, 1, 1, 1)
    sdi = (-1, 0, 1, -1, 1, -1, 0, 1)
    sc = (sq2, 1.0, sq2, 1.0, 1.0, sq2, 1.0, sq2)
    vec = np.zeros((gy, gx, 2))
    for j in range(gy):
        for i in range(gx):
            if not math.isfinite(dist[j, i]):
                continue
            best = dist[j, i]
            bx, by = 0.0, 0.0
            for s in range(8):
                nj, ni = j + sdj[s], i + sdi[s]
                if 0 <= nj < gy and 0 <= ni < gx and dist[nj, ni] < best:
                    best = dist[nj, ni]
                    bx, by = sdi[s] / sc[s], sdj[s] / sc[s]
            vec[j, i, 0] = bx
            vec[j, i, 1] = by
    out = np.zeros((gy, gx, 2))
    for j in range(gy):
        for i in range(gx):
            if not math.isfinite(dist[j, i]):
                continue
            sx, sy = 0.0, 0.0
            for dj in range(-2, 3):
                for di in range(-2, 3):
                    jj = (j - dj) % gy
                    ii = (i - di) % gx
                    sx += vec[jj, ii, 0]
                    sy += vec[jj, ii, 1]
            n = math.sqrt(sx * sx + sy * sy)
            if n > 1e-6:
                out[j, i, 0] = sx / max(n, 1e-9)
                out[j, i, 1] = sy / max(n, 1e-9)
            if via_j[j, i] >= 0:
                vx, vy = float(via_i[j, i] - i), float(via_j[j, i] - j)
                n = math.sqrt(vx * vx + vy * vy)
                if n > 0:
                    out[j, i, 0] = vx / n
                    out[j, i, 1] = vy / n
    return out


SMALL_KILL = 16.0      # units: deadly blobs and slivers thinner than this are "small": the tips of the tile diagonals poke out of the death
#                        terrain here and there (a point the hero must not touch, but not a wall: its margins are small, and the
#                        distance fields, whose grid is 32 units, go through it)
SMALL_KILL_MARGIN = 8.0


@njit(cache=True, nogil=True)
def _fill_small_nb(codes, small, reach):
    """The cells of `small` take the code of the nearest cell (along the four axes) that is not deadly."""
    h, w = codes.shape
    out = codes.copy()
    for j in range(h):
        for i in range(w):
            if not small[j, i]:
                continue
            best = reach + 1
            code = CODE_KILL
            for d in range(1, reach + 1):
                if d >= best:
                    break
                if i - d >= 0 and codes[j, i - d] != CODE_KILL:
                    best, code = d, codes[j, i - d]
                elif i + d < w and codes[j, i + d] != CODE_KILL:
                    best, code = d, codes[j, i + d]
                elif j - d >= 0 and codes[j - d, i] != CODE_KILL:
                    best, code = d, codes[j - d, i]
                elif j + d < h and codes[j + d, i] != CODE_KILL:
                    best, code = d, codes[j + d, i]
            out[j, i] = code
    return out


def small_kill_mask(codes, res):
    """The deadly cells that are part of a blob or a strip thinner than SMALL_KILL."""
    kill = codes == CODE_KILL
    k = max(int(SMALL_KILL / 2.0 / res), 1)
    core = kill & ~_any_within(~kill, k)
    return kill & ~_any_within(core, k)


def without_small_kill(codes, res):
    """The codes with the small deadly parts replaced by the ground beside them (for the distance fields' grid)."""
    # Lines of ground one or two samples wide across deadly ground (where the samples fall exactly on the edge of a tile) are no
    # ground: they cut a deadly strip 45 units wide, between two tiles that touch by a corner, into small parts, and the course
    # went through it (DS level 5: the AI stood in front of it for good, 2026-12-23)
    kill = codes == CODE_KILL
    crack = ~kill & ~_any_within(~_any_within(kill, 1), 1)
    if crack.any():
        codes = np.where(crack, CODE_KILL, codes).astype(codes.dtype)
    small = small_kill_mask(codes, res)
    if not small.any():
        return codes
    return _fill_small_nb(codes, small, 2 * max(int(SMALL_KILL / 2.0 / res), 1) + 2)


EDGE_MARGIN = 56.0     # a hero that WALKS keeps this far from deadly ground when it can (the paths of platforms go through the middle)
EDGE_STEP = 8.0
EDGE_WEIGHT = 1.5      # cost, per grid cell entered, of each unit of margin missing (on the ground where one walks)
EDGE_WEIGHT_ICE = 0.5  # ... and on ice (the way through a corridor goes through the middle of it)


def edge_penalty(codes, walk, origin, res, gx, gy, cell):
    """Penalty (gy, gx) of the grid cells where the hero walks (`walk`: (256,) bool by code) and deadly ground is nearer than
    EDGE_MARGIN: EDGE_WEIGHT per unit missing. The way over a platform then goes through the middle of it, and leaves it through
    the middle of the side it leaves by (the corners of an exit are deadly ground: Murloc v6.0 level 6, Crab Slide)."""
    ny, nx = codes.shape
    cx = origin[0] + cell * (np.arange(gx) + 0.5)
    cy = origin[1] + cell * (np.arange(gy) + 0.5)
    ci = np.clip(np.round((cx - origin[0]) / res).astype(int), 0, nx - 1)
    cj = np.clip(np.round((cy - origin[1]) / res).astype(int), 0, ny - 1)
    at = codes[cj[:, None], ci[None, :]]
    weight = walk[at]                 # (256,) weights by code: EDGE_WEIGHT where one walks, EDGE_WEIGHT_ICE on ice, 0 elsewhere
    pen = np.zeros((gy, gx))
    if not weight.any():
        return pen
    kill = codes == CODE_KILL
    steps = int(EDGE_MARGIN / EDGE_STEP)
    for n in range(1, steps + 1):
        near = _any_within(kill, max(int(round(n * EDGE_STEP / res)), 1))
        pen += EDGE_STEP * near[cj[:, None], ci[None, :]]
    return weight * pen


def geodesic_field(codes, origin, res, end_rect, cell=32.0, target=None, links=None, penalty=None, walk=None, extra=None):
    """Distance (in game units) to the finish rectangle, avoiding CODE_KILL.

    target (optional): function (cx (1, gx), cy (gy, 1)) -> mask of the target cells, instead
    of the rectangle (intermediate goals: meteor, throw zone).
    links (optional): jumps [((j, i) start, (j, i) landing, length)] (relief.jump_links); the
    direction of the path of a start cell is then that of the jump.

    Compiled, releases the lock of Python (nogil): the older version (_geodesic_field_py, pure Python,
    ~0.25 s) held the pilot up when it ran in a thread (rescue, going back to the player): no
    decision for 0.2 to 0.3 s, an AI died that way twice (2026-11-08)."""
    ny, nx = codes.shape
    x0, y0 = origin
    width = (nx - 1) * res
    height = (ny - 1) * res
    gx = int(width // cell)
    gy = int(height // cell)
    cx = x0 + cell * (np.arange(gx) + 0.5)
    cy = y0 + cell * (np.arange(gy) + 0.5)
    ci = np.clip(np.round((cx - x0) / res).astype(int), 0, nx - 1)
    cj = np.clip(np.round((cy - y0) / res).astype(int), 0, ny - 1)
    passable = np.ascontiguousarray(codes[cj[:, None], ci[None, :]] != CODE_KILL)
    ex0, ey0, ex1, ey1 = end_rect
    if target is not None:
        in_end = target(cx[None, :], cy[:, None]) & passable
    else:
        in_end = ((cx[None, :] >= ex0 - cell) & (cx[None, :] <= ex1 + cell)
                  & (cy[:, None] >= ey0 - cell) & (cy[:, None] <= ey1 + cell) & passable)
        # A cell of the ring around the rectangle (the region covers whole 32-unit cells) is a target only if the region can
        # be touched from it: the nearest point of the rectangle is not deadly ground. On Clusterfuck level 4 the ice east of
        # the finish was a "target" behind a band of deadly grass 80 units wide: the AIs went there and died, while the way
        # in is from the south, over the ice and the dirt (2026-11-18).
        px = np.clip(cx, ex0, ex1)
        py = np.clip(cy, ey0, ey1)
        pi = np.clip(np.round((px - x0) / res).astype(int), 0, nx - 1)
        pj = np.clip(np.round((py - y0) / res).astype(int), 0, ny - 1)
        in_end &= codes[pj[:, None], pi[None, :]] != CODE_KILL
    in_end = np.ascontiguousarray(in_end)
    links = list(links or [])
    land = np.array([lj * gx + li for _, (lj, li), _ in links], dtype=np.int64)
    order = np.argsort(land, kind="stable")
    link_sj = np.array([links[k][0][0] for k in order], dtype=np.int64)
    link_si = np.array([links[k][0][1] for k in order], dtype=np.int64)
    link_len = np.array([float(links[k][2]) for k in order], dtype=np.float64)
    counts = np.bincount(land, minlength=gy * gx) if len(land) else np.zeros(gy * gx, dtype=np.int64)
    link_off = np.zeros(gy * gx + 1, dtype=np.int64)
    link_off[1:] = np.cumsum(counts[:gy * gx])
    pen = np.zeros((gy, gx)) if penalty is None else np.ascontiguousarray(penalty, dtype=np.float64)
    if walk is not None:
        pen = pen + edge_penalty(codes, walk, origin, res, gx, gy, cell)
    if extra is not None:
        # (a cost by cell centre: spawners.spawn_cost, the band where monsters appear)
        pen = pen + extra(cx[None, :], cy[:, None])
    dist, via_j, via_i = _dijkstra_nb(passable, in_end, float(cell), link_off, link_sj, link_si, link_len, pen)
    direction = _direction_nb(dist, via_j, via_i)
    return dist, direction, (float(x0), float(y0)), float(cell)


def _geodesic_field_py(codes, origin, res, end_rect, cell=32.0, target=None, links=None):
    """Distance (in game units) to the finish rectangle, avoiding CODE_KILL.

    target (optional): function (cx (1, gx), cy (gy, 1)) -> mask of the target cells, instead
    of the rectangle (intermediate goals: meteor, throw zone).
    links (optional): jumps [((j, i) start, (j, i) landing, length)] (relief.jump_links); the
    direction of the path of a start cell is then that of the jump."""
    ny, nx = codes.shape
    x0, y0 = origin
    width = (nx - 1) * res
    height = (ny - 1) * res
    gx = int(width // cell)
    gy = int(height // cell)
    cx = x0 + cell * (np.arange(gx) + 0.5)
    cy = y0 + cell * (np.arange(gy) + 0.5)
    ci = np.clip(np.round((cx - x0) / res).astype(int), 0, nx - 1)
    cj = np.clip(np.round((cy - y0) / res).astype(int), 0, ny - 1)
    passable = codes[cj[:, None], ci[None, :]] != CODE_KILL

    dist = np.full((gy, gx), np.inf)
    ex0, ey0, ex1, ey1 = end_rect
    heap = []
    if target is not None:
        in_end = target(cx[None, :], cy[:, None]) & passable
    else:
        in_end = ((cx[None, :] >= ex0 - cell) & (cx[None, :] <= ex1 + cell)
                  & (cy[:, None] >= ey0 - cell) & (cy[:, None] <= ey1 + cell) & passable)
        # A cell of the ring around the rectangle (the region covers whole 32-unit cells) is a target only if the region can
        # be touched from it: the nearest point of the rectangle is not deadly ground. On Clusterfuck level 4 the ice east of
        # the finish was a "target" behind a band of deadly grass 80 units wide: the AIs went there and died, while the way
        # in is from the south, over the ice and the dirt (2026-11-18).
        px = np.clip(cx, ex0, ex1)
        py = np.clip(cy, ey0, ey1)
        pi = np.clip(np.round((px - x0) / res).astype(int), 0, nx - 1)
        pj = np.clip(np.round((py - y0) / res).astype(int), 0, ny - 1)
        in_end &= codes[pj[:, None], pi[None, :]] != CODE_KILL
    for j, i in zip(*np.nonzero(in_end)):
        dist[j, i] = 0.0
        heap.append((0.0, int(j), int(i)))
    heapq.heapify(heap)
    steps = [(-1, -1, math.sqrt(2)), (-1, 0, 1.0), (-1, 1, math.sqrt(2)), (0, -1, 1.0),
             (0, 1, 1.0), (1, -1, math.sqrt(2)), (1, 0, 1.0), (1, 1, math.sqrt(2))]
    rev = {}
    for (sj, si), (lj, li), length in links or []:
        rev.setdefault((lj, li), []).append((sj, si, length))
    via = {}                    # start cell of a jump -> landing cell kept
    while heap:
        d, j, i = heapq.heappop(heap)
        if d > dist[j, i]:
            continue
        for sj, si, length in rev.get((j, i), ()):
            nd = d + length
            if passable[sj, si] and nd < dist[sj, si]:
                dist[sj, si] = nd
                via[(sj, si)] = (j, i)
                heapq.heappush(heap, (nd, sj, si))
        for dj, di, c in steps:
            nj, ni = j + dj, i + di
            if 0 <= nj < gy and 0 <= ni < gx and passable[nj, ni]:
                # no diagonal corner cutting through a wall
                if dj and di and not (passable[j, ni] and passable[nj, i]):
                    continue
                nd = d + c * cell
                if nd < dist[nj, ni]:
                    dist[nj, ni] = nd
                    via.pop((nj, ni), None)
                    heapq.heappush(heap, (nd, nj, ni))

    # Direction of the path: towards the neighbour nearest the finish, smoothed over 5x5.
    vec = np.zeros((gy, gx, 2))
    finite = np.isfinite(dist)
    for j, i in zip(*np.nonzero(finite)):
        best, bv = dist[j, i], (0.0, 0.0)
        for dj, di, c in steps:
            nj, ni = j + dj, i + di
            if 0 <= nj < gy and 0 <= ni < gx and dist[nj, ni] < best:
                best, bv = dist[nj, ni], (di / c, dj / c)
        vec[j, i] = bv
    smooth = np.zeros_like(vec)
    for dj in range(-2, 3):
        for di in range(-2, 3):
            smooth += np.roll(np.roll(vec, dj, axis=0), di, axis=1)
    norm = np.linalg.norm(smooth, axis=2, keepdims=True)
    direction = np.where(norm > 1e-6, smooth / np.maximum(norm, 1e-9), 0.0)
    direction[~finite] = 0.0
    for (j, i), (lj, li) in via.items():          # start of a jump: towards the landing
        v = np.array([li - i, lj - j], dtype=np.float64)
        n = np.linalg.norm(v)
        if n > 0:
            direction[j, i] = v / n
    return dist, direction, (float(x0), float(y0)), float(cell)
