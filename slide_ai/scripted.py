"""Triggers of the map's own script (the World Editor's triggers, not MEC's data): a hero entering a region repaints some
tiles of the terrain, or wins the game.

The Slide Garden, last level (5): it has no finish in MEC's data. A hero entering the strip `Region_001` repaints five
tiles of deadly ground into ice (`SetTerrainTypeBJ(GetRectCenter(...), FourCC("Nice"), -1, size, shape)`), which opens
the way on to the lanes; a hero entering `Region_078`, far away, wins (`CustomVictoryBJ`). The model knew neither: it took
the place furthest from the start for the finish (just past the strip), and the AIs, once there, went round and round
(2026-11-21).

Pattern recognised (GUI triggers converted to Lua):
    gg_rct_NAME = Rect(x0, y0, x1, y1)                                   in CreateRegions
    TriggerRegisterEnterRectSimple(gg_trg_T, gg_rct_NAME)                in InitTrig_T
    function Trig_T_...() ... end                                        the actions (and the functions they call)
        SetTerrainTypeBJ(GetRectCenter(gg_rct_R), FourCC("Tile"), variation, size, shape)
        CustomVictoryBJ(...)
A trigger's conditions are not read (heroes only, a unit type): a hero entering the region fires it, once (each of those
triggers disables itself, or ends the game).
"""
from __future__ import annotations

import re

import numpy as np

SCRIPTED_VERSION = 1

_RECT = re.compile(r"gg_rct_(\w+)\s*=\s*Rect\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")
_ENTER = re.compile(r"TriggerRegisterEnterRectSimple\(\s*gg_trg_(\w+)\s*,\s*gg_rct_(\w+)\s*\)")
_FUNC = re.compile(r"^function\s+(Trig_\w+)\s*\(\)\s*\n(.*?)^end\s*$", re.S | re.M)
_PAINT = re.compile(r'SetTerrainTypeBJ\(\s*GetRectCenter\(\s*gg_rct_(\w+)\s*\)\s*,\s*FourCC\(\s*"(\w{4})"\s*\)\s*,'
                    r'\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)')


def parse(lua_source: bytes) -> list:
    """[{"name", "rect": [x0, y0, x1, y1], "paints": [[x, y, tile, size, shape]], "victory": bool}]: the triggers fired by
    a unit entering a region that repaint the terrain or win the game."""
    text = lua_source.decode("latin1")
    rects = {m.group(1): [float(m.group(k)) for k in range(2, 6)] for m in _RECT.finditer(text)}
    bodies = {m.group(1): m.group(2) for m in _FUNC.finditer(text)}
    out = []
    for m in _ENTER.finditer(text):
        name, region = m.group(1), m.group(2)
        if region not in rects:
            continue
        body = "\n".join(b for f, b in bodies.items() if f.startswith("Trig_%s_" % name))
        paints = []
        for p in _PAINT.finditer(body):
            r = rects.get(p.group(1))
            if r is None:
                continue
            paints.append([0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]), p.group(2), int(p.group(4)), int(p.group(5))])
        victory = "CustomVictoryBJ" in body
        if paints or victory:
            x0, y0, x1, y1 = rects[region]
            out.append({"name": name, "rect": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], "paints": paints,
                        "victory": victory})
    return out


def painted_tex(tex: np.ndarray, origin, ground_tiles: list, paints: list):
    """The terrain grid after the paints [(x, y, tile, size, shape)] (SetTerrainType: the vertex nearest the point and, for
    a size n, those within n - 1 of it: a square (shape 1) or a disc (shape 0)), or None if a tile is not a ground of the
    map (the game cannot paint it either: nothing is changed)."""
    out = tex.copy()
    h, w = tex.shape
    names = [str(g) for g in ground_tiles]
    for x, y, tile, size, shape in paints:
        if tile not in names:
            return None
        g = names.index(tile)
        ci = int(np.floor((x - origin[0]) / 128.0 + 0.5))
        cj = int(np.floor((y - origin[1]) / 128.0 + 0.5))
        r = max(int(size) - 1, 0)
        for dj in range(-r, r + 1):
            for di in range(-r, r + 1):
                if shape == 0 and di * di + dj * dj > r * r:
                    continue
                if 0 <= cj + dj < h and 0 <= ci + di < w:
                    out[cj + dj, ci + di] = g
    return out


def painted_vertices(paint, origin, shape_hw) -> list:
    """The vertices (j, i) of the terrain grid a paint (x, y, tile, size, shape) changes (painted_tex)."""
    x, y, _, size, shape = paint
    ci, cj = int(np.floor((x - origin[0]) / 128.0 + 0.5)), int(np.floor((y - origin[1]) / 128.0 + 0.5))
    r = max(int(size) - 1, 0)
    return [(cj + dj, ci + di) for dj in range(-r, r + 1) for di in range(-r, r + 1)
            if (shape != 0 or di * di + dj * dj <= r * r) and 0 <= cj + dj < shape_hw[0] and 0 <= ci + di < shape_hw[1]]


def inside(rect, x, y) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]
