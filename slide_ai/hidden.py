"""Terrain that the script of a map paints over the whole map when a level starts.

Murloc Slide v6.0 has a hidden level (8): when the player crosses the trigger of level 7 the script repaints every tile of
the playable area (`applyHiddenTerrain`: a table of strings of digits, one digit per tile, each digit a kind of terrain)
and the level 8 is played on that terrain, not on the one of the file of the map. The data exported by MEC knows nothing
of it: the course computed on the terrain of the file ran through ground that is deadly there, and over ice that is not
in the file (the player slid on 3 838 states of a run at positions the file shows as deadly).

Patterns recognised (that of that map, and of the maps made from it):
    MEC_core.onStartLevel(N, onStartHidden)          -- onStartHidden calls applyHiddenTerrain()
    table.insert(terrainStringsHiddenLevel, "2211...")      -- many strings, consumed one character per tile
    function TerrainKindId2TerrainType(id) ... id == 1 then alias = "s" ...
Yet Another Murloc Slide (level 6, the whole map backwards, 2026-11-26): one string, the kinds compared as strings,
the terrain types named by their `label` in the data exported by MEC:
    local hiddenTerrainData ="0000...1112..."
    if(terrainKindId == "0")then alias = "d" ...
The tiles are visited as the script does: rows from the bottom of the playable area, 128 units apart, the characters taken
one after the other from the strings (not row by row). The playable area is the middle of the terrain grid: its side is
the square root of the number of digits. Anything that does not fit is ignored (the map is then used as the file says).

MEC does it too (terrain saves, `terrainSaves` of the exported data: Murloc Slide lava version level 8, Straightforward level 6,
2026-12-23): a terrain captured by the maker, with events that lay it when a level starts (saved_terrains)."""
from __future__ import annotations

import re

import numpy as np

HIDDEN_VERSION = 2          # 2: one string, kinds as strings, types by label (Yet Another Murloc Slide)


def parse(lua_source: bytes):
    """(level, digits, {kind id: alias}) of the repainted level, or None."""
    text = lua_source.decode("latin1")
    start = re.search(r"MEC_core\.onStartLevel\((\d+),\s*onStartHidden\)", text)
    strings = re.findall(r'table\.insert\(terrainStringsHiddenLevel,\s*"(\d*)"\)', text)
    if not strings:
        strings = re.findall(r'hiddenTerrainData\s*=\s*"(\d+)"', text)[:1]
    if not start or not strings:
        return None
    kinds = {int(k): a for k, a in re.findall(r'terrainKindId\s*==\s*"?(\d+)"?\s*\)\s*then\s*alias\s*=\s*"([^"]+)"',
                                              text)}
    if not kinds:
        return None
    return int(start.group(1)), "".join(strings), kinds


def complements_for(lua_source: bytes, w3i):
    """Margins (left, right, bottom, top), in tiles, between the terrain grid and the area the script repaints: none when
    applyHiddenTerrain walks over GetWorldBounds() (Yet Another Murloc Slide: the whole grid, 129 x 129 tiles), else the
    playable area (camera_complements, Murloc Slide v6.0)."""
    text = lua_source.decode("latin1")
    body = re.search(r"function applyHiddenTerrain\(\)(.*?)\n\s*end\s*\n", text, re.S)
    if body and "GetWorldBounds" in body.group(1):
        return 0, 0, 0, 0
    return camera_complements(w3i) if w3i else None


def camera_complements(w3i: bytes):
    """(left, right, bottom, top) margins, in tiles, between the terrain grid and the playable area (war3map.w3i), or
    None. The playable area of Murloc Slide v6.0 is not centred: 6, 6, 4, 8."""
    import struct
    try:
        version = struct.unpack_from("<i", w3i, 0)[0]
        p = 12 + (16 if version >= 28 else 0)
        for _ in range(4):                                   # name, author, description, recommended players
            p = w3i.index(b"\x00", p) + 1
        p += 32                                              # camera bounds
        return struct.unpack_from("<4i", w3i, p)
    except (struct.error, ValueError):
        return None


def build_tex(info, game_data: dict, ground: list, tex: np.ndarray, complements=None):
    """The terrain grid (like `tex`) the level is played on, or None when the pattern does not fit this map.
    complements: margins (left, right, bottom, top) of the playable area; by default centred."""
    level, digits, kinds = info
    if complements is None:
        side = int(round(len(digits) ** 0.5))
        extra = tex.shape[0] - side
        if extra < 0 or extra % 2:
            return None
        complements = (extra // 2,) * 4
    left, right, bottom, top = complements
    width, height = tex.shape[1] - left - right, tex.shape[0] - bottom - top
    if width <= 0 or height <= 0 or width * height > len(digits):
        return None
    tile_index = {}                              # digit -> index in the list of ground tiles of the file
    for kind, alias in kinds.items():
        ids = [t["terrainTypeId"] for t in game_data["terrainTypesMec"] if alias in (t.get("alias"), t.get("label"))]
        if not ids or ids[0] not in ground:
            return None
        tile_index[str(kind)] = ground.index(ids[0])
    grid = np.array([tile_index.get(c, -1) for c in digits[:width * height]], dtype=np.int64).reshape(height, width)
    out = tex.astype(np.int16).copy()
    inner = out[bottom:bottom + height, left:left + width]
    inner[grid >= 0] = grid[grid >= 0]           # (a character that is no kind leaves the tile as it is)
    return out


def saved_terrains(game_data: dict, ground: list, tex: np.ndarray, origin) -> dict:
    """{level: terrain grid} of the terrain saves of MEC laid when a level starts (event "levelStart", action "apply", neither
    delayed nor periodic). They used to be ignored: the AI slid on level 8 of Murloc Slide lava version along the course of the
    terrain of the file, into what is deadly there. The other events (a monster touched, a timer) are in none of the maps known."""
    out = {}
    for save in game_data.get("terrainSaves") or []:
        cap = save.get("capturedTerrain") or []
        w, h = int(save.get("width") or 0), int(save.get("height") or 0)
        for ev in save.get("events") or []:
            cond = ev.get("condition") or {}
            if (cond.get("kind") != "levelStart" or ev.get("action") != "apply" or ev.get("enabled") is False
                    or ev.get("delay") or ev.get("periodicInterval") or ev.get("duration") or not w or len(cap) != w * h):
                continue
            i0 = int(round((save["originX"] - origin[0]) / 128.0))
            j0 = int(round((save["originY"] - origin[1]) / 128.0))
            level = int(cond["levelNum"])
            grid = out.get(level, tex).astype(np.int16).copy()
            index = {t: ground.index(t) for t in set(cap) if t in ground}
            new = np.array([index.get(t, -1) for t in cap], dtype=np.int64).reshape(h, w)
            a, b = max(-j0, 0), max(-i0, 0)                      # (a zone may stick out of the terrain)
            part = new[a:max(grid.shape[0] - j0, 0), b:max(grid.shape[1] - i0, 0)]
            view = grid[j0 + a:j0 + a + part.shape[0], i0 + b:i0 + b + part.shape[1]]
            view[part >= 0] = part[part >= 0]
            if not np.array_equal(grid, tex):                    # (a save of the terrain as the file has it changes nothing)
                out[level] = grid
    return out
