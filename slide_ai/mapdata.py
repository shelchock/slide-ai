"""Reads the data of a Max Escape Creation (MEC) map: levels, monsters, terrain.

MEC maps carry all their game data in a JSON given to
`MEC_core.setGameData("...")` in war3map.lua; the terrain comes from war3map.w3e.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass, field

import numpy as np

from .mpq import MPQArchive

KIND_SLIDE, KIND_DEATH, KIND_WALK, KIND_NONE = 0, 1, 2, 3
_KIND_CODES = {"slide": KIND_SLIDE, "death": KIND_DEATH, "walk": KIND_WALK}


@dataclass
class TerrainType:
    tile_id: str            # code a 4 lettres du sol (ex. "Nice")
    kind: int               # KIND_*
    slide_speed: float = 0.0
    rotation_speed: float = 0.0   # turns per second
    slide_inertia: float = 1.0
    can_turn: bool = True
    walk_speed: float = 522.0
    tolerance_dist: float = 0.0
    time_to_kill: float = 0.0


@dataclass
class MapData:
    name: str
    game_data: dict          # MEC's whole JSON
    ground_tiles: list       # codes of the w3e's grounds, in the order of the indices
    tex: np.ndarray          # (H, W) ground index per terrain vertex
    origin: tuple            # (x, y) du sommet (0, 0)
    terrain_types: list      # TerrainType, in the order of terrainTypesMec
    z: np.ndarray | None = None   # (H, W) height of each vertex (GetLocationZ), None: flat ground
    signature: str = ""      # fingerprint of the map's content (game data + terrain): validates the caches
    hidden: dict = field(default_factory=dict)    # level -> terrain grid the map script paints when that level starts
    scripted: list = field(default_factory=list)  # triggers of the map's own script (slide_ai/scripted.py)
    triggers: dict = field(default_factory=dict)  # ... and all they do, worked out by running them (slide_ai/mapscript.py)

    def for_level(self, index: int) -> "MapData":
        """The map as the game has it while level `index` is played: some maps repaint the whole terrain when a level
        starts (Murloc Slide v6.0, hidden level 8: slide_ai/hidden.py)."""
        tex = self.hidden.get(index)
        if tex is None:
            return self
        cache = self.__dict__.setdefault("_for_level", {})
        if index not in cache:
            cache[index] = dataclasses.replace(self, tex=tex, hidden={})
        return cache[index]

    @property
    def levels(self):
        levels = self.game_data["levels"]
        for lv in levels:                       # (a level without monsters may have no list at all: Kitty Slide)
            lv.setdefault("monsters", [])
        return levels

    def setting(self, key, default):
        """A game setting of MEC (gameData.gameData), with the default value of the map's script."""
        v = self.game_data.get("gameData", {}).get(key)
        return default if v is None else v

    @property
    def vtoto(self) -> bool:
        """USE_VTOTO_SLIDE_LOGIC (true by default): ground read in diamonds; otherwise the native GetTerrainType."""
        return bool(self.setting("USE_VTOTO_SLIDE_LOGIC", True))

    @property
    def gravity(self) -> float:
        """MEC's gravity as in gameData (-45 by default): Gravity.ts applies it to the vertical speed
        every 2 slide steps, multiplied by 2 x 0.0075."""
        return float(self.setting("gravity", -45.0))

    @property
    def can_turn_in_air(self) -> bool:
        return bool(self.setting("CAN_TURN_IN_AIR", False))

    def monster_types(self) -> dict:
        return {mt["label"]: mt for mt in self.game_data["monsterTypes"]}

    def hero_collision_size(self) -> float:
        return float(self.game_data.get("gameData", {}).get("heroBaseCollisionSize", 25))


def _lua_unescape(s: str) -> str:
    out = []
    i = 0
    simple = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
    while i < len(s):
        c = s[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        nxt = s[i + 1]
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
        elif nxt.isdigit():
            digits = re.match(r"\d{1,3}", s[i + 1:]).group(0)
            out.append(chr(int(digits)))
            i += 1 + len(digits)
        else:
            out.append(nxt)
            i += 2
    return "".join(out)


GAME_DATA_MARKER = 'MEC_core.setGameData("'


def game_data_text(lua_source: bytes) -> str:
    """The Lua string literal given to MEC_core.setGameData (still escaped)."""
    text = lua_source.decode("latin1")
    start = text.find(GAME_DATA_MARKER)
    if start < 0:
        raise ValueError("no MEC_core.setGameData in the script: not a MEC map?")
    start += len(GAME_DATA_MARKER)
    return text[start:text.index('")', start)]


def parse_game_data(lua_source: bytes) -> dict:
    json_text = _lua_unescape(game_data_text(lua_source)).encode("latin1").decode("utf8", errors="replace")
    return json.loads(json_text)


def content_signature(lua_source: bytes, w3e: bytes) -> str:
    """Fingerprint of what the levels are computed from: the game data of MEC and the terrain. The same for a map and
    for its "AI" copy (the script added at the end is not part of it); it changes when the map is updated."""
    h = hashlib.sha1()
    h.update(game_data_text(lua_source).encode("latin1"))
    h.update(b"|")
    h.update(w3e)
    return h.hexdigest()[:20]


def parse_w3e(data: bytes):
    if data[:4] != b"W3E!":
        raise ValueError("war3map.w3e invalide")
    version = struct.unpack_from("<i", data, 4)[0]
    p = 9  # magic, version, tileset (1 octet)
    p += 4  # custom tilesets flag
    n_ground = struct.unpack_from("<i", data, p)[0]
    p += 4
    ground = [data[p + 4 * i:p + 4 * i + 4].decode("latin1") for i in range(n_ground)]
    p += 4 * n_ground
    n_cliff = struct.unpack_from("<i", data, p)[0]
    p += 4 + 4 * n_cliff
    width, height = struct.unpack_from("<ii", data, p)
    p += 8
    ox, oy = struct.unpack_from("<ff", data, p)
    p += 8
    point_size = 8 if version >= 12 else 7
    points = np.frombuffer(data[p:p + width * height * point_size], dtype=np.uint8)
    points = points.reshape(height, width, point_size)
    tex = points[:, :, 4] & (0x3F if version >= 12 else 0x0F)
    # Height of the vertex: (ground height - 0x2000) / 4 + (cliff layer - 2) * 128
    ground_h = points[:, :, 0].astype(np.int32) | (points[:, :, 1].astype(np.int32) << 8)
    layer = points[:, :, point_size - 1] & 0x0F
    z = (ground_h - 0x2000) / 4.0 + (layer.astype(np.float64) - 2.0) * 128.0
    return ground, np.ascontiguousarray(tex), (float(ox), float(oy)), np.ascontiguousarray(z, dtype=np.float32)


def _terrain_types(game_data: dict) -> list:
    out = []
    for t in game_data["terrainTypesMec"]:
        kind = _KIND_CODES.get(t.get("kind"), KIND_NONE)
        out.append(TerrainType(
            tile_id=t["terrainTypeId"], kind=kind,
            slide_speed=float(t.get("slideSpeed", 0.0)),
            rotation_speed=float(t.get("rotationSpeed", 0.9549)),
            slide_inertia=float(t.get("slideInertia", 1.0) or 1.0),
            can_turn=bool(t.get("canTurn", True)),
            walk_speed=float(t.get("walkSpeed", 522.0)),
            tolerance_dist=float(t.get("toleranceDist", 0.0)),
            time_to_kill=float(t.get("timeToKill", 0.0)),
        ))
    return out


META_FILE = "meta.json"
_LOADED = {}            # (path, cache_dir) -> ((mtime, size), MapData): a map is read once per run


def _stamp(map_path):
    st = os.stat(map_path)
    return [int(st.st_mtime_ns), int(st.st_size)]


def _read_meta(folder):
    try:
        with open(os.path.join(folder, META_FILE), encoding="utf8") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else None
    except (OSError, ValueError):
        return None


def _write_meta(folder, meta):
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, META_FILE + ".tmp")
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, os.path.join(folder, META_FILE))


def purge_cache(folder):
    """Removes everything computed from a previous version of the map (levels, distance fields, refuges...)."""
    removed = 0
    for name in os.listdir(folder) if os.path.isdir(folder) else []:
        if name.endswith((".npz", ".png")) or name in ("gamedata.json", META_FILE):
            try:
                os.remove(os.path.join(folder, name))
                removed += 1
            except OSError:
                pass
    return removed


def load_map(map_path: str, cache_dir: str | None = None, name: str | None = None) -> MapData:
    """Reads the map (or its cache) and returns its data.

    The cache folder of a map (cache_dir/<name>/) holds everything computed from it. `meta.json` records the fingerprint
    of the content it was computed from (content_signature) and the map files already checked against it (path, date,
    size: an unchanged file is not opened again). A map whose content changed (new version under the same name) empties
    the folder: nothing stale is ever used. `name`: data folder (default: the file name, without the " AI python" of a copy)."""
    from . import map_name
    name = name or map_name(map_path)
    key = (os.path.abspath(map_path), cache_dir)
    stamp = _stamp(map_path)
    hit = _LOADED.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    folder = os.path.join(cache_dir, name) if cache_dir else None
    data = None
    meta = _read_meta(folder) if folder else None
    cached = bool(folder) and all(os.path.exists(os.path.join(folder, f)) for f in ("terrain.npz", "gamedata.json"))
    if cached and meta and meta.get("sources", {}).get(key[0]) == stamp:
        data = _load_cache(folder, name)            # this very file was already checked: no need to open it
        if data is not None:
            data.signature = meta.get("hash", "")
    if data is None:
        archive = MPQArchive(map_path)
        lua = archive.read_file("war3map.lua")
        if lua is None:
            raise ValueError("no war3map.lua: only MEC maps in Lua are handled")
        w3e = archive.read_file("war3map.w3e")
        sig = content_signature(lua, w3e)
        if cached and meta and meta.get("hash") == sig:
            data = _load_cache(folder, name)
        elif cached and meta is None:
            # cache from before the fingerprints: kept if it is exactly what this map gives
            old = _load_cache(folder, name)
            if old is not None:
                ground, tex, origin, z = parse_w3e(w3e)
                if (old.game_data == parse_game_data(lua) and old.ground_tiles == ground
                        and np.array_equal(old.tex, tex) and tuple(old.origin) == tuple(origin)):
                    data = old
        if data is None:
            if folder and os.path.isdir(folder) and purge_cache(folder):
                print("map %s: its content changed, cached levels cleared (they are computed again)" % name)
            game_data = parse_game_data(lua)
            ground, tex, origin, z = parse_w3e(w3e)
            data = MapData(name, game_data, ground, tex, origin, _terrain_types(game_data), z)
            if folder:
                _save_cache(folder, data)
            meta = None
        data.signature = sig
        if folder:
            meta = meta if (meta and meta.get("hash") == sig) else {"hash": sig, "sources": {}}
            meta.setdefault("sources", {})[key[0]] = stamp
            try:
                _write_meta(folder, meta)
            except OSError:
                pass
    if folder and data is not None:
        _attach_hidden(data, folder, map_path)
        _attach_scripted(data, folder, map_path)
        _attach_triggers(data, folder, map_path)
        _attach_killers(data, folder, map_path)
        _mark_mobs(data)
    _LOADED[key] = (stamp, data)
    return data


def _attach_hidden(data: MapData, folder: str, map_path: str):
    """The terrain a level repaints (hidden.py), from the cache of the map or, the first time, from its script."""
    from . import hidden, load_npz, savez_atomic
    meta = _read_meta(folder) or {"hash": data.signature, "sources": {}}
    path = os.path.join(folder, "hidden.npz")
    if meta.get("hidden_v") != hidden.HIDDEN_VERSION:
        archive = MPQArchive(map_path)
        lua = archive.read_file("war3map.lua")
        info = hidden.parse(lua) if lua else None
        tex = None
        if info:
            w3i = archive.read_file("war3map.w3i")
            tex = hidden.build_tex(info, data.game_data, [str(g) for g in data.ground_tiles], data.tex,
                                   hidden.complements_for(lua, w3i))
        if tex is not None:
            savez_atomic(path, level=np.array([info[0]]), tex=tex)
        elif os.path.exists(path):
            os.remove(path)
        meta["hidden_v"] = hidden.HIDDEN_VERSION
        try:
            _write_meta(folder, meta)
        except OSError:
            pass
    c = load_npz(path) if os.path.exists(path) else None
    if c is not None:
        data.hidden = {int(c["level"][0]): c["tex"]}
    for level, tex in hidden.saved_terrains(data.game_data, [str(g) for g in data.ground_tiles], data.tex, data.origin).items():
        data.hidden.setdefault(level, tex)


def _attach_scripted(data: MapData, folder: str, map_path: str):
    """The triggers of the map's own script that repaint the terrain or win (scripted.py), from the cache of the map or, the
    first time, from its script."""
    from . import scripted
    meta = _read_meta(folder) or {"hash": data.signature, "sources": {}}
    path = os.path.join(folder, "scripted.json")
    if meta.get("scripted_v") != scripted.SCRIPTED_VERSION or not os.path.exists(path):
        lua = MPQArchive(map_path).read_file("war3map.lua")
        found = scripted.parse(lua) if lua else []
        with open(path, "w", encoding="utf8") as f:
            json.dump(found, f)
        meta["scripted_v"] = scripted.SCRIPTED_VERSION
        try:
            _write_meta(folder, meta)
        except OSError:
            pass
    try:
        with open(path, encoding="utf8") as f:
            data.scripted = json.load(f)
    except (OSError, ValueError):
        data.scripted = []


def _attach_killers(data, folder: str, map_path: str):
    """The units of the map's script that kill (killers.killer_model), from the cache of the map or, the first time, from its object
    data and its script; those that stand are given to the levels as monsters."""
    from . import killers
    path = os.path.join(folder, "killers.json")
    try:
        with open(path, encoding="utf8") as f:
            got = json.load(f)
    except (OSError, ValueError):
        got = {}
    if got.get("v") != killers.KILLERS_VERSION or got.get("hash") != data.signature:
        arc = MPQArchive(map_path)
        read = lambda n: arc.read_file(n) if arc.has_file(n) else None
        try:
            got = {"v": killers.KILLERS_VERSION, "hash": data.signature,
                   "model": killers.killer_model(read("war3map.lua") or b"", read("war3map.w3u"), read("war3map.w3a"))}
        except ImportError:                    # (no lupa: as before)
            data.killers = {}
            return
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf8") as f:
            json.dump(got, f)
        os.replace(tmp, path)
    data.killers = got["model"]
    if data.killers.get("deliveries"):
        kinds = {t["label"]: t for t in data.game_data["monsterTypes"]}
        for lv in data.levels:
            killers.mark_deliveries(lv, kinds, data.killers)
    if data.killers and not any(t["label"].startswith("_script_") for t in data.game_data["monsterTypes"]):
        data.game_data["monsterTypes"] = list(data.game_data["monsterTypes"]) + killers.killer_monster_types(data.killers)
        for lv in data.levels:
            killers.mark_level(lv, data.killers)


def _mark_mobs(data):
    """What the level reader needs to know of the special monsters (mobs.py): the monster type of a caster's body, and the
    standing monsters that wander (`isWanderable`, in a region flagged "wanderable")."""
    types = {c.get("label"): c for c in data.game_data.get("casterTypes") or []}
    wander = {t["label"] for t in data.game_data["monsterTypes"] if t.get("isWanderable")}
    for lv in data.levels:
        zones = [r for r in lv.get("regions") or [] if "wanderable" in (r.get("flags") or [])]
        for m in lv.get("monsters") or []:
            if m.get("monsterClassName") == "Caster" and "monsterTypeLabel" not in m:
                m["monsterTypeLabel"] = (types.get(m.get("casterTypeLabel")) or {}).get("casterMonsterTypeLabel")
            elif zones and m.get("monsterTypeLabel") in wander and m.get("monsterClassName") == "MonsterNoMove" and any(
                    r["minX"] <= m["x"] <= r["maxX"] and r["minY"] <= m["y"] <= r["maxY"] for r in zones):
                m["_wander"] = True


def _attach_triggers(data: MapData, folder: str, map_path: str):
    """What the map's own triggers do (mapscript.map_model), from the cache of the map or, the first time, by running them (a
    second for most maps, 15 s for the one that has 484 of them)."""
    from . import mapscript
    meta = _read_meta(folder) or {"hash": data.signature, "sources": {}}
    path = os.path.join(folder, "triggers.json")
    if meta.get("triggers_v") != mapscript.MAPSCRIPT_VERSION or not os.path.exists(path):
        lua = MPQArchive(map_path).read_file("war3map.lua")
        try:
            found = mapscript.map_model(lua, data.origin, data.tex.shape) if lua else {}
        except ImportError:                    # (no lupa: the maps that need it are played as before)
            data.triggers = {}
            return
        with open(path, "w", encoding="utf8") as f:
            json.dump(found, f)
        meta["triggers_v"] = mapscript.MAPSCRIPT_VERSION
        try:
            _write_meta(folder, meta)
        except OSError:
            pass
    try:
        with open(path, encoding="utf8") as f:
            data.triggers = json.load(f)
    except (OSError, ValueError):
        data.triggers = {}


def _save_cache(folder: str, data: MapData):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "gamedata.json"), "w", encoding="utf8") as f:
        json.dump(data.game_data, f, ensure_ascii=False, indent=1)
    from . import savez_atomic
    savez_atomic(os.path.join(folder, "terrain.npz"), tex=data.tex, z=data.z,
                        origin=np.array(data.origin), ground=np.array(data.ground_tiles))


def _load_cache(folder: str, name: str) -> MapData | None:
    """None if the cache is from a version without the heights (it is then made again)."""
    with open(os.path.join(folder, "gamedata.json"), encoding="utf8") as f:
        game_data = json.load(f)
    from . import load_npz
    npz = load_npz(os.path.join(folder, "terrain.npz"))
    if npz is None or "z" not in npz.files:
        return None
    return MapData(name, game_data, [str(g) for g in npz["ground"]], npz["tex"],
                   tuple(float(v) for v in npz["origin"]), _terrain_types(game_data), npz["z"])
