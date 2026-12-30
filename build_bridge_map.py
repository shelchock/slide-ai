"""Builds the "... AI python" copy of a map: the same map with the Slide AI script appended (the original is never modified).

    python build_bridge_map.py                     the maps Slide AI knows, wherever they are under Maps
    python build_bridge_map.py --map back          one of them (murloc, back, impossible, invasion, hardcore)
    python build_bridge_map.py "path/to/map.w3m"   any Max Escape Creation map (several paths may be given)

The copies are written to Documents/Warcraft III/Maps/slide_ai/: they show up in the game's list of maps
(Custom game). Warcraft III must be closed (it locks the maps it has open).
"""
import argparse
import os
import re
import sys

from slide_ai import AI_MAPS_DIR, AI_SUFFIX, MAP_NAMES, MAPS_ROOT, map_name, resolve_map
from slide_ai.mpq import MPQArchive, write_archive

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slide_ai", "bridge")
MARKER = b"-- slide_ai: "                          # (first words of bridge/control.lua)
OLD_LABEL = r" \|cff[0-9a-f]{6}(?:AI(?: python)?|\[(?:inmap|module)[^\]]*\])\|r"     # a name already given to a copy


def rename_map(files, suffix):
    """Appends suffix to the map's name (war3map.w3i -> string TRIGSTR_n of war3map.wts)."""
    import re
    import struct
    w3i, wts = files.get("war3map.w3i"), files.get("war3map.wts")
    if not w3i or not wts:
        return
    version = struct.unpack_from("<i", w3i, 0)[0]
    p = 12 + (16 if version >= 27 else 0)
    name = w3i[p:w3i.index(b"\0", p)].decode("utf8", "replace")
    m = re.match(r"TRIGSTR_0*(\d+)", name)
    if not m:
        return
    text = wts.decode("utf8", "replace")
    k = re.search(r"STRING %s\r?\n(?://[^\n]*\n)?\{\r?\n(.*?)\r?\n\}" % m.group(1), text, re.S)
    if k:
        text = text[:k.start(1)] + re.sub(OLD_LABEL, "", k.group(1)) + suffix + text[k.end(1):]
        files["war3map.wts"] = text.encode("utf8")


def without_dev(script):
    """The script (bytes) without what only serves to measure the game (-probe ...): the lines between "-- <dev>" and
    "-- </dev>", and those that end with "-- <dev/>"."""
    script = re.sub(rb"^[ \t]*-- <dev>\n.*?^[ \t]*-- </dev>\n", b"", script, flags=re.S | re.M)
    return re.sub(rb"^.*-- <dev/>\n", b"", script, flags=re.M)


def build(map_path, script_name, out_dir, dev=False):
    src = MPQArchive(map_path)
    files = {}
    for name in src.list_files():
        if name in ("(listfile)", "(attributes)"):
            continue
        data = src.read_file(name)
        if data is not None:
            files[name] = data
    if src.unlisted():
        print("WARNING: %d files of the map have no name in its list of files: they are not in the copy" % src.unlisted())
    lua = files["war3map.lua"]
    if MARKER in lua:
        # an "... AI python" copy (its original is not on this computer): the old script is taken off, the new one put in its place
        i = lua.index(MARKER)
        start = lua.rfind(b"\n", 0, i - 1) + 1          # the line of "=" just before the marker line
        cut = start if lua[start:i].startswith(b"-- ===") else i
        lua = lua[:cut].replace(b"SLIDE_AI_REQUIRE = require\n", b"")
        if MARKER in lua:
            raise ValueError("the map holds two slide_ai scripts")
    stem = map_name(map_path)
    with open(os.path.join(SCRIPTS, script_name + ".lua"), "rb") as f:
        addon = f.read().replace(b"\r\n", b"\n")
    if not dev:
        addon = without_dev(addon)
    # name of the original map: the companion finds it again to load its levels
    addon = addon.replace(b"__SLIDE_AI_MAP__", stem.replace('"', "'").encode("utf8"))
    # tiles of the death terrains of the map (the script tells a revived hero trapped in death terrain)
    from slide_ai.mapdata import parse_game_data
    kinds = parse_game_data(lua)["terrainTypesMec"]
    addon = addon.replace(b"__SLIDE_AI_DEATH_TILES__",
                          ",".join(t["terrainTypeId"] for t in kinds if t.get("kind") == "death").encode("ascii"))
    # what the map's own triggers change (slide_ai/triggers.py): the script tells its state to the companion
    from slide_ai import CACHE_DIR
    from slide_ai.mapdata import load_map
    from slide_ai.triggers import watch_text
    text, which = watch_text(load_map(map_path, CACHE_DIR))
    addon = addon.replace(b"__SLIDE_AI_WATCHES__", text.encode("utf8")).replace(b"__SLIDE_AI_WATCH_LIST__", b"%d" % which)
    from slide_ai.killers import delivered_text, killers_text
    addon = addon.replace(b"__SLIDE_AI_DELIVERED__", delivered_text(load_map(map_path, CACHE_DIR).killers).encode("ascii"))
    addon = addon.replace(b"__SLIDE_AI_KILLERS__", killers_text(load_map(map_path, CACHE_DIR).killers).encode("ascii"))
    # The MEC bundle (get_MEC_core) keeps its `require` local to itself: the script appended here cannot reach MEC's
    # modules (globals, co-op switch). Export it as a global, right before the first helper that follows its definition.
    anchor = b"local function __TS__ArrayAt(self, relativeIndex)"
    if lua.count(anchor) == 1:
        lua = lua.replace(anchor, b"SLIDE_AI_REQUIRE = require\n" + anchor)
    else:
        print("WARNING: bundle anchor not found (%d): the co-op switch will not reach MEC's settings" % lua.count(anchor))
    files["war3map.lua"] = lua.rstrip(b"\n") + b"\n" + addon
    os.makedirs(out_dir, exist_ok=True)
    if script_name == "control":
        rename_map(files, " |cff00ff00AI python|r")      # name shown in the game's list of maps
        out = os.path.join(out_dir, "%s%s%s" % (stem, AI_SUFFIX, os.path.splitext(map_path)[1]))
    else:
        out = os.path.join(out_dir, "%s [slide_ai %s]%s" % (stem, script_name, os.path.splitext(map_path)[1]))
    if os.path.exists(out) and os.path.samefile(out, map_path):
        tmp = out + ".tmp"                  # (rebuilt from itself: written aside, then put in place)
        del src
        write_archive(tmp, files)
        os.replace(tmp, out)
    else:
        write_archive(out, files)
    # read back: every file must be identical
    check = MPQArchive(out)
    for name, data in files.items():
        if check.read_file(name) != data:
            raise RuntimeError("read back differs for " + name)
    return out, len(files)


def remove_older_copies(out):
    """The same map under another export date of the MEC maps ("..._M2_20261002--v2.3.1" and "..._M2_20261023--v-2.3.1")
    must not be there twice in the game's list of maps: the copy just written replaces the ones made from an older export.
    Returns the names removed."""
    from slide_ai import _core_name
    folder, name = os.path.split(out)
    ext = os.path.splitext(name)[1]
    if not name.endswith(AI_SUFFIX + ext):
        return []
    base = name[:-len(AI_SUFFIX + ext)]
    core = _core_name(base)
    removed = []
    if core is None:
        return removed
    for f in os.listdir(folder):
        other = f[:-len(AI_SUFFIX + os.path.splitext(f)[1])] if f.endswith(AI_SUFFIX + os.path.splitext(f)[1]) else None
        if other is not None and f != name and other != base and _core_name(other) == core:
            try:
                os.remove(os.path.join(folder, f))
                removed.append(f)
            except OSError:
                pass            # (Warcraft has it open: the next build removes it)
    return removed


def _low_priority():
    """Worker processes of the computation of the levels: below the normal priority (the computer stays usable)."""
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)       # BELOW_NORMAL_PRIORITY_CLASS
    except (AttributeError, OSError):
        pass


def _prepare_level(job):
    """One level of a map (a worker process)."""
    import warnings
    from slide_ai import DATA_DIR
    from slide_ai.goals import LevelGoals
    from slide_ai.level import load_level
    from slide_ai import refuges
    map_path, i = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lv = load_level(map_path, i, DATA_DIR)
        LevelGoals(lv, map_path, i, DATA_DIR)
        refuges.load(lv, DATA_DIR)
    return i


def prepare_levels(map_path, pool=None):
    """Computes what the companion needs for each level of the map (terrain, distances, meteor goals, refuges) and
    keeps it in data/<map>/: a level computed for the first time takes several seconds, during which the AIs would
    not be piloted. Nothing is computed twice (the folder is emptied when the content of the map changes).
    pool: worker processes (--jobs): the levels are computed side by side."""
    import time
    from slide_ai import DATA_DIR
    from slide_ai.mapdata import load_map
    md = load_map(map_path, DATA_DIR)           # (here, once: it empties the folder of a map whose content changed)
    n = len(md.levels)
    t0 = time.perf_counter()
    jobs = [(map_path, i) for i in range(n)]
    results = pool.imap_unordered(_prepare_level, jobs) if pool is not None and n > 1 else map(_prepare_level, jobs)
    for k, _ in enumerate(results, 1):
        print("\r  levels: %d/%d" % (k, n), end="", flush=True)
    print(" ready (%.0f s)" % (time.perf_counter() - t0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="map files (.w3m / .w3x)")
    parser.add_argument("--map", default=None, help="short name (%s), map name or path" % ", ".join(MAP_NAMES))
    parser.add_argument("--script", default="control", help="script in slide_ai/bridge/ (without .lua)")
    parser.add_argument("--dev", action="store_true", help="keep the measuring commands of the script (-probe ...)")
    parser.add_argument("--no-levels", action="store_true", help="do not compute the levels in advance")
    parser.add_argument("--jobs", type=int, default=2,
                        help="levels computed side by side (processor cores used, at a lower priority; default 2)")
    args = parser.parse_args()
    todo, missing = [], []
    names = ([args.map] if args.map else []) + list(args.paths)
    if not names:
        # the maps Slide AI knows, and every "... AI python" copy already made (a map added with build_maps.bat "<map>" is rebuilt
        # too: 2026-11-18, the 25 maps added that way kept an older script, -ai demo 3 still gave 4 heroes on Troll Slide)
        from slide_ai import _core_name
        names = list(MAP_NAMES)
        known = {_core_name(n) or n for n in MAP_NAMES.values()}
        if os.path.isdir(AI_MAPS_DIR):
            for f in sorted(os.listdir(AI_MAPS_DIR)):
                stem, ext = os.path.splitext(f)
                if ext.lower() in (".w3m", ".w3x") and stem.endswith(AI_SUFFIX):
                    base = map_name(f)
                    if (_core_name(base) or base) not in known:
                        known.add(_core_name(base) or base)
                        names.append(base)
    for name in names:
        try:
            todo.append(resolve_map(name, original=True))
        except FileNotFoundError:
            try:
                todo.append(resolve_map(name))      # no original: its "... AI python" copy, whose script is replaced
                print("no original of %s: rebuilt from its AI copy %s" % (MAP_NAMES.get(name, name), todo[-1]))
            except FileNotFoundError:
                missing.append(MAP_NAMES.get(name, name))
    from slide_ai import DUPLICATES
    for name, paths in DUPLICATES.items():
        if paths[0] in todo:
            print("several files for %s: the newest is used, %s (others: %s)" % (name, paths[0], ", ".join(paths[1:])))
    failed = 0
    pool = None
    if not args.no_levels and args.jobs > 1:
        from multiprocessing import Pool
        pool = Pool(max(1, min(args.jobs, os.cpu_count() or 1)), initializer=_low_priority)
    try:
        for path in todo:
            try:
                out, n = build(path, args.script, AI_MAPS_DIR, args.dev)
                print("map written (%d files, read back OK): %s" % (n, out))
                if args.script == "control":
                    for old in remove_older_copies(out):
                        print("  removed the copy made from an older export of the same map: %s" % old)
                if not args.no_levels:
                    prepare_levels(out, pool)
            except PermissionError:
                failed += 1
                print("CANNOT WRITE the copy of %s: close Warcraft III and try again." % os.path.basename(path))
            except (ValueError, KeyError, OSError) as e:
                failed += 1
                print("FAILED for %s: %s" % (os.path.basename(path), e))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    for name in missing:
        print("not found under %s (skipped): %s" % (MAPS_ROOT, name))
    if not todo:
        print("No map to build. Put the Max Escape Creation maps anywhere under %s, or give their path." % MAPS_ROOT)
    return 1 if failed or not todo else 0


if __name__ == "__main__":
    sys.exit(main())
