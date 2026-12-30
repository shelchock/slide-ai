"""Slide AI: AI companions for the "slide" maps of Warcraft III (Max Escape Creation maps).

Nothing here depends on the machine: the Warcraft III documents folder is found at run time, the maps are found by
their name, and everything the program writes goes to the `data/` and `logs/` folders next to it.
"""
import os
import re

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The only data folder: level caches (one sub-folder per map, checked against the content of the map), key calibration.
DATA_DIR = os.environ.get("SLIDE_AI_DATA") or os.path.join(PROJECT_DIR, "data")
CACHE_DIR = DATA_DIR                    # (older name, still used by the modules)
LOG_DIR = os.path.join(PROJECT_DIR, "logs")


def _documents_dirs():
    """Candidate "Documents" folders: the one Windows declares (it follows a redirection to OneDrive or to another
    drive), then the usual places."""
    out = []
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(520)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:     # CSIDL_PERSONAL
            out.append(buf.value)
    except (AttributeError, OSError):
        pass
    home = os.path.expanduser("~")
    out += [os.path.join(home, "OneDrive", "Documents"), os.path.join(home, "Documents")]
    return out


def find_wc3_docs():
    """Documents\\Warcraft III (where the game keeps Maps and CustomMapData). SLIDE_AI_WC3 overrides it."""
    forced = os.environ.get("SLIDE_AI_WC3")
    if forced:
        return forced
    dirs = _documents_dirs()
    for d in dirs:
        p = os.path.join(d, "Warcraft III")
        if os.path.isdir(p):
            return p
    return os.path.join(dirs[0], "Warcraft III")


WC3_DOCS = find_wc3_docs()
CUSTOM_MAP_DATA = os.path.join(WC3_DOCS, "CustomMapData")
BRIDGE_DATA = os.path.join(CUSTOM_MAP_DATA, "slide_ai")
MAPS_ROOT = os.path.join(WC3_DOCS, "Maps")
AI_MAPS_DIR = os.path.join(MAPS_ROOT, "slide_ai")          # where build_maps writes the "... AI python" copies
AI_SUFFIX = " AI python"        # (slide-ai-inmap's maps, which need no companion, end with " AI": never taken for ours)

# Short names of the maps the AIs know well (--map back, bench --scenes impossible): file name without extension.
MAP_NAMES = {
    "murloc": "Murloc Slide 2023-2024_M2_20261002--v2.3.1",
    "back": "Back_This_Originhard_M2_20261002--v2.3.1",
    "impossible": "Impossible_Slide_Vtest_M2_20261002--v2.3.1",
    "invasion": "Back_This_Invasion_M2_20261002--v2.3.1",
    "hardcore": "Hardcore Slide_M2_20261002--v2.3.1",
    "murloc6": "Murloc_Slide_[v6.0]_M2_20261002--v2.3.1",
    "crab": "Crab_Slide_Edit_M2_20261002--v2.3.1",
    "fullskill": "Fullskill_Renewal_M2_20261002--v2.3.1",
    "insane2": "Insane Slide 2_M2_20261002--v2.3.1",
    "performance": "Slide Performance v2.5 M2_M2_20261002--v2.3.1",
    "continental": "Continental Slide v2.3_M2_20261002--v2.3.1",
    "penguin": "Penguin Slide_M2_20261002--v2.3.1",
    "forest": "Back_This_Forest_M2_20261002--v2.3.1",
    "straight": "Back_This_Straight_M2_20261002--v2.3.1",
    "another": "Another Fking Slide_M2_20261002--v2.3.1",
    "tryhard": "TRYHARD_M2_20261002--v2.3.1",
    # played or benched since, every level with a way to the end (2026-11-27): a plain build_maps.bat makes them too
    "alpha": "Alpha Slide v3.4_M2--v2.3.1",
    "anothermurloc": "Another fking Murloc Slide_M2_20261023--v-2.3.1",
    "clusterfuck": "Clusterfuck_M2_20261002--v2.3.1",
    "rerenewal": "Fullskill_Re-Renewal_M2_20261002--v2.3.1",
    "hell": "Hell_of_a_Slide_M2_20261002--v2.3.1",
    "insane": "Insane Slide_M2_20261023--v-2.3.1",
    "ninja": "Ninja Escape v2.1_M2_20261002--v2.3.1",
    "northrend": "Northrend Slide_M2_20261023--v-2.3.1",
    "ogre": "Ogre_Slide_M2_20261002--v2.3.1",
    "standy": "Project_Standy_M2_20261002--v2.3.1",
    "slideproject": "SlideProject_M2_20261002--v2.3.1",
    "slideproject2": "SlideProject_2_M2_20261002--v2.3.1",
    "chaos": "Slide_Chaos_V2_Nomusic_M2_20261002--v2.3.1",
    "straightforward": "Straightforward Slide_M2_20261023--v-2.3.1",
    "garden": "The_Slide_Garden_M2_20261002--v2.3.1",
    "garden2024": "The Slide Garden 2024_M2_20261023--v-2.3.1",
    "troll": "Troll Slide_M2_20261023--v-2.3.1",
    "turtle": "Turtle_Slide_unfin20 (2)_M2_20261002--v2.3.1",
    "yetanother": "Yet Another Murloc Slide_M2_20261023--v-2.3.1",
    "slideme2": "slideme2_v2.1_M2_20261002--v2.3.1",
    "slideme9": "slideme9_v1.3_M2_20261002--v2.3.1",
    "slideme10": "slideme10_v1.3_M2_20261002--v2.3.1",
    "slideme11": "slideme11_M2_20261002--v2.3.1",
    "slideme13": "slideme13_v1.1_M2_20261002--v2.3.1",
    # the community's other maps (2026-12-23: their own triggers are run, slide_ai/mapscript.py)
    "aerial": "Aerial Slide v1.2c_M2--v2.3.1",
    "clowny": "Clowny Slide v1.1_M2_20261002--v2.3.1",
    "crew": "Crew_Slide_v3.0_Final_M2_20261002--v2.3.1",
    "dinosaur": "Dinosaur_Slide_M2_20261002--v2.3.1",
    "doodad": "Doodad_Slide_2.0_Edit_M2_220251219_M2_20261002--v2.3.1",
    "ds": "DS vers. TESTME_M2_20261002--v2.3.1",
    "garden2026": "The Slide Garden 2026_M2_20261023--v-2.3.1",
    "god": "god_slide_v2_M2_20261002--v2.3.1",
    "kitty": "Slide_Kitty_Slide_20251219_M2_20261002--v2.3.1",
    "lava": "Murloc_Slide_lava_version_M2_20261002--v2.3.1",
    "magic": "Slide Is Magic Beta 0.2_M2_20261002--v2.3.1",
    "makesmurloc": "slide_makes_me_murloc_M2_20261002--v2.3.1",
    "murloc2": "MurlocSlide2_M2_20261002--v2.3.1",
    "peon": "Peon-Slide_MEC2_M2_20261002--v2.3.1",
    "rocky": "Rocky_Road_M2_20261002--v2.3.1",
    "zergling": "Zergling Slide v5.3_M2_20261002--v2.3.1",
    "slideme1": "slideme1_m2_M2_20261002--v2.3.1",
    "slideme3": "slideme3_v2.1_M2_20261002--v2.3.1",
    "slideme4": "Slideme4official_M2_20261002--v2.3.1",
    "slideme5": "slideme5_M2_20261002--v2.3.1",
    "slideme6": "slideme6_v1.3_M2_20261002--v2.3.1",
    "slideme8": "slideme8 v1.1_M2_20261002--v2.3.1",
    "slideme12": "slideme12_v1.1_M2_20261002--v2.3.1",
    "slideme14": "slideme14_v1.1_M2_20261002--v2.3.1",
    "slideme15": "slideme15_v1.1_M2_20261002--v2.3.1",
}
MAP_EXTENSIONS = (".w3m", ".w3x")


def map_name(path: str) -> str:
    """Name of a map (key of its data folder): the file name without extension and without the " AI python" of a copy."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[:-len(AI_SUFFIX)] if stem.endswith(AI_SUFFIX) else stem


_found = {}


def is_inmap_copy(stem: str) -> bool:
    """A map of slide-ai-inmap (the AI inside the map; also our own copies made before 2026-12-22): neither an original
    nor a copy for the companion."""
    return stem.endswith(" AI") or " [slide_ai " in stem


def _core_name(stem: str):
    """The name of a map without its MEC export suffix ("_M2_20261002--v2.3.1"), or None when it has none."""
    core = re.sub(r"[_ ]M2(?:[_-].*)?$", "", stem)
    return core if core != stem else None


def find_map(name: str, original: bool = False):
    """Path of the map called `name` (file name without extension) somewhere under Documents\\Warcraft III\\Maps, or
    None. The "... AI python" copy is as good as the original for reading the levels (same script, same terrain), and it is
    the one being played: it is preferred, unless `original` (build_maps needs the untouched map)."""
    key = (name, original)
    if key in _found and os.path.exists(_found[key]):
        return _found[key]
    plain, copy, loose_plain, loose_copy = [], [], [], []
    core = _core_name(name)
    for folder, _, files in os.walk(MAPS_ROOT):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() not in MAP_EXTENSIONS or is_inmap_copy(stem):
                continue
            path = os.path.join(folder, f)
            is_copy = stem.endswith(AI_SUFFIX)
            base = stem[:-len(AI_SUFFIX)] if is_copy else stem
            if base == name:
                (copy if is_copy else plain).append(path)
            elif core is not None and _core_name(base) == core:
                # same map under another export date of the MEC maps ("..._M2_20261023--v-2.3.1")
                (loose_copy if is_copy else loose_plain).append(path)
    # Several files for one map (the same map in two folders, or two exports of it): the newest. Exact name: the file
    # changed last; other export dates: the latest export (its date is in the name), then the file changed last.
    # (an original stored in the folder of the copies is still an original)
    def mtime(p):
        try:
            return os.path.getmtime(p)
        except OSError:
            return 0.0

    def export_date(p):
        m = re.search(r"M2_?(\d{8})", os.path.basename(p))
        return m.group(1) if m else ""

    found = plain if original else (copy + plain)
    if found:
        # (the copy before the original when not `original`: the copies first, newest first, then the originals)
        found = sorted(found, key=lambda p: (os.path.splitext(p)[0].endswith(AI_SUFFIX), mtime(p)), reverse=True)
    else:
        pool = loose_plain if original else (loose_copy + loose_plain)
        found = sorted(pool, key=lambda p: (os.path.splitext(p)[0].endswith(AI_SUFFIX), export_date(p), mtime(p)),
                       reverse=True)
    if not found:
        return None
    same_kind = [p for p in found if os.path.splitext(p)[0].endswith(AI_SUFFIX) ==
                 os.path.splitext(found[0])[0].endswith(AI_SUFFIX)]
    if len(same_kind) > 1:
        DUPLICATES[name] = same_kind       # (build_maps says which one it took)
    _found[key] = found[0]
    return found[0]


DUPLICATES = {}         # map name -> its files when there are several, the one taken first (find_map)


def resolve_map(name_or_path: str, original: bool = False) -> str:
    """A short name (murloc, back, ...), a map name, or the path of a map file -> path of the map file."""
    if not name_or_path:
        name_or_path = "murloc"
    if os.path.isfile(name_or_path):
        return name_or_path
    name = MAP_NAMES.get(name_or_path.lower(), name_or_path)
    path = find_map(name, original)
    if path is None:
        raise FileNotFoundError("map not found under %s: %s" % (MAPS_ROOT, name))
    return path


class _Maps(dict):
    """MAPS["back"] -> path of that map, looked for when asked (older code and the tests use it)."""

    def __missing__(self, key):
        return resolve_map(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except (FileNotFoundError, KeyError):
            return default

    def values(self):
        return [p for p in (self.get(k) for k in MAP_NAMES) if p]


MAPS = _Maps()
DEFAULT_MAP = MAPS.get("murloc") or os.path.join(AI_MAPS_DIR, MAP_NAMES["murloc"] + ".w3m")


def make_env(level_index: int = 0, map_path: str = None, config=None):
    from .env import SlideEnv
    from .level import load_level
    return SlideEnv(load_level(map_path or DEFAULT_MAP, level_index, DATA_DIR), config)


def savez_atomic(path, **arrays):
    """np.savez_compressed that never leaves a half-written file: several processes (the bench runs many games at once)
    may compute and save the same cache file; written to a temporary name, then moved into place."""
    import numpy as np
    tmp = "%s.%d.tmp.npz" % (path[:-4] if path.endswith(".npz") else path, os.getpid())
    np.savez_compressed(tmp, **arrays)
    import time
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:             # (Windows: the file is open in another process, which is reading it)
            time.sleep(0.05)
    try:
        os.remove(tmp)                      # a file is there and in use: it is as good as ours
    except OSError:
        pass


class _Npz(dict):
    @property
    def files(self):
        return list(self.keys())


def load_npz(path):
    """The arrays of a cache file read at once (the file is closed again), or None if it cannot be read (damaged or being
    replaced: it is computed again). np.load is lazy: a damaged member only failed later, where it was used."""
    import numpy as np
    try:
        with np.load(path) as c:
            return _Npz({k: c[k] for k in c.files})
    except Exception:
        return None
