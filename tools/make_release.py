"""Makes the archive to give to other players: dist/SlideAI_<date>.zip

    python tools/make_release.py            the program, the level caches of the known maps, the "... AI python" maps
    python tools/make_release.py --python   the same with the private Python (about 90 MB zipped): nothing to
                                            download on the player's computer, AI_slide.bat starts at once
    python tools/make_release.py --no-maps  without the maps

What is left out: logs, bench results, compiled caches (they are specific to a processor: made again at the first
start), the key calibration (specific to a computer), and in the level caches the paths of the map files they were
checked against (they contain the name of the Windows user).
"""
import argparse
import json
import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TOP_FILES = ["AI_slide.bat", "build_maps.bat", "install.bat", "README.md", "LICENSE", "requirements.txt",
             "piloter.py", "build_bridge_map.py"]
FOLDERS = ["slide_ai", "tools", "docs"]
SKIP_DIRS = {"__pycache__", "logs", "bench_results", "dist", ".git"}


def files_under(folder):
    for base, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if not f.endswith((".pyc", ".nbi", ".nbc", ".tmp")):
                yield os.path.join(base, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", action="store_true", help="include the private Python (python/)")
    ap.add_argument("--no-maps", action="store_true", help="do not include the '... AI python' maps")
    args = ap.parse_args()
    from slide_ai import AI_MAPS_DIR, AI_SUFFIX, DATA_DIR, MAP_EXTENSIONS, MAP_NAMES

    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    name = "SlideAI_%s%s.zip" % (time.strftime("%Y%m%d"), "_with_python" if args.python else "")
    out = os.path.join(ROOT, "dist", name)
    top = "SlideAI/"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in TOP_FILES:
            if os.path.exists(os.path.join(ROOT, f)):
                z.write(os.path.join(ROOT, f), top + f)
                n += 1
        for folder in FOLDERS + (["python"] if args.python else []):
            for path in files_under(os.path.join(ROOT, folder)):
                z.write(path, top + os.path.relpath(path, ROOT).replace(os.sep, "/"))
                n += 1
        # level caches of the known maps (a level not in the cache takes several seconds to compute at its first use)
        for map_name in MAP_NAMES.values():
            folder = os.path.join(DATA_DIR, map_name)
            if not os.path.isdir(folder):
                continue
            for f in sorted(os.listdir(folder)):
                path = os.path.join(folder, f)
                arc = top + "data/%s/%s" % (map_name, f)
                if f == "meta.json":
                    meta = json.load(open(path, encoding="utf8"))
                    z.writestr(arc, json.dumps({"hash": meta.get("hash", ""), "sources": {}}, indent=1))
                elif f.endswith((".npz", ".json")):
                    z.write(path, arc)
                else:
                    continue
                n += 1
        if not args.no_maps and os.path.isdir(AI_MAPS_DIR):
            for f in sorted(os.listdir(AI_MAPS_DIR)):
                stem, ext = os.path.splitext(f)
                if ext.lower() in MAP_EXTENSIONS and stem.endswith(AI_SUFFIX):
                    z.write(os.path.join(AI_MAPS_DIR, f), top + "maps/" + f)
                    n += 1
    print("%s: %d files, %.1f MB" % (out, n, os.path.getsize(out) / 1e6))


if __name__ == "__main__":
    main()
