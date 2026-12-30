"""Computes the levels of the maps of a folder as the companion would (terrain, course, goals), and says which can be played.

    python tools/check_levels.py "<folder of maps>" [--json out.json] [--only name-part]

Per level: the time it takes, whether the course reaches the end (path length finite), the elements not simulated, and the
error if it fails. The levels are kept in data/<map>/ (as build_maps.bat would), so a later game starts at once."""
import argparse
import glob
import json
import math
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slide_ai import DATA_DIR                                          # noqa: E402
from slide_ai.goals import LevelGoals                                  # noqa: E402
from slide_ai.level import load_level                                  # noqa: E402
from slide_ai.mapdata import load_map                                  # noqa: E402


def check_map(path):
    md = load_map(path, DATA_DIR)
    rows = []
    for i in range(len(md.levels)):
        t0 = time.perf_counter()
        row = dict(level=i)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                lv = load_level(path, i, DATA_DIR)
                g = LevelGoals(lv, path, i, DATA_DIR)
                row["path"] = float(lv.path_length) if math.isfinite(lv.path_length) else None
                row["goals"] = bool(g.active) or bool(g.loop)
            except Exception as e:
                row["error"] = "%s: %s" % (type(e).__name__, str(e)[:150])
        row["warnings"] = [str(w.message)[:160] for w in caught if "simul" in str(w.message)]
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    out = {}
    for path in sorted(glob.glob(os.path.join(args.folder, "*.w3[mx]"))):
        name = os.path.basename(path)
        if args.only and args.only.lower() not in name.lower():
            continue
        t0 = time.perf_counter()
        try:
            rows = check_map(path)
        except Exception as e:
            rows = [dict(level=-1, error="%s: %s" % (type(e).__name__, str(e)[:150]))]
        out[name] = rows
        bad = [r for r in rows if r.get("error") or r.get("path") is None]
        print("%-58s %2d levels, %3d s: %s" % (name[:58], len(rows), time.perf_counter() - t0,
              "ok" if not bad else "; ".join("L%d %s" % (r["level"], r.get("error") or "no way to the end") for r in bad)[:200]), flush=True)
        if args.json:
            json.dump(out, open(args.json, "w", encoding="utf8"), indent=1)


if __name__ == "__main__":
    main()
