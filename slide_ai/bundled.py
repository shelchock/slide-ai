"""Maps delivered with Slide AI (folder maps/ of a release, tools/make_release.py): the "... AI python" maps, ready to play.
The companion copies them to Documents/Warcraft III/Maps/slide_ai/ when it starts, so that a player who received the
archive has nothing to build."""
from __future__ import annotations

import os
import shutil

from . import AI_MAPS_DIR, MAP_EXTENSIONS, PROJECT_DIR

BUNDLED_DIR = os.path.join(PROJECT_DIR, "maps")


def install_bundled_maps(verbose=True) -> int:
    """Copies the delivered maps that are missing in the game's folder (never replaces a map: build_maps may have
    made a newer one). Returns the number of maps copied."""
    if not os.path.isdir(BUNDLED_DIR):
        return 0
    n = 0
    for f in sorted(os.listdir(BUNDLED_DIR)):
        if os.path.splitext(f)[1].lower() not in MAP_EXTENSIONS:
            continue
        target = os.path.join(AI_MAPS_DIR, f)
        if os.path.exists(target):
            continue
        try:
            os.makedirs(AI_MAPS_DIR, exist_ok=True)
            shutil.copyfile(os.path.join(BUNDLED_DIR, f), target)
            n += 1
        except OSError as e:
            if verbose:
                print("could not copy the map %s: %s" % (f, e))
    if n and verbose:
        print("%d map(s) copied to %s (Custom game, folder slide_ai)" % (n, AI_MAPS_DIR))
    return n
