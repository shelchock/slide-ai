"""Compiles the planner once for this computer (numba keeps the result in slide_ai/__pycache__): run at the end of the
installation so that the first game does not wait for it. Needs no map: a small made-up level is enough.

    python tools/warmup.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    t0 = time.perf_counter()
    import numpy as np
    from slide_ai import selftest
    level = selftest.toy_level()
    n = selftest.compile_all(level)
    print("planner ready: %d decisions on a test level, %.0f s" % (n, time.perf_counter() - t0))
    assert np.isfinite(level.path_length)


if __name__ == "__main__":
    main()
