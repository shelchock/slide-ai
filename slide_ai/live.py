"""Real-time bridge with the game (script bridge/control.lua): reading the state, writing the commands.

The game writes CustomMapData/slide_ai/state_0.txt and state_1.txt in turn, every 60 ms.
The files for the game take the shape of MEC's save files: a JASS line slipped into a
preload file, which puts the command in the icon of an ability, read back by the script.
"""
from __future__ import annotations

import math
import os
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

import json

from . import BRIDGE_DATA, CACHE_DIR, WC3_DOCS

TICK = 0.01
ICON_ABILITY = 1097690227   # FourCC("Amls")

# Compact monster records of the state (line "m", control.lua packMonster): 10 characters per monster, id (3), x (3),
# y (3), facing (1), digits in base 64; x and y offset by 2^17, facing in steps of 5.625 degrees.
MONSTER_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
MONSTER_OFFSET = 131072
_UNPACK = np.full(256, -1, dtype=np.int64)
for _i, _c in enumerate(MONSTER_ALPHABET):
    _UNPACK[ord(_c)] = _i


def pack_monster(mid: int, x: float, y: float, facing: float, id_digits: int = 3) -> str:
    """What control.lua writes for a monster (tests, fake game); id_digits = 4 for a spawned monster (line "n")."""
    ix, iy = int(math.floor(x + 0.5)) + MONSTER_OFFSET, int(math.floor(y + 0.5)) + MONSTER_OFFSET
    f = int(math.floor((facing % 360.0) * 64 / 360.0)) % 64
    a = MONSTER_ALPHABET
    head = "".join(a[(mid >> s) & 63] for s in range(6 * (id_digits - 1), -1, -6))
    return head + "".join(a[(v >> s) & 63] for v in (ix, iy) for s in (12, 6, 0)) + a[f]


def unpack_monsters(text: str, id_digits: int = 3) -> list:
    """Line "m" of the state -> [(id, x, y, facing)]. Records with a character outside the alphabet are dropped.
    id_digits = 4: line "n" (spawned monsters, identified by a handle)."""
    raw = np.frombuffer(text.encode("latin1", "replace"), dtype=np.uint8)
    size = id_digits + 7
    n = len(raw) // size
    if n == 0:
        return []
    v = _UNPACK[raw[:n * size]].reshape(n, size)
    v = v[(v >= 0).all(axis=1)]
    ids = np.zeros(len(v), dtype=np.int64)
    for k in range(id_digits):
        ids = ids * 64 + v[:, k]
    k = id_digits
    x = (v[:, k] * 4096 + v[:, k + 1] * 64 + v[:, k + 2] - MONSTER_OFFSET).astype(np.float64)
    y = (v[:, k + 3] * 4096 + v[:, k + 4] * 64 + v[:, k + 5] - MONSTER_OFFSET).astype(np.float64)
    f = (v[:, k + 6] + 0.5) * (360.0 / 64)
    return list(zip(ids.tolist(), x.tolist(), y.tolist(), f.tolist()))


@dataclass
class GameState:
    tick: int
    x: float
    y: float
    facing: float
    remaining: float
    turn_rate: float
    sliding: bool
    alive: bool
    level: int
    applied_seq: int
    applied_tick: int
    monsters: list = field(default_factory=list)   # (id, x, y, facing)
    recv: float = 0.0       # read time (time.perf_counter)
    session: int = 0        # drawn at random by the game at each game
    cmd_index: int = 1      # number of the next command file the game will read
    reads: int = 0          # commands read by the game since the start
    misses: int = 0         # reads without a file
    spawned: list = field(default_factory=list)    # monsters of the spawners: (handle, x, y, facing)
    shots: list = field(default_factory=list)      # line H: shots of the casters (handle, x, y, facing) (mobs.py)
    killers: list = field(default_factory=list)    # line J: units of the map's script that kill (number, x, y, facing, unit type) (killers.py)
    has_meteor: bool = False    # the hero carries a meteor
    keys: int = 0               # commands received by keys by the game since the start of the game
    applied_target: int = -1    # tick targeted by the last keyboard command applied
    key_margin: int = 0         # lead (ticks) with which the last key command arrived
    texts: int = 0              # of which commands received through the chat box (text channel)
    key_target: int = -1        # slot targeted by the last keyboard command received
    text_chars: int = 0         # characters that arrived in the text box (diagnosis)
    text_sample: str = ""       # the last ones
    key_hits: list = field(default_factory=list)   # events received per candidate key (KEY_CANDIDATES)
    heroes: list = field(default_factory=list)   # [this hero, the other piloted heroes (lines S1, S2...)]
    roles: tuple = (0, 0)       # roles of the keys received by the game (line R): number, checksum
    relay: int = 0              # line RF: this map reads commands in files while no key gets through (1), or files only (2)
    relay_every: float = 0.09   # and one file every so many seconds
    labels: str = ""            # names of the heroes received by the game (line L), separated by commas
    request: dict | None = None  # the players' request (chat -ai, line A): seq, mode, n, roles, own_role, paused, log, skills, map
    fly: float | None = None    # relief (Slide.ts): flight height, vertical speed, lastZ, oldDiffZ
    speed_z: float = 0.0
    last_z: float = 0.0
    old_dz: float = 0.0
    ss_x: float = -99999.0      # static slide (lane) carrying the hero: x1, y1 of its entry (slides.py); -99999: none
    ss_y: float = -99999.0
    blockers: dict | None = None    # line B: clickable monster id -> alive (None: older map, no such line)
    blocker_pos: dict = field(default_factory=dict)     # ... and where it stands (x, y), when the line says
    ground: dict = field(default_factory=dict)      # line G (-probe trace on): hero -> 3 letters (MEC type, native type, final class) at its position
    deaths: list = field(default_factory=list)      # line X: (player id, x, y, cause) of the latest deaths, as the map records them
    impacts: dict | None = None     # line W: mortar monster id -> game time of its last shell (mortars.py)
    gone: set | None = None         # line Z: ids of the monsters of the heroes' levels taken away (None: older map)
    fly_heights: dict = field(default_factory=dict)   # line V: id -> flight height of the flying monsters near the heroes
    speed_cmd: float | None = None      # line SE: slide speed a command of MEC forces on this hero (-se, -ss), or None
    rotation_cmd: float | None = None   # ... and rotation speed (turns a second), or None
    others: list = field(default_factory=list)   # line O: (player id, state) of the other human players (multiplayer)
    follow: dict = field(default_factory=dict)   # line F: AI number -> player id it is asked to follow (-ai follow)
    host_pid: int = -1          # the host's player id (line F), -1: unknown
    saves: list = field(default_factory=list)    # line U: (player id, AI asked for or 0) of the dead who asked for help (-ai save)
    no_cmd: str = ""          # line NC: the game warned that the AIs got no command (when, request, heroes)
    disabled: set | None = None     # line Y: ids of those switched off for a while (a switch: clearMob)
    watch: tuple | None = None      # line C: what the map's own triggers did: (which list, one digit per triggers.watches)
    meteors: list | None = None     # line I: (x, y) of the meteors on the ground (None: older map, no such line)
    perf: tuple | None = None   # measures of the game (line P): pauses > 50 ms, > 100 ms, time of the script,
    #                             of which writing and reading (ms, cumulated), worst pause and worst step (ms, over 1 s)

    @property
    def t(self):
        return self.tick * TICK


def _hero_state(v):
    """Fields of a line S (or S1) -> GameState, or None."""
    if len(v) not in (11, 15, 16, 17, 18, 19, 20, 21, 25, 27):
        return None
    st = GameState(int(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5]),
                   v[6] == "1", v[7] == "1", int(v[8]), int(v[9]), int(v[10]))
    if len(v) >= 15:
        st.session, st.cmd_index, st.reads, st.misses = int(v[11]), int(v[12]), int(v[13]), int(v[14])
    if len(v) >= 16:
        st.has_meteor = v[15] == "1"
    if len(v) >= 17:
        st.keys = int(v[16])
    if len(v) >= 18:
        st.applied_target = int(v[17])
    if len(v) >= 19:
        st.key_margin = int(v[18])
    if len(v) >= 20:
        st.texts = int(v[19])
    if len(v) >= 21:
        st.key_target = int(v[20])
    if len(v) >= 25:
        st.fly, st.speed_z, st.last_z, st.old_dz = float(v[21]), float(v[22]), float(v[23]), float(v[24])
    if len(v) >= 27:
        st.ss_x, st.ss_y = float(v[25]), float(v[26])
    return st


def parse_state(text: str) -> GameState | None:
    """State of the game. st.heroes = [the player's hero, the AIs' heroes]: they share the
    monsters (M, N) and the measures (K, P)."""
    lines = text.split("\n")
    if not lines or not lines[0].startswith("S "):
        return None
    st = _hero_state(lines[0].split()[1:])
    if st is None:
        return None
    st.heroes = [st]
    for line in lines[1:]:
        if line[:1] == "S" and line[1:2].isdigit():     # S1, S2: heroes of the AIs
            other = _hero_state(line.split()[1:])
            if other is not None:
                st.heroes.append(other)
            continue
        if line[:2] == "A ":
            p = line.split()
            if len(p) >= 8 and p[1].isdigit() and p[3].isdigit():
                skills = [5]
                if len(p) >= 9 and p[7].replace(",", "").isdigit():     # (before the map name: a skill 1..5 per hero, the
                    #                                                      host's first; older maps: one for all, or none)
                    skills, p = [int(v) for v in p[7].split(",") if v], p[:7] + p[8:]
                roles = p[4].split(",")
                own = [r[2:] for r in roles if r[:2] == "0:"]           # (demo: the role given to the host's hero)
                st.request = {"seq": int(p[1]), "mode": p[2], "n": int(p[3]), "roles": [r for r in roles if r[:2] != "0:"],
                              "own_role": own[0] if own else None, "paused": p[5] == "1", "log": p[6] == "1",
                              "skills": skills, "map": " ".join(p[7:])}
            continue
        if line[:2] == "L " or line == "L":
            st.labels = line[2:].strip()
            continue
        if line[:2] == "R ":
            p = line.split()
            if len(p) == 3 and p[1].isdigit() and p[2].isdigit():
                st.roles = (int(p[1]), int(p[2]))
            continue
        if line[:3] == "RF ":
            p = line.split()
            st.relay = 2 if p[1] == "2" else 1
            if len(p) > 2:
                st.relay_every = int(p[2]) / 100.0
            continue
        if line[:2] == "K ":
            try:
                st.key_hits = [int(v) for v in line.split()[1:]]
            except ValueError:
                pass
            continue
        if line[:2] == "T ":
            p = line.split()
            if len(p) >= 2 and p[1].isdigit():
                st.text_chars = int(p[1])
                st.text_sample = p[2] if len(p) > 2 else ""
            continue
        if line[:2] == "P ":
            try:
                st.perf = tuple(float(v) for v in line.split()[1:])
            except ValueError:
                pass
            continue
        if line[:3] == "NC ":
            st.no_cmd = line[3:].strip()
            continue
        if line[:1] == "O" and line[1:2] in ("", " "):   # other human players: "O ; player x y facing sliding alive level"
            for part in line[1:].split(";"):
                v = part.split()
                if len(v) == 7:
                    try:
                        o = GameState(st.tick, float(v[1]), float(v[2]), float(v[3]), 0.0, 0.0, v[4] == "1", v[5] == "1",
                                      int(v[6]), -1, -1)
                        st.others.append((int(v[0]), o))
                    except ValueError:
                        pass
            continue
        if line[:2] == "F ":                            # AIs pinned to a player: "F ai player ; ..."
            for part in line[2:].split(";"):
                v = part.split()
                if len(v) == 2:
                    try:
                        if v[0] == "H":
                            st.host_pid = int(v[1])
                            continue
                        st.follow[int(v[0])] = int(v[1])
                    except ValueError:
                        pass
            continue
        if line[:2] == "U ":                            # rescues asked for: "U ; player ai ; ..." (ai 0: any)
            for part in line[2:].split(";"):
                v = part.split()
                if len(v) == 2 and v[0].isdigit() and v[1].isdigit():
                    st.saves.append((int(v[0]), int(v[1])))
            continue
        if line[:2] == "C ":                            # the gates of the map (triggers.watches): "C list digits"
            p = line.split()
            if len(p) == 3 and p[1].isdigit() and p[2].isdigit():
                st.watch = (int(p[1]), [int(c) for c in p[2]])
            continue
        if line[:3] == "SE ":                           # "SE i speed rotation ; ..." (-1: not forced)
            for part in line[3:].split(";"):
                v = part.split()
                if len(v) == 3:
                    try:
                        i, spd, rot = int(v[0]), float(v[1]), float(v[2])
                    except ValueError:
                        continue
                    if 0 <= i < len(st.heroes):
                        st.heroes[i].speed_cmd = spd if spd >= 0 else None
                        st.heroes[i].rotation_cmd = rot if rot >= 0 else None
            continue
        if line[:2] == "V ":                            # flying monsters: "V id height ; id height"
            for part in line[2:].split(";"):
                v = part.split()
                if len(v) == 2:
                    try:
                        st.fly_heights[int(v[0])] = float(v[1])
                    except ValueError:
                        pass
            continue
        if line[:2] == "m ":                            # monsters, compact records
            st.monsters.extend(unpack_monsters(line[2:]))
            continue
        if line[:1] == "I" and line[1:2] in ("", " "):  # meteors still on the ground: "I ; x y ; x y"
            st.meteors = []
            for part in line.split(" ; ")[1:]:
                p = part.split()
                if len(p) == 2:
                    st.meteors.append((float(p[0]), float(p[1])))
            continue
        if line[:1] == "G" and line[1:2] in ("", " "):   # the game's classes of the ground at each hero: "G ; 0 SSS ; 1 SSD"
            for part in line.split(" ; ")[1:]:
                p = part.split()
                if len(p) == 2 and p[0].isdigit() and len(p[1]) == 3:
                    st.ground[int(p[0])] = p[1]
            continue
        if line[:2] == "X ":                            # latest deaths: "X ; id x y cause ; id x y cause"
            for part in line.split(" ; ")[1:]:
                p = part.split(" ", 3)
                if len(p) == 4 and p[0].lstrip("-").isdigit() and p[1].lstrip("-").isdigit() and p[2].lstrip("-").isdigit():
                    st.deaths.append((int(p[0]), int(p[1]), int(p[2]), p[3].strip()))
            continue
        if line[:1] == "W" and line[1:2] in ("", " "):   # last shell of each mortar: "W id tick id tick ..."
            v = [int(u) for u in line[1:].split() if u.lstrip("-").isdigit()]
            st.impacts = {v[i]: v[i + 1] * TICK for i in range(0, len(v) - 1, 2)}
            continue
        if line[:1] in ("Z", "Y") and line[1:2] in ("", " "):   # monsters taken away / switched off: "Z id id ..."
            ids = {int(v) for v in line[1:].split() if v.lstrip("-").isdigit()}
            if line[0] == "Z":
                st.gone = ids
            else:
                st.disabled = ids
            continue
        if line[:2] == "n ":                            # spawned monsters, compact records
            st.spawned.extend(unpack_monsters(line[2:], 4))
            continue
        if line[:1] == "B" and line[1:2] in ("", " "):  # clickable monsters: "B ; id alive ; id alive"
            st.blockers = st.blockers or {}
            for part in line.split(" ; ")[1:]:
                p = part.split()
                if len(p) in (2, 4) and p[0].lstrip("-").isdigit():
                    st.blockers[int(p[0])] = p[1] == "1"
                    if len(p) == 4:
                        st.blocker_pos[int(p[0])] = (float(p[2]), float(p[3]))
            continue
        if line[:2] == "J ":                            # units of the map's script: "J ; number x y facing type"
            for part in line.split(" ; ")[1:]:
                p = part.split()
                if len(p) == 5:
                    st.killers.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), p[4]))
            continue
        if line[:1] not in ("M", "N", "H"):
            continue
        target = st.monsters if line[0] == "M" else st.spawned if line[0] == "N" else st.shots
        for part in line.split(" ; ")[1:]:
            p = part.split()
            if len(p) == 4:
                target.append((int(p[0]), float(p[1]), float(p[2]), float(p[3])))
    for other in st.heroes[1:]:
        other.monsters, other.spawned, other.key_hits, other.perf = st.monsters, st.spawned, st.key_hits, st.perf
        other.shots, other.killers = st.shots, st.killers
        other.blockers, other.blocker_pos = st.blockers, st.blocker_pos
        other.meteors, other.watch = st.meteors, st.watch
        other.gone, other.disabled, other.impacts = st.gone, st.disabled, st.impacts
        other.deaths = st.deaths
        other.ground = st.ground
        other.roles = st.roles
        other.labels = st.labels
        other.request = st.request
        other.heroes = st.heroes
    return st


_PRELOAD = re.compile(r'call Preload\( "(.*?)" \)', re.S)


def read_preload_file(path: str) -> str:
    """Text of a file written by the game (PreloadGenEnd): the strings of its Preload calls."""
    with open(path, encoding="latin1") as f:
        return "".join(_PRELOAD.findall(f.read()))


def icon_file_text(payload: str) -> str:
    """File read by control.lua (Preloader): the text arrives in the icon of an ability."""
    return ("function PreloadFiles takes nothing returns nothing\n\n\tcall PreloadStart()\n"
            '\tcall Preload( "")\ncall BlzSetAbilityIcon(%d,"%s" )\n'
            "\tcall PreloadEnd( 0.0 )\n\nendfunction\n\n" % (ICON_ABILITY, payload))


def roles_payload(vks) -> str:
    """Roles of the keys for control.lua: the r-th key plays the role (r // 4, r % 4)."""
    return "R " + " ".join(str(int(v)) for v in vks)


def roles_checksum(vks) -> int:
    return sum(int(v) * (r + 1) for r, v in enumerate(vks)) % 100000


def parse_roles_file(text: str):
    """What the game would read (for the tests): list of the keys of a command R, or None."""
    import re
    m = re.search(r'BlzSetAbilityIcon\(\d+,"R ([\d ]+)" \)', text)
    return [int(v) for v in m.group(1).split()] if m else None


def command_file_text(seq: int, angle: float, tick: int = -1, keys_from: int | None = None, hero: int = 0) -> str:
    """Command for control.lua: angle to apply at game tick `tick` (at once if -1 or past).
    keys_from: keys accepted from this tick on (-1: refused); None: unchanged (-2).
    hero: 0 the player's hero, k the AI number k."""
    return icon_file_text(command_payload(seq, angle, tick, keys_from, hero))


def command_payload(seq: int, angle: float, tick: int = -1, keys_from: int | None = None, hero: int = 0) -> str:
    if hero:
        extra = " %d %d" % (-2 if keys_from is None else keys_from, hero)
    else:
        extra = "" if keys_from is None else " %d" % keys_from
    return "C %d %.2f %d%s" % (seq, angle, tick, extra)


def parse_command_files(text: str):
    """What the game would read (for the tests): list of (seq, angle, tick, keys_from, hero); a file
    may carry one command per hero, separated by "|"."""
    import re
    m = re.search(r'BlzSetAbilityIcon\(\d+,"([^"]*)" \)', text)
    out = []
    for part in (m.group(1).split("|") if m else []):
        c = re.match(r'\s*C (-?\d+) (-?[\d.]+) ?(-?\d*) ?(-?\d*) ?(-?\d*)', part)
        if c:
            out.append((int(c.group(1)), float(c.group(2)), (int(c.group(3)) if c.group(3) else -1),
                        (int(c.group(4)) if c.group(4) and int(c.group(4)) != -2 else None),
                        (int(c.group(5)) if c.group(5) else 0)))
    return out


def parse_command_file(text: str):
    """First command of the file (seq, angle, tick, keys_from, hero) or None."""
    cmds = parse_command_files(text)
    return cmds[0] if cmds else None


def command_path(folder: str, session: int, index: int) -> str:
    return os.path.join(folder, "cmd_%d_%d.txt" % (session, index))


class FolderWatch:
    """Waits for a change in a folder without touching its files (Windows change notification).

    poll_state used to os.stat() the state files every 5 ms: 200-600 file opens a second in the folder where the game
    writes, each one going through the antivirus filter. The game's writes (PreloadGenEnd) went from 3 ms to 30-45 ms
    in episodes, in multiples of 15.6 ms (a retry/sleep of the game: 2026-11-09, start of the logs, then calm, then
    again); with this, the folder is touched once per state. Without Windows or if the call fails, wait() sleeps."""

    def __init__(self, folder):
        self.handle = None
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.FindFirstChangeNotificationW.restype = ctypes.c_void_p
            k.FindFirstChangeNotificationW.argtypes = [ctypes.c_wchar_p, ctypes.c_int, ctypes.c_uint32]
            k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k.FindNextChangeNotification.argtypes = [ctypes.c_void_p]
            h = k.FindFirstChangeNotificationW(folder, 0, 0x8 | 0x10)       # size | last write
            if h not in (None, ctypes.c_void_p(-1).value):
                self.handle, self._k = h, k
        except Exception:
            self.handle = None

    def wait(self, seconds):
        """Returns when something changed in the folder, or after `seconds` at most."""
        if self.handle is None:
            time.sleep(min(seconds, 0.005))
            return
        try:
            if self._k.WaitForSingleObject(self.handle, int(seconds * 1000)) == 0:
                self._k.FindNextChangeNotification(self.handle)
        except Exception:
            self.handle = None


def not_indexed(folder: str) -> int:
    """Marks the folder and its files "not content indexed" (attrib +I): Windows Search indexes Documents, and it
    followed every rewrite of state_0/state_1 (17 a second), opening them after the game: a file held when the game
    writes it again costs the game a retry of 15.6 ms (2026-12-04: writes of 1.5 ms -> 20-45 ms from 530 s, 6 states/s).
    No administrator rights needed; `attrib -I <folder>` undoes it. Returns how many items were marked."""
    try:
        import ctypes
        k = ctypes.windll.kernel32
    except Exception:
        return 0
    k.GetFileAttributesW.argtypes = [ctypes.c_wchar_p]
    k.GetFileAttributesW.restype = ctypes.c_uint32
    k.SetFileAttributesW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
    NOT_INDEXED, INVALID = 0x2000, 0xFFFFFFFF
    n = 0
    try:
        paths = [folder] + [os.path.join(folder, f) for f in os.listdir(folder)]
    except OSError:
        return 0
    for p in paths:
        a = k.GetFileAttributesW(p)
        if a != INVALID and not a & NOT_INDEXED and k.SetFileAttributesW(p, (a | NOT_INDEXED) & 0xFFFF):
            n += 1
    return n


class DiskProbe:
    """Times a write like the game's (a small file rewritten: open, truncate, write, flush to the disk, close) once a
    second in each folder given, in a thread of its own; take() gives the worst and mean of each since the last call (ms).
    2026-12-04: the game's state writes went from ~1.5 ms to 20-45 ms after a few minutes, for the rest of the game,
    while Ascent recorded the game to the same disk: this tells a slow disk (the probe slow too) from a game slowed
    by something else (the probe fast)."""

    def __init__(self, folders, period=1.0):
        import threading
        self.paths = [os.path.join(f, "disk_probe.txt") for f in folders]
        self.period = period
        self._lock = threading.Lock()
        self._acc = [[0.0, 0.0, 0] for _ in self.paths]         # worst, sum, count
        self._stop = False
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def _run(self):
        data = "x" * 1500 + "\n"
        while not self._stop:
            for i, p in enumerate(self.paths):
                t0 = time.perf_counter()
                try:
                    with open(p, "w") as f:
                        f.write(data)
                        # (the game's PreloadGenEnd flushes the file to the disk (FlushBuffersFile, Process Monitor
                        # 2026-12-04): its slow writes were that flush; without it the probe only timed the cache)
                        f.flush()
                        os.fsync(f.fileno())
                except OSError:
                    continue
                ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    a = self._acc[i]
                    a[0], a[1], a[2] = max(a[0], ms), a[1] + ms, a[2] + 1
            time.sleep(self.period)

    def take(self):
        with self._lock:
            out = [(a[0], a[1] / a[2] if a[2] else 0.0) for a in self._acc]
            self._acc = [[0.0, 0.0, 0] for _ in self.paths]
        return out

    def stop(self):
        self._stop = True


class Bridge:
    """Exchange of files with control.lua.

    Warcraft caches a file already read by Preloader: each command goes into a new
    file cmd_<session>_<n>.txt. The game says which number n it expects; the command is written there.
    (Measured in the game: a missing file is not cached, no use writing ahead. Each
    read costs the game: 50 reads/s made it stutter.)
    """

    AHEAD = 1

    def __init__(self, folder: str = BRIDGE_DATA):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        not_indexed(folder)
        self.state_path = os.path.join(folder, "state_0.txt")
        # the game writes state_0 and state_1 in turn (state.txt: older map, fake game)
        self.state_paths = [os.path.join(folder, n) for n in ("state_0.txt", "state_1.txt", "state.txt")]
        self._mtimes = {}
        self._watch = FolderWatch(folder)
        self._last_session = None
        self._last_mtime = None
        self._last_tick = None
        self._written = {}       # session -> numbers written (to delete them)
        for name in os.listdir(folder):        # commands of a previous game
            if name == "cmd.txt" or (name.startswith("cmd_") and name.endswith((".txt", ".tmp"))):
                try:
                    os.remove(os.path.join(folder, name))
                except OSError:
                    pass

    def poll_state(self, timeout: float = 1.0) -> GameState | None:
        """Waits for a new state: the latest of the state files changed since the last read."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            changed = []
            for p in self.state_paths:
                try:
                    m = os.stat(p).st_mtime_ns
                except FileNotFoundError:
                    continue
                if m != self._mtimes.get(p):
                    changed.append((m, p))
            if changed:
                mtime, path = max(changed)
                # The game has just written this file: let it finish (it will write the next one in the other)
                time.sleep(0.003)
                try:
                    st = parse_state(read_preload_file(path))
                except (OSError, ValueError):
                    st = None
                if st is not None:
                    self.last_state_mtime_ns = mtime      # (serve : ignore the old state of a previous game)
                    for m, p in changed:          # the older ones are no longer to read
                        self._mtimes[p] = m
                    if (self._last_tick is None or st.session != self._last_session
                            or st.tick > self._last_tick):
                        st.recv = time.perf_counter()
                        self._last_tick, self._last_session = st.tick, st.session
                        return st
            # (the folder's change notification wakes us at the game's write; 100 ms at most between two looks)
            self._watch.wait(min(0.1, max(0.0, end - time.perf_counter())))
        return None

    def send(self, seq: int, angle: float, session: int, index: int, tick: int = -1, keys_from=None, hero=0):
        """index: number expected after the last state received. It may lag (the game has already read
        our previous file but not said so yet): the same number is never written twice,
        else the command would be lost (the game has that file cached)."""
        self.write_payload(command_file_text(seq, angle, tick, keys_from, hero), session, index)

    def set_names(self, names, latest, tries=10, wait=1.5, seq=None, quiet=False):
        """Handshake: the AI names, sent by file until the game confirms them (line L of its state). To do before
        the keys (the game no longer reads files once they arrive). `seq`: number of the request being taken (line A
        of the state), appended as "@seq": the game releases the AI heroes it holds still only for the request it is
        on. Without it, a companion restarted by a new request with the same names saw them "confirmed" by the
        previous request, sent nothing, and the AIs stayed held for ever (2026-11-09, 4 restarts in 90 s)."""
        want = ",".join(names) + ("@%d" % seq if seq is not None else "")
        lock = getattr(self, "file_lock", None)
        for _ in range(tries):
            st = latest()
            if st is not None and st.labels == want:
                return True
            if st is not None:
                if lock is not None:
                    with lock:
                        self.write_payload(icon_file_text("L " + want), st.session, st.cmd_index)
                else:
                    self.write_payload(icon_file_text("L " + want), st.session, st.cmd_index)
            t_end = time.perf_counter() + wait
            while time.perf_counter() < t_end:
                st = latest()
                if st is not None and st.labels == want:
                    return True
                time.sleep(0.05)
        if not quiet:
            print("  hero names: no confirmation from the game yet (game paused or chat open? a map not rebuilt?): "
                  "the AIs wait, trying again every 2 s")
        return False

    def message(self, text, st):
        """Message shown in the game (by file: the game reads it when the keys stop)."""
        lock = getattr(self, "file_lock", None)
        payload = icon_file_text("M " + text.replace('"', "'"))
        if lock is not None:
            with lock:
                self.write_payload(payload, st.session, st.cmd_index)
        else:
            self.write_payload(payload, st.session, st.cmd_index)

    def send_hold(self, hero: int, st):
        """The hero waits (stop; lifted by its next command). By file: the game reads it as soon as the
        keys stop (0.3 s), and the pilot sends no more for this hero while it waits."""
        lock = getattr(self, "file_lock", None)
        text = icon_file_text("H %d 1" % hero)
        if lock is not None:
            with lock:
                self.write_payload(text, st.session, st.cmd_index)
        else:
            self.write_payload(text, st.session, st.cmd_index)

    def send_many(self, cmds, session: int, index: int):
        """Several commands (seq, angle, tick, keys_from, hero) in a single file: one read."""
        self.write_payload(icon_file_text("|".join(command_payload(*c) for c in cmds)), session, index)

    def write_payload(self, text, session, index):
        """Writes a file for the game under the next free number."""
        written = self._written.setdefault(session, set())
        if written:
            index = max(index, max(written) + 1)
        for i in range(index, index + self.AHEAD):
            path = command_path(self.folder, session, i)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="latin1") as f:
                f.write(text)
            for _ in range(20):
                try:
                    os.replace(tmp, path)
                    written.add(i)
                    break
                except PermissionError:      # the game may be reading the file
                    time.sleep(0.001)
        for i in [i for i in written if i < index - 4]:     # already read: cleaned up
            try:
                os.remove(command_path(self.folder, session, i))
            except OSError:
                pass
            written.discard(i)


VK_F13 = 0x7C
# Candidate keys (same order as control.lua): number i plays the role (group (i // 4) % 4, value i % 4).
# Groups 0 (A) and 1 (B) shared, 2: final key of hero 0, 3 and up: final key of the AI heroes.
# Measured in the game: one of F13..F24 takes a screenshot in Warcraft -> calibration at the start.
KEY_CANDIDATES = [0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
                  0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F,
                  0x97, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F, 0xE8, 0x0E, 0x0F]
KEYS_CACHE = os.path.join(CACHE_DIR, "keys.json")
try:                                    # (older versions named it touches.json)
    if not os.path.exists(KEYS_CACHE) and os.path.exists(os.path.join(CACHE_DIR, "touches.json")):
        os.replace(os.path.join(CACHE_DIR, "touches.json"), KEYS_CACHE)
except OSError:
    pass
SCREENSHOTS = os.path.join(WC3_DOCS, "Screenshots")


MAX_KEYS = 28             # A and B (8 keys) + 4 per hero slot (the player's, then each AI): 3 AIs = 24 keys, 4 AIs = 28, 5 = 32 (> ~31 usable)
KEYS_VERSION = 4          # 1: 3 groups; 2: fixed roles; 3: roles chosen by Python; 4: up to 20 keys
KEYS_ACCEPTED = (3, 4)    # (16 keys are enough for one AI; 2 AIs need 20: a new calibration)


def key_role(i: int):
    return (i // 4) % 4, i % 4


class WindowKeys:
    """Sends keys to the window of Warcraft III.

    mode "post": messages to the window (PostMessage), even when it is not in front;
    mode "input": simulated keyboard (SendInput), only when Warcraft is in front (else
    the keys would go to another window). Returns False if nothing was sent."""

    TITLES = ("Warcraft III",)

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.user32 = ctypes.windll.user32
        self.hwnd = None
        self.mode = "post"
        self._last_find = 0.0

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

        class _U(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self.KEYBDINPUT, self.INPUT = KEYBDINPUT, INPUT
        self.user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.user32.FindWindowW.restype = wintypes.HWND
        self.user32.GetForegroundWindow.restype = wintypes.HWND

    def window(self):
        if self.hwnd and self.user32.IsWindow(self.hwnd):
            return self.hwnd
        now = time.perf_counter()
        if now - self._last_find < 1.0:
            return None
        self._last_find = now
        self.hwnd = None
        for title in self.TITLES:
            h = self.user32.FindWindowW(None, title)
            if h:
                self.hwnd = h
                break
        return self.hwnd

    def foreground(self):
        h = self.window()
        return bool(h) and self.user32.GetForegroundWindow() == h

    def enter(self):
        """Enter pressed since the last time asked, Warcraft in front: the chat opens (or closes)."""
        return bool(self.user32.GetAsyncKeyState(0x0D) & 0x8001) and self.foreground()

    def __call__(self, kind, data):
        """kind "keys": keys (virtual codes); kind "text": characters (the game's chat box)."""
        h = self.window()
        if not h:
            return False
        u = self.user32
        if kind == "text":
            if self.mode == "post":
                for c in data:
                    u.PostMessageW(h, 0x0102, ord(c), 1)                                  # WM_CHAR
                return True
            if u.GetForegroundWindow() != h:
                return False            # else the letters would go to another window
            events = []
            for c in data:
                vk = u.VkKeyScanW(ord(c)) & 0xFF        # key of this letter (keyboard layout)
                scan = u.MapVirtualKeyW(vk, 0)
                for flags in (0, 0x0002):               # press, then KEYEVENTF_KEYUP
                    inp = self.INPUT(type=1)
                    inp.u.ki = self.KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
                    events.append(inp)
            arr = (self.INPUT * len(events))(*events)
            u.SendInput(len(events), arr, self.ct.sizeof(self.INPUT))
            return True
        vks = data
        if self.mode == "post":
            for vk in vks:
                scan = u.MapVirtualKeyW(vk, 0)
                u.PostMessageW(h, 0x0100, vk, 1 | (scan << 16))                          # WM_KEYDOWN
                u.PostMessageW(h, 0x0101, vk, 1 | (scan << 16) | (1 << 30) | (1 << 31))  # WM_KEYUP
            return True
        if u.GetForegroundWindow() != h:
            return False
        events = []
        for vk in vks:
            scan = u.MapVirtualKeyW(vk, 0)
            for flags in (0, 0x0002):           # press, then KEYEVENTF_KEYUP
                inp = self.INPUT(type=1)
                inp.u.ki = self.KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
                events.append(inp)
        arr = (self.INPUT * len(events))(*events)
        u.SendInput(len(events), arr, self.ct.sizeof(self.INPUT))
        return True


TEXT_DIGITS = "bcdfgijklnuvxy"     # base 14, without Warcraft's usual shortcuts (A M S H P O Q W E R T)


def text_command(direction: int, tick: int) -> str:
    """Command for the game's text box: 6 letters (direction * 65536 + tick modulo 65536, in
    base 14) then "z"."""
    v = direction * 65536 + tick % 65536
    word = ""
    for _ in range(6):
        word = TEXT_DIGITS[v % 14] + word
        v //= 14
    return word + "z"


class KeyBridge(Bridge):
    """Commands without files: each read of a file by Preloader costs the game ~38 ms and made it
    stutter.

    Channel "text" (preferred): characters sent to an invisible text box of the game (control.lua,
    readTextBox). Read locally: no synchronisation, no queue of Warcraft. Command =
    text_command (letters). Try 1: WM_CHAR messages; try 2: real letter keys, simulated
    (Warcraft may read the keyboard as "raw input", which does not see WM_CHAR).

    Channel "keys" (backup): keys F13..F24 (control.lua, setupKeys), synchronised by Warcraft
    (packets of ~0.2 s, a variable delay that dropped out twice after a death).

    A command = four keys F13..F24: A(d1) B(d2) A(d3) C(d4), with direction = d1*4 + d2 and
    slot = d3*4 + d4 (number of the tick aimed at / 9, modulo 16). Measured in the game: Warcraft synchronises the
    keyboard events and delivers them by packets (~0.2 s), with a variable delay (0.1 s, and once 1.2 s
    at once). The command therefore leaves at once, with its slot; the game applies it exactly at the
    tick aimed at if it receives it before. The delays measured (applied after the tick aimed at) make
    the pilot's lead grow (`lead`, up to max_lead).

    Order of the tries: keys by messages to the window, then by the simulated keyboard (Warcraft in front).
    The files serve to start (roles of the keys, handshake), and while no key gets through (by_files).
    Waiting standing: two keys, B then the hero's final key (send_hold).
    """

    TRY_KEYS = 25            # commands sent without an answer before changing the method
    GRID, SLOTS = 9, 16
    late_tolerance = 0.005
    max_lead = 0.95          # the slot is given modulo 16 x 0.09 s; the game accepts up to +1.08 s
    start_lead = 0.3
    RECENT = 0.35            # s: the text channel is "alive" if a command arrived since
    EXPECT = 0.45            # s: a key sent normally arrives in less than 0.45 s
    lead_gain, lead_step, lead_decay = 1.0, 0.02, 0.0001     # a careful lead: a late command costs a lot

    def __init__(self, folder: str = BRIDGE_DATA, post=None, verbose=True, text=False):
        super().__init__(folder)
        self.post = post if post is not None else WindowKeys()
        # key used for each role (group, value): F13..F24 by default, replaced by the calibration
        self._set_roles(KEY_CANDIDATES[:16])            # replaced by the calibration
        self.screenshots_dir = SCREENSHOTS
        self.keys_cache = KEYS_CACHE
        self.verbose = verbose
        self.lock = threading.Lock()
        self.file_lock = threading.Lock()
        # The keys of a command must reach the game in one piece. Commands are sent by the main thread, but "hold"
        # (2 keys) is sent by the planning threads, one per AI: two holds at the same time could interleave (B B f1 f2:
        # the second hold is lost and never sent again). One lock for every key sequence.
        self.key_lock = threading.Lock()
        self.base = None            # keys already received by the game when starting
        self.game_keys = None
        self.tick_seq = {}          # (hero, target tick) -> seq (keyboard commands)
        self.tick_cmd = {}          # (hero, target tick) -> (seq, angle)
        self.last_state = None
        self.tried = 0              # commands sent with the current method without an answer
        self.use_keys = True
        # Text channel off: in the game, the text box never received the keyboard (0 characters), and
        # the simulated letters went off as shortcuts of the map (camera lock).
        self.channel = "text" if text else "keys"
        self.last_dir = None
        self.stats = {"keys": 0, "files": 0, "skipped": 0, "text": 0}
        self.post_times = []        # moments the last key commands were sent
        self.margins = []           # lead (s) with which the last commands arrived
        self.leads = {}             # (hero, target tick) -> the lead the command was decided with (HeroPilot.commit)
        self.needs = []             # lead (s) the last commands would have needed to arrive just in time
        self.stalled = False        # no key received any more (chat open...): said
        self.chat_until = 0.0       # Enter was pressed in the game: files until then, whatever the keys do
        self.silent = False         # ... seen sooner: the commands go by files meanwhile (by_files)
        self.relay_queue, self.relay_thread, self.enter_thread = [], None, None
        self.relay_lock, self.relay_wake = threading.Lock(), threading.Event()
        self._no_keys_said = False
        self._hero_keys = {}        # hero -> (slot, lead) of its last keyboard command received
        self._margin_keys = None
        self.last_increase = None   # last moment the number of keys received grew

    MARGIN_SAFETY = 0.08     # s: margin kept on the latest commands
    old_lead = False         # (bench: the rule of before 2026-12-30)

    @property
    def min_lead(self):
        # text: read by the game at the next frame; keys: at best ~0.1 s after sending; files: one every 0.09 s
        return 0.06 if self.channel == "text" else self.FILES_LEAD if self.relaying else 0.15

    def recent(self):
        """The game received a command (text or keys) less than RECENT seconds ago."""
        return (self.confirmed() and self.last_increase is not None
                and time.perf_counter() - self.last_increase < self.RECENT)

    def note_margin(self, hero, target, margin):
        """A command of `hero` aimed at tick `target` arrived `margin` s before it. Kept: the lead it needed, that is the one it
        was decided with less this margin. The margins alone say nothing once the lead has changed: after a late command raised
        it to 0.95 s, the older margins kept it there until 60 new commands had come, 6 s with one AI on the ice (game of
        2026-12-29, after each message typed in the chat)."""
        self.margins = self.margins[-59:] + [margin]
        lead = self.leads.get((hero, target))
        if lead is not None:
            self.needs = self.needs[-59:] + [lead - margin]

    def lead_excess(self, lead=None):
        """Lead in excess (s): all but the latest 5 % of the commands needed less than this, MARGIN_SAFETY included. The pilot
        then reduces its lead (it decides later, fresher)."""
        if lead is None or self.old_lead:
            m = self.margins
            return max(0.0, sorted(m)[len(m) // 20] - self.MARGIN_SAFETY) if len(m) >= 20 else 0.0
        n = self.needs
        return max(0.0, lead - sorted(n)[len(n) - 1 - len(n) // 20] - self.MARGIN_SAFETY) if len(n) >= 20 else 0.0

    def _say(self, text):
        if self.verbose:
            print("  " + text)

    def confirmed(self):
        """The game received at least one key command with the current method."""
        return self.game_keys is not None and self.base is not None and self.game_keys > self.base

    # Relay by files (2026-12-30). While the chat is open, or Warcraft behind another window, no key reaches the game: the AIs
    # were left 1 to 10 s without a command in the games of 2026-12-29. The commands then go by files as well (own.relay in
    # control.lua reads them and sends them to every computer), until the keys come through again. Bench of that
    # evening's silences (Impossible Slide levels 1 and 2, 16 games): 15 deaths in them with the keys alone, 1 with the files.
    # A silence: no key received for RELAY_LATE + 0.1 s with commands sent RELAY_LATE ago and still not there; sooner where they usually
    # take less. Enter pressed in Warcraft (the chat opens): files at once, for CHAT_HINT.
    RELAY_LATE = 0.2
    CHAT_HINT = 0.5
    FILES_LEAD = 0.25

    def _usual(self):
        """The time a command takes to reach the game (s), RELAY_LATE at most."""
        n = sorted(self.needs)
        return min(self.RELAY_LATE, max(0.1, n[len(n) - 1 - len(n) // 20])) if len(n) >= 20 else self.RELAY_LATE

    def _again(self, st):
        """The commands sent and still to come, by files: the keys may have been lost on the way."""
        for (h, tick), (seq, angle) in sorted(self.tick_cmd.items(), key=lambda c: c[0][1]):
            if tick >= st.tick:
                self._relay(h, command_payload(seq, angle, tick, None, h))

    def by_files(self):
        """The keys do not get through now: the commands go by files too."""
        st = self.last_state
        if st is None or not st.relay or not self.confirmed():
            return False
        if st.relay == 2:
            return True
        front = getattr(self.post, "foreground", None)
        if front is not None and self.post.mode == "input" and not front():
            return True
        if self.enter_thread is None and hasattr(self.post, "enter"):
            self.enter_thread = threading.Thread(target=self._enter_loop, daemon=True)
            self.enter_thread.start()
        return self.silent or time.perf_counter() < self.chat_until

    @property
    def relaying(self):
        """The commands go by files now: decided FILES_LEAD ahead at least. Those sent just before the chat opened arrived with
        0 to 10 ms to spare in the game (2026-12-30), and one in ten too late."""
        return self.last_state is not None and self.by_files()

    def _enter_loop(self):
        """Watches Enter (the chat): what was sent and is still to come leaves at once by files."""
        while True:
            time.sleep(0.008)
            if self.post.enter():
                now = time.perf_counter()
                again, self.chat_until = now > self.chat_until and not self.silent, now + self.CHAT_HINT
                if again and self.last_state is not None and self.last_state.relay == 1:
                    with self.lock:
                        self._again(self.last_state)

    def _relay(self, hero, payload):
        with self.relay_lock:
            self.relay_queue.append((hero, payload))
            if self.relay_thread is None:
                self.relay_thread = threading.Thread(target=self._relay_loop, daemon=True)
                self.relay_thread.start()
        self.relay_wake.set()

    def _relay_loop(self):
        """Writes what waits, all the heroes in one file, one file every relay_every at most (a file read costs the game 20 ms)."""
        while True:
            self.relay_wake.wait()
            self.relay_wake.clear()
            time.sleep(0.004)                       # (the commands of the other heroes, decided at the same moment)
            st = self.last_state
            written = self._written.get(st.session)
            if written and max(written) - st.cmd_index >= 4:
                time.sleep(0.03)                    # the game does not read them (paused...): the newest will do
                with self.relay_lock:
                    self.relay_queue = self._newest(self.relay_queue)
                    if self.relay_queue:
                        self.relay_wake.set()
                continue
            with self.relay_lock:
                queue, self.relay_queue = self._newest(self.relay_queue), []
            if queue:
                with self.file_lock:
                    self.write_payload(icon_file_text("|".join(p for _, p in queue)), st.session, st.cmd_index)
                self.stats["files"] += 1
                time.sleep(max(st.relay_every - 0.004, 0.01))

    @staticmethod
    def _newest(queue):
        """The last two commands of each hero, in order."""
        n, out = {}, []
        for hero, p in reversed(queue):
            n[hero] = n.get(hero, 0) + 1
            if n[hero] <= 2:
                out.append((hero, p))
        return out[::-1]

    def poll_state(self, timeout: float = 1.0):
        st = super().poll_state(timeout)
        if st is None:
            return None
        with self.lock:
            self.game_keys = st.keys
            self.last_state = st
            if self.base is None:
                self.base = st.keys
            if (st.keys, st.reads) != self._margin_keys and self.confirmed():
                self._margin_keys = (st.keys, st.reads)
                # on time: the slot actually sent (not a slot shifted by one round of
                # 1.44 s by a long delay) and arrival before that slot. Each hero has its line (S, S1):
                # the one whose last command received changed is judged (the counter is shared).
                for h, hs in enumerate(st.heroes or [st]):
                    mark = (hs.key_target, hs.key_margin)
                    if hs.key_target < 0 or self._hero_keys.get(h) == mark:
                        continue
                    self._hero_keys[h] = mark
                    self.note_margin(h, hs.key_target, hs.key_margin * TICK)
            if self.game_keys != getattr(self, "_prev_keys", None):
                self.last_increase = st.recv
                self._prev_keys = self.game_keys
            if self.confirmed():
                self.tried = 0
            if self.confirmed() and self.channel == "keys":
                # The keys no longer arrive (chat open with Enter, Warcraft in the background...): the files take over
                usual = self._usual()
                late = [p for p in self.post_times if self.last_increase < p < st.recv - usual]
                silent = len(late) >= 2 and st.recv - self.last_increase > usual + 0.5 * self.RELAY_LATE
                if silent and not self.silent and st.relay:
                    self._again(st)
                self.silent = silent
                waiting = [p for p in self.post_times if self.last_increase < p < st.recv - self.EXPECT]
                stalled = len(waiting) >= 3 and st.recv - self.last_increase > self.EXPECT + 0.15
                if stalled and not self.stalled:
                    self._say("keys: nothing received by the game any more (chat open?); " + (
                        "commands by files meanwhile" if st.relay else "the AIs are no longer piloted"))
                elif self.stalled and not stalled:
                    self._say("keys: received again" + (" (no more files)" if st.relay else ""))
                self.stalled = stalled
            for h, hs in enumerate(st.heroes[1:], 1):   # heroes of the AIs: key command found again
                if hs.applied_seq == -2:
                    hs.applied_seq = self.tick_seq.get((h, hs.applied_target), -1)
            if st.applied_seq == -2:                  # keyboard command: found by its slot
                st.applied_seq = self.tick_seq.get((0, st.applied_target), -1)
        return st

    def send(self, seq: int, angle: float, session: int, index: int, tick: int = -1, hero: int = 0):
        """hero: 0 the player's hero, k the AI number k. By keys, and by files too while the keys do not get through. Returns
        False if it did not leave."""
        if not self.use_keys or tick < 0 or (2 + hero, 0) not in self.role_vk:
            if not self._no_keys_said:
                self._no_keys_said = True
                self._say("keys: no key for hero %d; commands dropped" % (hero + 1))
            return False
        relayed = self.by_files()
        if relayed:
            self._relay(hero, command_payload(seq, angle, tick, None, hero))
            if self.last_state.relay == 2:
                return None
        if angle < 0:
            # STOP (walking hero): B, A(slot // 4), final key (slot % 4): a command without direction, scheduled at its
            # tick like the others
            slot = (tick // self.GRID) % self.SLOTS
            r = self.role_vk
            with self.key_lock:
                ok = self.post("keys", [r[(1, 0)], r[(0, slot // 4)], r[(2 + hero, slot % 4)]])
            if not ok:
                return None if relayed else False
            with self.lock:
                self.tick_seq[(hero, tick)] = seq
                self.tick_cmd[(hero, tick)] = (seq, angle)
                self.post_times = self.post_times[-30:] + [time.perf_counter()]
            self.stats["keys"] += 1
            return None
        d = int(round(angle / 22.5)) % 16
        if self.channel == "text":
            ok = self.post("text", text_command(d, tick))
        else:
            slot = (tick // self.GRID) % self.SLOTS
            r = self.role_vk
            with self.key_lock:
                ok = self.post("keys", [r[(0, d // 4)], r[(1, d % 4)], r[(0, slot // 4)], r[(2 + hero, slot % 4)]])
        if not ok:
            self.last_dir = None
            return None if relayed else False
        with self.lock:
            self.tick_seq[(hero, tick)] = seq
            self.tick_cmd[(hero, tick)] = (seq, angle)
            self.post_times = self.post_times[-30:] + [time.perf_counter()]
            for old in [k for k in self.tick_seq if k[1] < tick - 600]:
                del self.tick_seq[old]
                self.tick_cmd.pop(old, None)
            for old in [k for k in self.leads if k[1] < tick - 600]:
                del self.leads[old]
            self.tried += 1
            stuck = self.tried >= self.TRY_KEYS
        self.stats["text" if self.channel == "text" else "keys"] += 1
        self.last_dir = d
        if stuck:
            self._switch()
        return None

    def send_hold(self, hero: int, st):
        """The hero waits standing (stop order; lifted by its next command): two keys, B then the hero's
        final key (a command always starts with A)."""
        r = self.role_vk
        if not self.use_keys or (2 + hero, 1) not in r or (1, 1) not in r:
            return False
        if self.by_files():
            self._relay(hero, "H %d 1" % hero)
            if self.last_state.relay == 2:
                return True
        with self.key_lock:
            return self.post("keys", [r[(1, 1)], r[(2 + hero, 1)]])

    def calibrate(self, latest, force=False, per_key=1.2, need=16):
        """Tries each candidate key (two presses): does the game receive it (line K) and does it
        take a screenshot (a new file in Screenshots)? Keeps, for each role, a key received
        without a screenshot. Result kept in data/keys.json (done again with --calibrate)."""
        # A failed attempt (the game busy creating the heroes, no confirmation) used to leave the keys off for the whole
        # life of the companion: every later request ran with "commands: 0/s" (2026-11-10).
        self.use_keys, self._no_keys_said = True, False
        if not force and os.path.exists(self.keys_cache):
            try:
                c = json.load(open(self.keys_cache))
                if c.get("version") not in KEYS_ACCEPTED:
                    raise ValueError("calibration of a previous version")
                if len(c["keys"]) < need and not c.get("max_found"):
                    raise ValueError("not enough keys remembered")
                self._set_roles(c["keys"])
                if hasattr(self.post, "mode"):
                    self.post.mode = c.get("mode", "post")
                self._say("keys: %s (calibration remembered; run piloter.py --calibrate to redo it)" %
                          " ".join("%X" % v for v in c["keys"]))
                return self.push_roles(latest)
            except (OSError, ValueError, KeyError):
                pass

        def shots():
            try:
                return set(os.listdir(self.screenshots_dir))
            except OSError:
                return set()

        st, t_end = None, time.perf_counter() + 10.0
        while st is None or not st.key_hits:
            if time.perf_counter() > t_end:
                self._say("keys: no K line in the state (map to rebuild?); F13..F24 by default")
                return False
            st = latest()
            time.sleep(0.1)
        self._say("keys: calibration (%d keys, ~%.0f s). Keep Warcraft in the foreground, the hero "
                  "standing still on walkable ground; the camera may move." % (
                      len(KEY_CANDIDATES), len(KEY_CANDIDATES) * per_key + 5))
        try:
            self.message("key calibration (~%.0f s, only once): keep Warcraft in the foreground."
                         % (len(KEY_CANDIDATES) * per_key + 5), st)
            time.sleep(0.5)
        except OSError:
            pass
        modes = ["post", "input"] if hasattr(self.post, "mode") else [None]
        good, shot, received = {}, set(), []
        for mode in modes:
            if mode is not None:
                self.post.mode = mode
            for i, vk in enumerate(KEY_CANDIDATES):
                before = latest().key_hits
                before_shots = shots()
                t0 = time.perf_counter()
                sent = False
                for _ in range(2):
                    sent = self.post("keys", [vk]) or sent
                    time.sleep(0.2)
                while time.perf_counter() - t0 < per_key:
                    time.sleep(0.05)
                after = latest().key_hits
                got = sent and i < len(after) and i < len(before) and after[i] > before[i]
                if shots() - before_shots:
                    # the screenshot may come late: the previous key is suspect too
                    shot.add(vk)
                    if i > 0:
                        shot.add(KEY_CANDIDATES[i - 1])
                    self._say("keys: screenshot after %X" % vk)
                if got:
                    received.append(i)
            if received:
                break
            if mode == "post":
                self._say("keys: none received by messages; trying simulated keyboard (Warcraft in the foreground)")
        # the first MAX_KEYS keys received without a screenshot: roles A, B, then the final key of each hero (0, 1, 2, 3)
        safe = [KEY_CANDIDATES[i] for i in received if KEY_CANDIDATES[i] not in shot][:MAX_KEYS]
        good = {(r // 4, r % 4): vk for r, vk in enumerate(safe)}
        roles = {(g, v) for g in range(3) for v in range(4)}       # required (one hero)
        missing = roles - set(good)
        duel_missing = {(g, v) for g in range(3, max(4, need // 4)) for v in range(4)} - set(good)   # AIs asked
        if not missing:
            # check: the 12 keys kept, played again, must take no screenshot
            before_shots = shots()
            for vk in good.values():
                self.post("keys", [vk])                    # (a single key does not make a command)
                time.sleep(0.25)
            time.sleep(2.0)
            if shots() - before_shots:
                self._say("keys: screenshot during the check; AIs not piloted "
                          "(run piloter.py --calibrate to retry)")
                missing = roles
        with self.lock:
            self.base = latest().keys
        if missing:
            self._say("keys: not enough safe keys (%d of 12); AIs not piloted" % len(safe))
            self.use_keys = False
            return False
        self._set_roles(safe)
        if not self.push_roles(latest):
            return False
        mode = getattr(self.post, "mode", None)
        try:
            json.dump({"version": KEYS_VERSION, "mode": mode, "keys": safe, "max_found": len(safe) < MAX_KEYS,
                       "capture": sorted(shot)}, open(self.keys_cache, "w"), indent=1)
        except OSError:
            pass
        if duel_missing:
            self._say("keys: not enough safe keys for all the AIs asked (%d of %d needed)" % (len(safe), need))
        self._say("kept keys: %s%s" % (" ".join("%X" % v for v in sorted(good.values())),
                                              "; screenshot: %s" % " ".join("%X" % v for v in sorted(shot))
                                              if shot else ""))
        return True

    def _set_roles(self, vks):
        self.role_list = [int(v) for v in vks]
        self.role_vk = {(r // 4, r % 4): vk for r, vk in enumerate(self.role_list)}

    def push_roles(self, latest, tries=14, wait=1.5):
        """Sends the game (by file) the role of each key, and waits for its confirmation (line R of the state)."""
        want = (len(self.role_list), roles_checksum(self.role_list))
        for _ in range(tries):
            st = latest()
            if st is not None and tuple(st.roles) == want:
                return True
            if st is not None:
                with self.file_lock:
                    self.write_payload(icon_file_text(roles_payload(self.role_list)), st.session, st.cmd_index)
            t_end = time.perf_counter() + wait
            while time.perf_counter() < t_end:
                st = latest()
                if st is not None and tuple(st.roles) == want:
                    return True
                time.sleep(0.05)
        self._say("keys: the game did not confirm their roles (map to rebuild?); AIs not piloted")
        self.use_keys = False
        return False

    def _switch(self):
        """The game does not receive the keys: next method."""
        mode = getattr(self.post, "mode", None)
        st = self.last_state
        if self.channel == "text" and st is not None:
            self._say("text: %d characters arrived in the game input box (last: %s)" % (
                st.text_chars, st.text_sample or "none"))
        with self.lock:
            self.tried = 0
            self.base = self.game_keys if self.game_keys is not None else self.base
        if self.channel == "text" and mode == "post":
            self.post.mode = "input"
            self._say("text: the Warcraft window does not receive messages; simulated keyboard "
                      "(Warcraft must stay in the foreground)")
        elif self.channel == "text":
            self.channel = "keys"
            if mode is not None:
                self.post.mode = "post"
            self._say("text: the game does not receive it; commands by keys F13..F24")
        elif mode == "post":
            self.post.mode = "input"
            self._say("keys: the Warcraft window does not receive messages; simulated keyboard "
                      "(Warcraft must stay in the foreground)")
        elif mode == "input":
            # (no command files: they made the game stutter) the messages are tried again
            self.post.mode = "post"
            self._say("keys: still nothing received by the game (map rebuilt? chat open?); retrying")
        else:
            self._say("keys: the game does not receive them (map rebuilt?)")


class MonsterTracker:
    """Rebuilds each patrol (ends, speed, pause, phase) from the observations.

    The map shifts each end at random by +-16 units (in x and y): the real line is therefore
    not the one of the map. The line is fitted to the positions seen, an end is fixed
    as soon as the monster is seen standing there, and the speed and duration of the U-turns are measured.
    """

    STILL = 1.0          # move (units) below which the monster is standing
    END_KNOWN_DIST = 40.0
    # Measured in the game (Warcraft's "patrol" order): the monster turns back on average 10 units before
    # the end of the map, from -5 to +27 depending on the time (+-10 from one pass to the next at the same end).
    END_PULL = 10.0
    # As long as an end has not been seen, a "ghost" turns back EARLY units sooner still:
    # the planner avoids both (two deaths in that case: the monster came back sooner than expected).
    EARLY = 17.0
    # A U-turn lasts 0.150 or 0.180 s, always the same on a map (2026-12-22: 300,000 stops of 12 maps, +-0.007): the start value,
    # until it is measured for each monster (it was 0.12).
    PAUSE = 0.165

    def __init__(self, level, patrols):
        self.level = level
        self.p = patrols
        self.index = {int(i): k for k, i in enumerate(level.mon_ids)}
        # older maps: the level data has no ids; the ids of the game are paired with the monsters by position
        self.pair_by_position = not getattr(level, "ids_known", True)
        self._paired = set()                # monsters already given a game id
        self._unpaired = set()              # game ids that are not a monster of this level
        n = len(level.mon_a)
        self.A = level.mon_a.astype(np.float64).copy()
        self.B = level.mon_b.astype(np.float64).copy()
        self.static = np.hypot(*(self.B - self.A).T) < 1e-6 if n else np.zeros(0, dtype=bool)
        self.known = np.zeros((n, 2), dtype=bool)      # extremite A / B observee
        self.speed = np.asarray(patrols.speed, dtype=np.float64).copy()
        self.pause = np.full(len(np.asarray(patrols.pause)), self.PAUSE)
        self.prev = {}        # k -> (t, x, y)
        self.ignored = set()  # monsters tracked elsewhere (circles): never simulated as patrols
        self.stop = {}        # k -> (side 0=A/1=B, estimated arrival time)
        self.last_moving = {}  # k -> (t, position)
        self.before_last = {}  # k -> (t, position): the one before last_moving (see _still)
        self.stops_sum = np.zeros((n, 2, 2))           # places where it was seen standing at each end, and how many
        self.stops_n = np.zeros((n, 2), dtype=np.int64)
        for k in range(n):
            if not self.static[k]:
                d = self.B[k] - self.A[k]
                L = math.hypot(*d)
                if L > 4 * self.END_PULL:
                    self.A[k] += d / L * self.END_PULL
                    self.B[k] -= d / L * self.END_PULL
            self._apply(k)
        # fantomes (extremite non vue -> demi-tour plus tot) : memes monstres, autre trajet
        self.g_valid = np.zeros(n, dtype=bool)
        self.g_a = np.zeros((n, 2))
        self.g_d = np.zeros((n, 2))
        self.g_travel = np.ones(n)
        self.g_cycle = np.ones(n)
        self.g_phase = np.zeros(n)

    def _apply(self, k):
        p = self.p
        p.a[k] = self.A[k]
        p.d[k] = self.B[k] - self.A[k]
        p.speed[k] = self.speed[k]
        p.pause[k] = self.pause[k]
        length = math.hypot(*p.d[k])
        p.travel[k] = max(length / max(self.speed[k], 1e-6), 1e-6)
        p.cycle[k] = 2.0 * (p.travel[k] + p.pause[k])

    def _recenter(self, k, pos):
        """Puts the line of the patrol through the position seen (ends not seen yet)."""
        A, B = self.A[k], self.B[k]
        d = B - A
        L = math.hypot(*d)
        if L < 1e-6:
            return
        nrm = np.array([-d[1], d[0]]) / L
        r = float(np.dot(pos - A, nrm))
        if abs(r) < 0.5:
            return
        ka, kb = self.known[k]
        if not ka and not kb:
            self.A[k] = A + r * nrm
            self.B[k] = B + r * nrm
        elif ka and not kb:
            v = pos - A
            if math.hypot(*v) > self.END_KNOWN_DIST:
                self.B[k] = A + v / math.hypot(*v) * L
        elif kb and not ka:
            v = pos - B
            if math.hypot(*v) > self.END_KNOWN_DIST:
                self.A[k] = B + v / math.hypot(*v) * L

    PAIR_DIST = 45.0

    def _pair(self, mid, x, y):
        """First sighting of a game id on a level without ids in its data: the monster whose patrol line passes there
        (each monster takes one id: two monsters on the same line are alike, which one is which does not matter)."""
        if mid in self._unpaired:
            return None
        # distance to every monster's segment (vectorised over the monsters)
        a, b = self.level.mon_a, self.level.mon_b
        dd = b - a
        L2 = np.maximum((dd * dd).sum(axis=1), 1e-9)
        t = np.clip(((x - a[:, 0]) * dd[:, 0] + (y - a[:, 1]) * dd[:, 1]) / L2, 0.0, 1.0)
        dist = np.hypot(a[:, 0] + t * dd[:, 0] - x, a[:, 1] + t * dd[:, 1] - y)
        for k in self._paired:
            dist[k] = np.inf
        k = int(np.argmin(dist)) if len(dist) else -1
        if k < 0 or dist[k] > self.PAIR_DIST:
            self._unpaired.add(mid)             # (a monster of another level: not looked at again)
            return None
        self._paired.add(k)
        self.index[mid] = k
        return k

    def update(self, t: float, observations):
        p = self.p
        for mid, x, y, facing in observations:
            k = self.index.get(mid)
            if k is None and self.pair_by_position:
                k = self._pair(mid, x, y)
            if k is None or k in self.ignored:
                continue
            pos = np.array([x, y], dtype=np.float64)
            if self.static[k]:
                self.A[k] = self.B[k] = pos
                self._apply(k)
                continue
            prev = self.prev.get(k)
            if prev is not None and t <= prev[0]:
                continue        # observation already seen or older (the pilot reads a state again): nothing to learn
            self.prev[k] = (t, x, y)
            dt = t - prev[0] if prev else 0.0
            disp = math.hypot(x - prev[1], y - prev[2]) if prev else float("inf")
            toward_b = None
            if prev and 0 < dt < 0.2 and disp < self.STILL * max(1.0, dt / 0.03):
                self._still(k, t, pos, prev)
            elif dt > 0 or prev is None:
                stopped = self.stop.get(k)
                self._moving(k, t, pos, facing, prev, dt, disp)
                # Way it goes: the game's facing turns during the U-turn and still points the
                # old way at the start. A monster leaving an end goes away from it; otherwise the
                # move, if it is long enough (no U-turn between the two observations).
                if stopped is not None:
                    toward_b = stopped[0] == 0
                elif prev is not None and dt < 0.2 and disp > 0.6 * self.speed[k] * dt:
                    d = self.B[k] - self.A[k]
                    toward_b = (x - prev[1]) * d[0] + (y - prev[2]) * d[1] > 0
            self._apply(k)
            self._set_phase(k, t, pos, facing, toward_b)
            self._ghost(k, t, pos, facing, toward_b)

    def _ghost(self, k, t, pos, facing, toward_b):
        ka, kb = self.known[k]
        A, B = self.A[k], self.B[k]
        d = B - A
        L = math.hypot(*d)
        if self.static[k] or (ka and kb) or L < 4 * self.EARLY or L > 1e6:
            self.g_valid[k] = False
            return
        u = d / L
        ga = A if ka else A + u * self.EARLY
        gb = B if kb else B - u * self.EARLY
        gd = gb - ga
        T = max(math.hypot(*gd) / max(self.speed[k], 1e-6), 1e-6)
        P = self.pause[k]
        C = 2.0 * (T + P)
        self.g_a[k], self.g_d[k], self.g_travel[k], self.g_cycle[k] = ga, gd, T, C
        self.g_phase[k] = self._phase(ga, gd, T, P, C, self.stop.get(k), t, pos, facing, toward_b)
        self.g_valid[k] = True

    def ignore(self, k):
        """Monster followed by another tracker (circle): taken out of the patrols."""
        self.ignored.add(k)
        self.drop(k)

    def drop(self, k):
        """Monstre disparu (abattu) : plus rien a eviter."""
        self.A[k] = self.B[k] = (1e7, 1e7)
        self.g_valid[k] = False
        self._apply(k)

    def restore(self, k):
        """A dropped monster is back (level started again): at its place of the map until it is seen again."""
        self.ignored.discard(k)
        self.A[k] = self.level.mon_a[k].astype(np.float64)
        self.B[k] = self.level.mon_b[k].astype(np.float64)
        self.known[k] = False
        self.stops_sum[k] = 0.0
        self.stops_n[k] = 0
        self._apply(k)

    def ghosts(self):
        """(indices of the monsters, a, d, travel, pause, cycle, phase) of the active ghosts."""
        idx = np.nonzero(self.g_valid)[0]
        return (idx, self.g_a[idx].copy(), self.g_d[idx].copy(), self.g_travel[idx].copy(),
                self.pause[idx].copy(), self.g_cycle[idx].copy(), self.g_phase[idx].copy())

    def _still(self, k, t, pos, prev):
        """Standing: the monster turns back at an end, which is fixed at this position."""
        dA = math.hypot(*(pos - self.A[k]))
        dB = math.hypot(*(pos - self.B[k]))
        side = 0 if dA < dB else 1
        if side == 0:
            self.A[k] = pos
        else:
            self.B[k] = pos
        self.known[k, side] = True
        st = self.stop.get(k)
        if st is None or st[0] != side:
            # arrived after the last observation in motion: placed after the speed
            # The first state in which it stands at the end is still a move from the state before: it is the last "motion" noted,
            # and the arrival was taken there, up to a state (0.06 s) late. The U-turns were measured 0.154 s long instead of 0.180
            # (110,880 stops of four games of Impossible Slide: 0.180 +- 0.005), and every monster was expected 7 to 8 units too far
            # on its way back, twice the margin of the plans: 24 of the 35 AI deaths on a monster in those games were on one that had
            # just turned round (2026-12-22). The observation before that one, on its way to the end, dates the arrival.
            lm = self.last_moving.get(k)
            if lm is not None and math.hypot(*(pos - lm[1])) < self.STILL and self.before_last.get(k) is not None:
                lm = self.before_last[k]
            if lm is not None and t - lm[0] < 0.5:
                arrival = lm[0] + math.hypot(*(pos - lm[1])) / max(self.speed[k], 1e-6)
                arrival = min(max(arrival, lm[0]), prev[0])
            else:
                arrival = prev[0]
            self.stop[k] = (side, arrival)
            self.stops_sum[k, side] += pos
            self.stops_n[k, side] += 1

    def _moving(self, k, t, pos, facing, prev, dt, disp):
        lm = self.last_moving.get(k)
        self.before_last[k] = lm if lm is not None and 0.0 < t - lm[0] < 0.2 else None
        self.last_moving[k] = (t, pos)
        st = self.stop.pop(k, None)
        end = self.A[k] if st and st[0] == 0 else self.B[k] if st else None
        if st is not None:
            # departure seen: duration of the U-turn = departure - arrival
            left_at = t - math.hypot(*(pos - end)) / max(self.speed[k], 1e-6)
            measured = left_at - st[1]
            if 0.02 < measured < 0.5:
                self.pause[k] = 0.7 * self.pause[k] + 0.3 * measured
            # it stops within +-4 units of the same place, at random: the mean of the places seen is a better guess of the next
            # one than the last
            n = self.stops_n[k, st[0]]
            if n > 1:
                (self.A if st[0] == 0 else self.B)[k] = self.stops_sum[k, st[0]] / n
        elif prev is not None and 0 < dt <= 0.1:
            # speed, far from the ends (no U-turn between the two observations)
            far = min(math.hypot(*(pos - self.A[k])), math.hypot(*(pos - self.B[k])),
                      math.hypot(prev[1] - self.A[k][0], prev[2] - self.A[k][1]),
                      math.hypot(prev[1] - self.B[k][0], prev[2] - self.B[k][1]))
            if far > 2 * disp + 10:
                v = disp / dt
                if 0.5 * self.speed[k] < v < 1.5 * self.speed[k]:
                    self.speed[k] = 0.9 * self.speed[k] + 0.1 * v
        # beyond an estimated end: it is pushed further
        d = self.B[k] - self.A[k]
        L2 = float(np.dot(d, d))
        s = float(np.dot(pos - self.A[k], d)) / L2 if L2 > 0 else 0.0
        if s > 1.0:
            self.B[k] = pos if not self.known[k, 1] else self.B[k] + d * (s - 1.0)
        elif s < 0.0:
            self.A[k] = pos if not self.known[k, 0] else self.A[k] + d * s
        else:
            self._recenter(k, pos)

    def _set_phase(self, k, t, pos, facing, toward_b=None):
        p = self.p
        p.phase[k] = self._phase(p.a[k], p.d[k], p.travel[k], p.pause[k], p.cycle[k], self.stop.get(k), t, pos,
                                 facing, toward_b)

    @staticmethod
    def _phase(a, d, T, P, cycle, st, t, pos, facing, toward_b=None):
        if st is not None:
            waited = min(max(t - st[1], 0.0), P)
            phase_u = (T + waited) if st[0] == 1 else (2 * T + P + waited)
        else:
            L2 = float(np.dot(d, d))
            s = float(np.clip(np.dot(pos - a, d) / max(L2, 1e-9), 0.0, 1.0))
            if toward_b is None:
                toward_b = math.cos(math.radians(facing) - math.atan2(d[1], d[0])) > 0
            phase_u = s * T if toward_b else T + P + (1.0 - s) * T
        return (phase_u - t) % cycle


class CircleTracker:
    """Monsters in a circle (MEC's circleMobs, shape "circle"): n monsters 360/n degrees apart on a
    circle around a central monster (hidden), turning at constant speed (rotationSpeed in degrees
    per second, "cw" or "ccw"). In the map these monsters are stored standing elsewhere: MEC's
    script moves them. The position of the circle (starting angle) is fitted to the observations.

    predict(t) -> rows (x0, y0, vx, vy, t0, t1, reach) like MoverTracker: the course of each
    monster over HORIZON seconds, in segments of SEG seconds (chord: gap to the circle < 1.5 unit).
    """

    SEG = 0.25
    HORIZON = 3.0
    NEAR = 2200.0           # beyond the circle + this distance, the hero risks nothing

    MOVING_AHEAD = 1.0          # s: the straight course given for a monster of a moving circle (it turns: no further)
    MOVING_STALE = 0.4          # s: a monster of a moving circle not seen since then is not given

    def __init__(self, circles, reach, moving=()):
        self.c = [dict(c, base0=None) for c in circles]   # cx, cy, radius, omega (deg/s), ids
        self.reach = reach
        self.index = {}
        for ci, c in enumerate(self.c):
            c["spacing"] = 360.0 / max(1, len(c["ids"]))
            for j, mid in enumerate(c["ids"]):
                self.index[int(mid)] = (ci, j)
        # circles whose central monster goes along a path (Troll Slide level 6: the ring travels with it): no centre to
        # predict from, each monster is followed from its own sightings (speed measured) and given a straight course
        # A ring whose central monster is a monster of another ring turns round it, carried by it (Penguin Slide level 10,
        # 2026-11-25: a ring of 4 whose monsters are each the centre of a ring of 4: the whole turns as one figure). Its
        # centre is that monster's place (centre()), not where the map stores it.
        for c in self.c:
            parent = self.index.get(int(c["main"]))
            if parent is not None and parent[0] != self.c.index(c):
                c["parent"] = parent
        self.moving_ids = set(int(i) for i in moving)
        # (one monster turning wide round a centre that goes along a path: nothing tells where the centre is, it is followed alone)
        self.moving_ids |= {int(c["ids"][0]) for c in self.c if c.get("path") is not None and len(c["ids"]) == 1
                            and c["radius"] > self.CENTRE_FIT_RADIUS}
        self._mov = {}              # id -> [t, x, y, vx, vy]
        self.id_reach = {}          # id -> its own reach (0: touches nobody); missing: `reach`

    def member_reach(self, mid):
        return self.id_reach.get(int(mid), self.reach)

    @staticmethod
    def from_map(level_json, monster_types, hero_radius):
        from .level import monster_id
        from .portals import _position
        mons = {monster_id(m, k): m for k, m in enumerate(level_json["monsters"])}
        circles, moving, reach = [], [], 0.0
        id_reach = {}
        for c in level_json.get("circleMobs") or []:
            main = mons.get(int(c["mainMobId"]))
            if main is None or c.get("shape", "circle") != "circle" or not c.get("blockMobsIds"):
                continue
            ids = [int(i) for i in c["blockMobsIds"]]
            # Each monster of the ring has its own type: on Troll Slide some are "invisible", with no immolation, and touch
            # nobody (MEC: no contact). They are the gaps of the ring (level 1: two gaps of 110 units among 12 trolls); taken
            # as deadly as the first monster of the list, the ring had none wider than 11 units, and the AIs could not pass
            # it where the player passed easily (2026-11-21)
            for i in ids:
                imm = float(monster_types.get(mons[i].get("monsterTypeLabel") if i in mons else None, {})
                            .get("immolationRadius", 0) or 0)
                id_reach[i] = imm + hero_radius if imm > 0 else 0.0
                if i in mons and mons[i].get("jumpPad"):
                    # a jump pad carried by the ring (slideme13 level 12: the pads that take the hero over the rows of
                    # spawned monsters turn round a centre): it makes the hero jump, it kills nobody. Taken for a deadly
                    # member, at reach 55, the planner kept away from the only way over (2026-11-27)
                    id_reach[i] = 0.0
                reach = max(reach, id_reach[i])
            centre = _position(main)
            omega = float(c.get("rotationSpeed", 0)) * (1.0 if c.get("direction") == "ccw" else -1.0)
            if main.get("monsterClassName", "MonsterNoMove") != "MonsterNoMove":
                # the central monster goes along a path, the ring with it (Troll Slide level 6: back and forth on a line
                # of 1565 units at 350 units/s): its centre is put on that path, its place on it fitted to the ring seen
                path = CircleTracker._centre_path(main, monster_types)
                if path is None:
                    moving += ids + [int(c["mainMobId"])]
                    continue
                circles.append({"cx": float(path.v[0, 0]), "cy": float(path.v[0, 1]), "radius": float(c["radius"]),
                                "main": int(c["mainMobId"]), "ids": ids, "omega": omega,
                                "base0": float(c.get("initialAngle", 0)), "path": path})
                continue
            if centre is None:
                moving += ids + [int(c["mainMobId"])]
                continue
            circles.append({"cx": float(centre[0]), "cy": float(centre[1]),
                            "radius": float(c["radius"]), "main": int(c["mainMobId"]), "ids": ids,
                            "omega": omega, "base0": float(c.get("initialAngle", 0))})
        if not (circles or moving):
            return None
        tr = CircleTracker(circles, reach, moving)
        tr.id_reach = id_reach
        for c in tr.c:
            if "parent" in c:
                # (the monster that carries a ring is its central monster: hidden by MEC, it touches nobody; never sent by
                # the game either)
                tr.id_reach[int(c["main"])] = 0.0
        return tr

    @staticmethod
    def _centre_path(main, monster_types):
        """The path of the central monster of a moving ring (pathmobs.Loop: there and back, or a loop), or None."""
        from .pathmobs import Loop
        speed = float((monster_types.get(main.get("monsterTypeLabel")) or {}).get("speed", 0) or 0)
        if speed <= 0:
            return None
        if main.get("monsterClassName") == "MonsterMultiplePatrols" and len(main.get("xArr") or []) >= 2:
            pts = np.array(list(zip(main["xArr"], main["yArr"])), dtype=np.float64)
            cyclic = main.get("mode") == "normal"
        elif all(k in main for k in ("x1", "y1", "x2", "y2")):
            pts = np.array([(main["x1"], main["y1"]), (main["x2"], main["y2"])], dtype=np.float64)
            cyclic = False
        else:
            return None
        return Loop(pts, cyclic, speed, 0.0, int(main.get("id", -1)))

    CENTRE_FIT_MIN = 3          # monsters of a moving ring seen at once to place its centre
    CENTRE_FIT_RADIUS = 20.0    # units: the radius of that fit must be the ring's within this
    CENTRE_SMOOTH, CENTRE_SMOOTH_GAP = 0.3, 60.0   # a fit within this of the prediction moves it by this share

    def centre(self, c, t):
        """Centre of the ring at time t: fixed, or along its path from the last fit."""
        parent = c.get("parent")
        if parent is not None:
            pc = self.c[parent[0]]
            if not self._placed(pc, parent[1]):
                return c["cx"], c["cy"]
            return self.position(pc, parent[1], t)
        path = c.get("path")
        if path is None or c.get("s0") is None:
            return c["cx"], c["cy"]
        p, _ = path.at(c["s0"] + c.get("speed", path.speed) * (t - c["t0"]))
        return float(p[0]), float(p[1])

    def _ring_centre(self, c, pts):
        """(x, y, radius) of a ring from its monsters seen together: the middle of two face to face, a monster that turns so
        near the centre that it will do for it, else the circle through them (least squares); None: too few of them. (With three
        needed, the rings of 1 or 2 monsters of Impossible Slide level 5 and slideme4 levels 0, 9, 10 were never seen: 2026-12-24)"""
        if len(c["ids"]) == 2 and len(pts) == 2:
            dx, dy = 0.5 * (pts[1][0] - pts[0][0]), 0.5 * (pts[1][1] - pts[0][1])
            return pts[0][0] + dx, pts[0][1] + dy, math.hypot(dx, dy)
        if len(c["ids"]) == 1 and c["radius"] <= self.CENTRE_FIT_RADIUS:
            return pts[0][0], pts[0][1], c["radius"]
        if len(pts) < self.CENTRE_FIT_MIN:
            return None
        P = np.array(pts, dtype=np.float64)
        A = np.c_[2.0 * P[:, 0], 2.0 * P[:, 1], np.ones(len(P))]
        b = (P ** 2).sum(axis=1)
        try:
            a, bb, k = np.linalg.lstsq(A, b, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        return a, bb, math.sqrt(max(k + a * a + bb * bb, 0.0))

    def _fit_moving_centre(self, c, t, pts):
        """Places the centre of a moving ring on its path from the monsters seen at time t (taken when the radius found is
        the ring's). The way it goes (there or back) is that of the centre between two fits."""
        found = self._ring_centre(c, pts)
        if found is None or abs(found[2] - c["radius"]) > self.CENTRE_FIT_RADIUS:
            return
        a, bb = found[0], found[1]
        path = c["path"]
        last = c.get("fit")
        if last is not None and t - last[0] > 0.4:
            last = None                             # (seen long ago: its move tells nothing of the way it goes now)
        # the way it goes: that of its move since a recent fit; else the leg (there or back) nearest the prediction
        facings = []
        if last is not None and t > last[0] and math.hypot(a - last[1], bb - last[2]) > 1.0:
            facings = [math.degrees(math.atan2(bb - last[2], a - last[1]))]
        else:
            k = int(np.argmin(np.hypot(path.v[:, 0] - a, path.v[:, 1] - bb)))
            d = path.dir[min(k, len(path.dir) - 1)]
            f0 = math.degrees(math.atan2(d[1], d[0]))
            facings = [f0, f0 + 180.0]
        # The speed: measured between two fits away from the turns (MEC's 350 is 373 units/s in the game, 2026-11-25:
        # 7 % more, 25 units of error after 1 s on the ring of Troll Slide level 6)
        if last is not None and 0.03 < t - last[0] < 0.4 and self._clear_of_turns(path, a, bb) \
                and self._clear_of_turns(path, last[1], last[2]):
            v = math.hypot(a - last[1], bb - last[2]) / (t - last[0])
            v0 = c.get("speed", path.speed)
            if 0.7 * path.speed < v < 1.3 * path.speed:
                c["speed"] = 0.9 * v0 + 0.1 * v
        cands = [x for x in (path.project(float(a), float(bb), f) for f in facings) if x is not None]
        c["fit"] = (t, float(a), float(bb))
        if not cands:
            return
        s_now = cands[0]
        if c.get("s0") is not None:
            pred = (c["s0"] + c.get("speed", path.speed) * (t - c["t0"])) % path.total

            def gap(x):
                d = (x - pred) % path.total
                return d - path.total if d > 0.5 * path.total else d

            s_now = min(cands, key=lambda x: abs(gap(x)))
            g = gap(s_now)
            if abs(g) < self.CENTRE_SMOOTH_GAP:
                s_now = (pred + self.CENTRE_SMOOTH * g) % path.total     # (a fit is noisy: a few units)
        c["s0"], c["t0"] = s_now, t
        p, _ = path.at(s_now)
        c["cx"], c["cy"] = float(p[0]), float(p[1])

    def _fit_carried_centre(self, c, t, pts):
        """The centre of a carried ring from its monsters seen at time t: the place of the monster of the parent ring that
        carries it, whose phase is set from it (the central monsters are hidden: Penguin Slide level 10, the four centres of
        the small rings are seen only through them)."""
        if len(pts) < self.CENTRE_FIT_MIN:
            return
        P = np.array(pts, dtype=np.float64)
        A = np.c_[2.0 * P[:, 0], 2.0 * P[:, 1], np.ones(len(P))]
        b = (P ** 2).sum(axis=1)
        try:
            a, bb, k = np.linalg.lstsq(A, b, rcond=None)[0]
        except np.linalg.LinAlgError:
            return
        r = math.sqrt(max(k + a * a + bb * bb, 0.0))
        if abs(r - c["radius"]) > self.CENTRE_FIT_RADIUS:
            return
        pci, pj = c["parent"]
        pc = self.c[pci]
        pcx, pcy = self.centre(pc, t)
        if abs(math.hypot(a - pcx, bb - pcy) - pc["radius"]) > 60.0:
            return
        ang = (math.degrees(math.atan2(bb - pcy, a - pcx)) - pc["omega"] * t) % 360.0
        phases = pc.setdefault("phase", {})
        diff = (ang - phases.get(pj, ang) + 180.0) % 360.0 - 180.0
        phases[pj] = (phases.get(pj, ang) + 0.3 * diff) % 360.0
        pc["seen"] = True

    def _placed(self, c, j):
        """Is monster j of ring c placed (its phase known, its ring's centre too)?"""
        phases = c.get("phase")
        if not phases or j not in phases:
            return False
        if "parent" in c:
            return self._placed(self.c[c["parent"][0]], c["parent"][1])
        return "path" not in c or c.get("s0") is not None

    def _moves(self, c):
        return "path" in c or "parent" in c

    TURN_CLEAR = 60.0           # units: a centre this close to a corner of its path may have turned since the last fit

    def _clear_of_turns(self, path, x, y):
        return float(np.hypot(path.v[:, 0] - x, path.v[:, 1] - y).min()) > self.TURN_CLEAR

    def all_ids(self):
        return [i for c in self.c for i in c["ids"]] + [c["main"] for c in self.c] + sorted(self.moving_ids)

    def _follow_moving(self, t, observations):
        for mid, x, y, facing in observations:
            if mid not in self.moving_ids:
                continue
            u = self._mov.get(mid)
            if u is not None and 0.0 < t - u[0] < 0.5 and math.hypot(x - u[1], y - u[2]) < 120.0:
                dt = t - u[0]
                vx, vy = (x - u[1]) / dt, (y - u[2]) / dt
                self._mov[mid] = [t, x, y, 0.5 * (vx + u[3]), 0.5 * (vy + u[4])]
            elif u is None or t > u[0]:
                self._mov[mid] = [t, x, y, 0.0, 0.0]

    def _moving_rows(self, t):
        rows = []
        for mid, (t0, x, y, vx, vy) in self._mov.items():
            r = self.member_reach(mid)
            if t - t0 <= self.MOVING_STALE and r > 0.0:
                rows.append((x, y, vx, vy, t0, t0 + self.MOVING_AHEAD, r))
        return rows

    REFIT_POINTS = 12           # observations off the circle of the data before its centre is fitted to them
    REFIT_RADIUS = 30.0         # units: the fitted radius must be this close to the data's (else the fit is not taken)

    def _refit(self, c):
        """The centre of the circle from the observations off it: the map stores the hidden central monster elsewhere than
        the circle turns around (Slideme #2 level 4, 2026-11-18: 89 units off; every monster of the ring was more than 60
        units off the circle of the data, so none was followed and the AIs slid into them blind, four deaths at one spot).
        Least squares on (x - a)^2 + (y - b)^2 = r^2; taken if its radius is that of the data."""
        pts = np.array(c["off"], dtype=np.float64)
        if len(pts) < self.REFIT_POINTS:
            return
        A = np.c_[2.0 * pts[:, 0], 2.0 * pts[:, 1], np.ones(len(pts))]
        b = (pts ** 2).sum(axis=1)
        try:
            a, bb, k = np.linalg.lstsq(A, b, rcond=None)[0]
        except np.linalg.LinAlgError:
            return
        r = math.sqrt(max(k + a * a + bb * bb, 0.0))
        resid = np.abs(np.hypot(pts[:, 0] - a, pts[:, 1] - bb) - r)
        if abs(r - c["radius"]) <= self.REFIT_RADIUS and float(np.median(resid)) < 5.0:
            c["cx"], c["cy"] = float(a), float(bb)
            c.pop("phase", None)            # (the angles were measured from the old centre)
            c["refit"] = c.get("refit", 0) + 1
        c["off"] = []

    def update(self, t, observations):
        """Fits the angle of each monster to its own observations (without assuming the order in which
        MEC puts them on the circle)."""
        if self.moving_ids:
            self._follow_moving(t, observations)
        moving_pts = {}
        for mid, x, y, facing in observations:
            v = self.index.get(mid)
            if v is not None and self._moves(self.c[v[0]]):
                moving_pts.setdefault(v[0], []).append((x, y))
        for ci, pts in moving_pts.items():
            if "path" in self.c[ci]:
                self._fit_moving_centre(self.c[ci], t, pts)
            else:
                self._fit_carried_centre(self.c[ci], t, pts)
        for mid, x, y, facing in observations:
            v = self.index.get(mid)
            if v is None:
                continue
            ci, j = v
            c = self.c[ci]
            if self._moves(c):
                if "path" in c and c.get("s0") is None:
                    continue
                if "parent" in c and not self._placed(self.c[c["parent"][0]], c["parent"][1]):
                    continue
                cx, cy = self.centre(c, t)
                if abs(math.hypot(x - cx, y - cy) - c["radius"]) > 60:
                    continue
                ang = math.degrees(math.atan2(y - cy, x - cx))
                b = (ang - c["omega"] * t) % 360.0
                phases = c.setdefault("phase", {})
                diff = (b - phases.get(j, b) + 180.0) % 360.0 - 180.0
                phases[j] = (phases.get(j, b) + 0.3 * diff) % 360.0
                c["seen"] = True
                continue
            if abs(math.hypot(x - c["cx"], y - c["cy"]) - c["radius"]) > 60:
                # not (yet) on the circle: the monsters before MEC puts them there, or a circle whose centre is not where
                # the map says: kept to fit the centre once there are enough (spread around the circle)
                off = c.setdefault("off", [])
                if not off or math.hypot(x - off[-1][0], y - off[-1][1]) > 40.0:
                    off.append((x, y))
                    if len(off) >= self.REFIT_POINTS:
                        self._refit(c)
                continue
            ang = math.degrees(math.atan2(y - c["cy"], x - c["cx"]))
            b = (ang - c["omega"] * t) % 360.0
            phases = c.setdefault("phase", {})
            if j not in phases:
                phases[j] = b
            else:
                diff = (b - phases[j] + 180.0) % 360.0 - 180.0
                phases[j] = (phases[j] + 0.3 * diff) % 360.0
            c["seen"] = True

    def position(self, c, j, t):
        phases = c.get("phase")
        p = phases[j] if phases and j in phases else (c["base0"] or 0.0) + j * c["spacing"]
        a = math.radians(p + c["omega"] * t)
        cx, cy = self.centre(c, t)
        return cx + c["radius"] * math.cos(a), cy + c["radius"] * math.sin(a)

    def pad_positions(self, pad_ids, times):
        """{index in pad_ids: (len(times), 2) positions} of the jump pads that are monsters of a ring seen turning (the
        others stay where the map has them)."""
        out = {}
        where = {}
        for c in self.c:
            if c.get("seen") is None:
                continue
            for j, mid in enumerate(c["ids"]):
                where[int(mid)] = (c, j)
        for k, mid in enumerate(pad_ids):
            cj = where.get(int(mid))
            if cj is None:
                continue
            c, j = cj
            phases = c.get("phase")
            if not phases or j not in phases:
                continue
            out[k] = np.array([self.position(c, j, t) for t in times], dtype=np.float64).reshape(-1, 2)
        return out

    def predict(self, t, hero=None):
        rows = self._moving_rows(t) if self.moving_ids else []
        n = int(round(self.HORIZON / self.SEG))
        for c in self.c:
            if c.get("seen") is None:
                continue
            cx, cy = self.centre(c, t)
            if hero is not None and math.hypot(hero[0] - cx, hero[1] - cy) > c["radius"] + self.NEAR:
                continue
            phases = c.get("phase")
            if "parent" in c and not self._placed(self.c[c["parent"][0]], c["parent"][1]):
                continue
            for j in range(len(c["ids"])):
                if not phases or j not in phases:
                    continue        # never seen on the circle (or its centre was fitted again since)
                r = self.member_reach(c["ids"][j])
                if r <= 0.0:
                    continue        # (touches nobody: a gap of the ring)
                p0 = self.position(c, j, t)
                for k in range(n):
                    t0 = t + k * self.SEG
                    p1 = self.position(c, j, t0 + self.SEG)
                    rows.append((p0[0], p0[1], (p1[0] - p0[0]) / self.SEG, (p1[1] - p0[1]) / self.SEG,
                                 t0, t0 + self.SEG, r))
                    p0 = p1
        return np.array(rows, dtype=np.float64).reshape(-1, 7)


EXIT_SLACK = 24.0      # units: how far past the far side of its zone a spawned monster is still there (MEC)


class MoverTracker:
    """Monsters of the spawners: they go in a straight line at constant speed, then vanish
    leaving their area. Prediction: last position seen + speed measured (else the facing and the
    usual speed), up to the exit of the area (rectangle) or 3 s at most.

    predict() -> array (k, 7): x0, y0, vx, vy, t0, t1, reach (see fast_planner).
    """

    FORGET = 0.4        # s without seeing it: it has vanished
    JUMP = 120.0        # jump of position: unit recycled by the game (a new monster)

    KIND_SLACK = 8.0    # units around a spawner's rectangle in which a monster is still one of its own
    KIND_SPEED = 0.15   # a measured speed within this share of a spawner's speed tells which spawner the monster is from

    def __init__(self, regions, speed=375.0, reach=40.0, kinds=None, ways=None):
        self.regions = regions          # [(x1, y1, x2, y2)] areas of the level's spawners
        # the way the monsters of each area go (unit vectors, None: not known). Where two areas overlap, a monster vanishes at the end
        # of its own: Impossible Slide level 4, trolls going left across the area of those going up were taken for gone at its left
        # side (x -1840), and 4 of the 5 AI deaths on spawned monsters there were just beyond it (x -1928 to -1978, games of
        # 2026-12-04, found 2026-12-22)
        self.ways = list(ways) if ways is not None and len(ways) == len(regions) else [None] * len(regions)
        self.speed = speed
        self.reach = reach
        # [(rectangle, speed, reach)] of each spawner (spawners.spawn_kinds). The monsters of a spawner are of its type, not
        # of the usual type of the level: `speed` and `reach` above are the medians of the level's monsters, and on Crab
        # Slide the spawned giants (deadly at 85 units) were taken for crabs or ogres (50 to 60): the planner slid past them
        # at 62 to 72 units, margin included, and 25 of the 46 AI deaths of the game of 2026-11-16 were on spawned monsters,
        # every one with a plan that "survived with the margins" at the last decision.
        self.kinds = list(kinds or [])
        self.units = {}                 # handle -> [t, x, y, vx, vy, measured speed]
        self.t = 0.0

    def kind(self, x, y, v=None):
        """(speed, reach) of the spawner a monster at (x, y) is from: the one whose rectangle holds it; of several (rectangles
        that overlap), those whose speed is the measured one `v`, and of those the one with the longest reach."""
        inside = [(sp, rc) for (x1, y1, x2, y2), sp, rc in self.kinds
                  if x1 - self.KIND_SLACK <= x <= x2 + self.KIND_SLACK and y1 - self.KIND_SLACK <= y <= y2 + self.KIND_SLACK]
        if not inside:
            return self.speed, self.reach
        if v is not None:
            same = [k for k in inside if abs(k[0] - v) <= self.KIND_SPEED * k[0]]
            inside = same or inside
        return max(inside, key=lambda k: k[1])

    def update(self, t, observations):
        self.t = max(self.t, t)
        for hid, x, y, facing in observations:
            u = self.units.get(hid)
            if u is not None and t <= u[0]:
                continue
            if u is None or t - u[0] > self.FORGET or math.hypot(x - u[1], y - u[2]) > self.JUMP:
                a = math.radians(facing)
                speed = self.kind(x, y)[0]
                self.units[hid] = [t, x, y, speed * math.cos(a), speed * math.sin(a), False]
                continue
            dt = t - u[0]
            vx, vy = (x - u[1]) / dt, (y - u[2]) / dt
            if u[5]:
                vx, vy = 0.5 * (vx + u[3]), 0.5 * (vy + u[4])
            self.units[hid] = [t, x, y, vx, vy, True]
        for hid in [h for h, u in self.units.items() if self.t - u[0] > self.FORGET]:
            del self.units[hid]

    def _exit_time(self, x, y, vx, vy):
        # A spawned monster leaves its area by the far side, the way it goes (spawners: right, up, left or down): only the
        # main axis of its speed counts. Both axes were taken: on slideme2 level 3 the spawner is a strip 2 units wide
        # (x -8831 to -8829) going down; a monster seen at x -8832 with a measured drift of -16 units/s sideways "left"
        # it at once (exit time 0), and the planner sent the AIs up the strip into it, 8 deaths (2026-11-26).
        main_x = abs(vx) >= abs(vy)
        s = self.KIND_SLACK
        inside = [(r, w) for r, w in zip(self.regions, self.ways) if r[0] - s <= x <= r[2] + s and r[1] - s <= y <= r[3] + s]
        # (its own area: one whose monsters go its way; of several, the farthest end)
        v_ = math.hypot(vx, vy)
        own = [r for r, w in inside if w is not None and w[0] * vx + w[1] * vy > 0.8 * v_]
        if own:
            return max(self._leaves(r, x, y, vx, vy, main_x) for r in own)
        return min([self._leaves(r, x, y, vx, vy, main_x) for r, _ in inside], default=3.0)

    @staticmethod
    def _leaves(region, x, y, vx, vy, main_x):
        """Time until a monster at (x, y) leaves this area (3 s at most)."""
        x1, y1, x2, y2 = region
        pos, v, lo, hi = (x, vx, x1, x2) if main_x else (y, vy, y1, y2)
        if abs(v) <= 1e-6:
            return 3.0
        # (MEC removes it as it leaves, but watches the zone only every few frames: "it always gets a step or two further"
        # (MonsterSpawn, SPAWN_EXIT_MARGIN). slideme13 level 12, 2026-11-27: a monster of the row 11 units past the top of its
        # zone killed AI 2, gone for the planner 0.04 s before)
        return min(3.0, max((hi + EXIT_SLACK - pos if v > 0.0 else lo - EXIT_SLACK - pos) / v, 0.0))

    def predict(self):
        rows = [(x, y, vx, vy, t, t + self._exit_time(x, y, vx, vy),
                 self.kind(x, y, math.hypot(vx, vy) if measured else None)[1])
                for t, x, y, vx, vy, measured in self.units.values()]
        return np.array(rows, dtype=np.float64).reshape(-1, 7)
