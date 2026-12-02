# Slide AI: technical details

The [README](README.md) is all you need to play. This file is for those who want to know how it works.

## How it works

A companion program (`piloter.py`) pilots up to 3 AI heroes. The game and the companion talk through a script added to
a **copy** of the map (`slide_ai/bridge/control.lua`; the original map is never modified):

- the game writes its state (heroes, monsters...) to `Documents\Warcraft III\CustomMapData\slide_ai\state_0/1.txt`,
  up to 16 times a second;
- the companion reads it, plans, and sends its commands as key presses (4 keys per command) to the Warcraft window;
- files are read by the game only at setup (key roles, handshake), never during play.

## Chat commands in detail

| Command | Effect |
|---|---|
| `-ai coop [1\|2\|3] [best guardian rusher]` | the AIs help you (revive you, wait for you); turns MEC's co-op mode on. With no profile given: 1 AI = best, 2 = best + guardian, 3 = best + guardian + rusher |
| `-ai race [racers] [rivals]` | you AGAINST the AIs. Nobody revives anybody; the race is played with `-ne 1` (respawn at the start in 0.3 s, endless lives, deadly ground kills in 0.3 s). A **racer** plays the whole map at its own pace and never waits (except at the end of the last level). A **rival** is always on YOUR level: it moves to the next level when you do (even dead), restarts with you when you die, and waits for you at each finish. `-ai race` = 1 racer + 1 rival; `-ai race 2` = 2 racers; `-ai race 0 2` = 2 rivals; `-ai race 1 2` = 1 racer + 2 rivals (3 AIs at most). |
| `-ai demo coop [1-4] [profiles]` / `-ai demo race [racers] [rivals]` | to watch: exactly `-ai coop …` / `-ai race …`, with your hero played by the companion too. In `-ai demo coop N`, N counts all the heroes played, yours included: `-ai demo coop 3` = your hero + 2 AIs; `-ai demo` = `-ai demo coop 3`. `-duel` = `-ai demo race` with one AI. |
| `-ai stop` / `-ai start` / `-ai remove` | pause / resume / remove the AIs |
| `-ai vN` | planner version (`v17`, the default; `v18`: smaller margins, the "rusher") |
| `-ai skill 1..5` | AI strength: 5 = full strength. Below 5, the AI is weak at the start of each level and gets better the longer it stays there. |
| `-ai log on\|off` | write the logs to `logs/` and show the full console |
| `-ai follow <AI> <player\|auto>` | with other players: AI 1, 2 or 3 follows that player (his number, 1 = red) whether he plays or not; `auto`: back to its profile's choice |
| `-sn 0\|1` | hide / show the names above the AIs |

With `-ai log on` (or `piloter.py --log`), `logs/console_YYYYMMDD.txt` repeats the full console and `logs/pilot_*.txt`
holds the states received and the decisions taken.

## Profiles (`slide_ai/profiles.py`)

- **best** (v17): ahead of the player; **rusher** (v18): takes more risks; **guardian** (v17): stays near the player,
  goes to save every dead hero; **rival** / **racer**: for `-ai race`.
- Elastic leash (path distance to the hero it follows): free when close, slows down further away, waits beyond a limit,
  comes back if the player went far back.
- Heroes keep their distances on ice.

## Meteor levels (co-op)

A "clickable" monster blocks the way: a meteor must be picked up and thrown from the ground within 590 units. The AIs
share the work (`piloter.share_meteor_work`): each carrier takes the nearest monster that still needs a meteor, the
others fetch the other meteors or wait at the platform. The game says which clickable monsters are alive and which
meteors are still on the ground.

## The planner (`slide_ai/fast_planner.py`)

About 11 times a second it simulates 150 to 220 plans of 2 s (compiled with Numba), with the monsters shifted a little
in time for robustness, and plays the first step of the best plan that survives.

- Candidate plans: hold a direction then follow the path, the previous best plan and its variants, plans relative to
  the path (lane changes, zigzags), random plans; a repair search when the best plan makes little progress.
- Each level is turned into a terrain raster and distance fields to the finish and to the goals (meteors, switches,
  triggers): `slide_ai/level.py`, `terrain.py`, `goals.py`. They are computed once and kept in `data\`.
- Monsters: patrols (ends and U-turns fitted to what the game shows), polylines, rings (also turning jump pads),
  spawners (fixed sequences predicted; the place where random ones appear costs a little in the distance fields),
  portals and switches, flying monsters, mortars.
- Speed changes from MEC commands (`-se`, `-ss`, `-rs`) are read from the game for each hero.

## Multiplayer

Every computer runs the map's script and they must all do exactly the same. The **host** of the AIs is the player who
types `-ai` first:

- the companion steers the AIs with keys pressed on the host's Warcraft; Warcraft sends those key presses to every
  player in the same turn, and every computer applies them (only the host's keys count);
- what the companion writes in files at the start is read by the host's computer only and sent to the others through
  the game's synchronised data (`BlzSendSyncData`) before it changes anything;
- only the host's chat commands act; the game states are written on the host's computer only.

With several human players, the AIs see all of them: they rescue every player and each follows one of those who play
(a player standing still on the start platform is ignored):

- **guardian**: the last one;
- **best**: the one in the middle;
- **rusher**: the front one (it may run ahead of him, and waits when too far ahead).

A player who has played stays in the pack, even when slower than the AI or dead. Only a late starter is left out: one
who starts when the AI has done half of the level and is more than a quarter of it ahead (the AI does not go back to
the start for him; he joins once he has caught up). `-ai follow` pins an AI to a player.

A game on Battle.net with the host alone went well (every command applied on time); a game with several players has
not been tried yet.

## What the game script does (`control.lua`)

- Light state: monsters within 1400 units in every state, up to 2600 one state out of 4, a still monster one state out
  of 8; spawned monsters up to 2600.
- With no AI playing (no `-ai`, no key from the companion for 3 s, after the first minute), one state a second instead
  of 16.
- Cause of each death (from MEC's `DeathCause`), in the log.
- `-probe ...` commands to compare the game's ground with the model (`-probe status`, `-probe terrain x0 y0 x1 y1
  [step]`, `-probe near R`, `-probe map`, `-probe trace on|off`, `-probe walk`), written to
  `CustomMapData/slide_ai/probe_*.txt`.

## Smoothness and slow disks

The game's state writes can slow down (antivirus, slow disk, OneDrive syncing `Documents`): the AIs then decide from
older states and die more. The script spaces its states out by itself (60 to 250 ms). `tools\slow_disk.bat`
(administrator, once) excludes the state folder from Windows Defender scanning and from indexing.

## Maps

A plain `build_maps.bat` makes the "... AI" copy of these 40 maps when it finds them under `Documents\Warcraft III\Maps`
(and rebuilds every "... AI" copy already there). They have been played or tried on the bench, every level with a way
to the end:

Alpha Slide, Another Fking Slide, Another fking Murloc Slide, Back This (Forest, Invasion, Originhard, Straight),
Clusterfuck, Continental Slide (level 5 not finished), Crab Slide Edit, Fullskill Renewal, Fullskill Re-Renewal,
Hardcore Slide, Hell of a Slide, Impossible Slide, Insane Slide, Insane Slide 2, Murloc Slide 2023-2024, Murloc Slide
v6.0, Ninja Escape, Northrend Slide, Ogre Slide, Penguin Slide, Project Standy, Slide Performance, SlideProject,
SlideProject 2, Slide Chaos V2, Straightforward Slide, TRYHARD, The Slide Garden, The Slide Garden 2024, Troll Slide,
Turtle Slide, Yet Another Murloc Slide, slideme 2, 9, 10, 11 and 13.

A map is found by its name, whatever its folder and its MEC export date; with several files for one map, the newest
(the latest export, then the file changed last) is used and `build_maps.bat` says so. Another MEC map: drop its file on
`build_maps.bat`. Not handled: monsters that teleport (`MonsterTeleport`), casters that shoot (`Caster`), wandering
monsters (`regions`), Murloc Slide lava version (its lava).

## Paths

- The `Documents\Warcraft III` folder is asked from Windows, so a Documents folder redirected to OneDrive or another
  disk works. The environment variable `SLIDE_AI_WC3` forces another folder.
- Maps are searched by name anywhere under `Documents\Warcraft III\Maps`.

## Files

- `AI_slide.bat` companion, `build_maps.bat` maps, `install.bat` private Python, `piloter.py`, `build_bridge_map.py`.
- `slide_ai/`: the model (`mapdata.py`, `mpq.py`, `level.py`, `terrain.py`, `hidden.py`, `scripted.py`, `pathmobs.py`,
  `portals.py`, `slides.py`, `switches.py`, `spawners.py`, `mortars.py`, `relief.py`, `physics.py`, `monsters.py`), the
  simulator (`env.py`), the planner (`fast_planner.py`, `versions.py`, `profiles.py`, `goals.py`, `refuges.py`), the
  bridge with the game (`live.py`, `bridge/control.lua`), and `planner.py` / `batch_env.py` (reference planner).
- `data/<map>/`: computed levels (a map updated under the same name is computed again); `data/keys.json`: key
  calibration.
- `tools/`: `install_python.ps1`, `warmup.py`, `make_release.py` (archive to share, `--python` to include the private
  Python), `slow_disk.bat`, `check_levels.py` (computes the levels of every map of a folder and reports those with no
  way to the end).
