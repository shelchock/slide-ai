# Slide AI: technical details

The [README](README.md) is all you need to play. This file is for those who want to know how it works.

## How it works

A companion program (`piloter.py`) pilots up to 3 AI heroes. The game and the companion talk through a script added to
a **copy** of the map (`slide_ai/bridge/control.lua`; the original map is never modified):

- the game writes its state (heroes, monsters...) to `Documents\Warcraft III\CustomMapData\slide_ai\state_0/1.txt`,
  up to 16 times a second;
- the companion reads it, plans, and sends its commands as key presses (4 keys per command) to the Warcraft window;
- files are read by the game at setup (key roles, handshake) and while no key gets through, never otherwise: each file read
  stops the game for about 20 ms.

## Chat commands in detail

| Command | Effect |
|---|---|
| `-ai coop [1-3] [roles]` | the AIs help you (revive you, wait for you); turns MEC's co-op mode on. Without roles: best, guardian, rusher, in that order |
| `-ai race [racers] [rivals]` | you AGAINST the AIs. Nobody revives anybody; the race is played with `-ne 1` (respawn at the start in 0.3 s, endless lives, deadly ground kills in 0.3 s). A **racer** plays the whole map at its own pace and never waits (except at the end of the last level). A **rival** is always on YOUR level: it moves to the next level when you do (even dead), restarts with you when you die, and waits for you at each finish. `-ai race` = 1 racer + 1 rival; `-ai race 2` = 2 racers; `-ai race 0 2` = 2 rivals (3 AIs at most) |
| `-ai demo coop [1-4] [roles]` / `-ai demo race [racers] [rivals]` | the same as `-ai coop …` / `-ai race …`, with your hero played by the companion too. In `-ai demo coop N`, N counts all the heroes played, yours included; `-ai demo` = `-ai demo coop 3` |
| `-ai save [AI]` | co-op, you are dead: that AI, or the nearest one along the course, comes to revive you before anybody else |
| `-ai best\|guardian\|rusher\|racer\|rival [AI]` | the role of an AI (1 by default; 0: your hero, in demo) |
| `-ai skill 1-5 [AI]` | strength of all the AIs, or of one: 5 = full. Below 5, an AI is weak at the start of each level and gets better the longer it stays there |
| `-ai follow <AI> [player\|auto]` | that AI follows the one who types, or a player (their number, 1 = red) whether they play or not; `auto`: back to its role's choice |
| `-ai stop` / `-ai start` / `-ai remove` | pause / resume / remove the AIs |
| `-sn 0\|1` | hide / show, for the one who types, the names above the AIs |
| `-ai log on\|off` | write the logs to `logs/` and show the full console |

`coop` and `race` add the AIs at the start of the level: the players, and the AIs alive on that level, stay where they are. `demo` puts the
player who types it and the AIs at the start. MEC's `-restartLevel` starts the level again (`-gotl` refuses the level one is on).

Every player can type them (they are the same as those of the AI built into the maps, slide-ai-inmap). A role and a strength
change at once: the AIs do not stop.

With `-ai log on` (or `piloter.py --log`), `logs/console_YYYYMMDD.txt` repeats the full console and `logs/pilot_*.txt`
holds the states received and the decisions taken.

## Roles (`slide_ai/profiles.py`)

- The planner is the same for all of them; a role is a way of staying with the player. **best**: ahead of the player;
  **rusher**: further ahead; **guardian**: near the player, usually the one that revives; **rival** / **racer**: for `-ai race`.
- Elastic leash (path distance to the hero it follows): free when close, slows down further away, waits beyond a limit,
  comes back if the player went far back.
- Heroes keep their distances on ice.
- Somebody dies (`slide_ai/rescue_share.py`): one AI goes, the one it costs the least (distance along the course, plus what it
  has to do again afterwards); the others play on. A second one comes when it takes too long.
- Before a passage with no way back, the last AI waits a few seconds for a player close behind.

## Meteor levels (co-op)

A "clickable" monster blocks the way: a meteor must be picked up and thrown from the ground within 590 units. The AIs
share the work (`piloter.share_meteor_work`): each carrier takes the nearest monster that still needs a meteor, the
others fetch the other meteors or wait at the platform. The game says which clickable monsters are alive and which
meteors are still on the ground. A monster that survives a meteor moves about 95 units away from the thrower and stays there: the
AIs throw the next one from within range of its new place.

One hero can bring them all, but not in any order when a monster killed too soon closes the way back to the next meteor.
`slide_ai/order.py` works out beforehand which meteor to fetch and which monster to shoot next. The throw itself is the map's: it goes to any clickable monster within reach.

## The planner (`slide_ai/fast_planner.py`)

About 11 times a second it simulates some 250 plans of 2 s (compiled with Numba), each with three timings of the
monsters for robustness, and plays the first step of the best plan that survives.

- Candidate plans: hold a direction then follow the path, the previous best plan and its variants, plans relative to
  the path (lane changes, zigzags), random plans; a repair search when the best plan makes little progress.
- Each level is turned into a terrain raster and distance fields to the finish and to the goals (meteors, switches,
  triggers): `slide_ai/level.py`, `terrain.py`, `goals.py`. They are computed once and kept in `data\`.
- Monsters: patrols (ends and U-turns fitted to what the game shows), polylines, rings (also turning jump pads),
  spawners (fixed sequences predicted; the place where random ones appear costs a little in the distance fields),
  portals and switches, flying monsters, mortars.
- Speed changes from MEC commands (`-se`, `-ss`, `-rs`) are read from the game for each hero.

## Multiplayer

Every computer runs the map's script and they must all do exactly the same. One of the players has the companion; the
**host** is the player who called the AIs last (the level, the race and the hero played in demo are theirs):

- the companion is looked for on every computer once somebody has typed `-ai`; the first one found has the AIs until its
  player leaves the game;
- it steers the AIs with keys pressed on its Warcraft; Warcraft sends those key presses to every player in the same turn,
  and every computer applies them (only that player's keys count);
- a direction the hero already turns to is sent again only every 0.36 s: beyond about 4 kB a second, Warcraft delays all
  that player's computer sends (his clicks too);
- while no key gets through (chat open, another window in front), its map reads the commands in files, at most 11 a second,
  and sends them to the others through the synchronised data. The companion watches the Enter key: it plans further ahead
  (0.25 s) while the chat is open, and sends again by files what the keys did not bring;
- what the companion writes in files at the start is read by its computer only and sent to the others through the game's
  synchronised data (`BlzSendSyncData`) before it changes anything; the game states are written on its computer only;
- the commands typed in the chat act for every player.

With several human players, the AIs see all of them: they rescue every player and each follows one of those who play
(a player standing still on the start platform is ignored):

- **guardian**: the last one;
- **best**: the one in the middle;
- **rusher**: the front one (it may run ahead of him, and waits when too far ahead).

A player who has played stays in the pack, even when slower than the AI or dead. Only a late starter is left out: one
who starts when the AI has done half of the level and is more than a quarter of it ahead (the AI does not go back to
the start for him; he joins once he has caught up). `-ai follow` pins an AI to a player.

## What the game script does (`control.lua`)

- Light state: monsters within 1400 units in every state, up to 2600 one state out of 4, a still monster one state out
  of 8; spawned monsters up to 2600.
- With no AI playing (no `-ai`, no key from the companion for 3 s, after the first minute), one state a second instead
  of 16.
- Cause of each death (from MEC's `DeathCause`), in the log.
- `-probe ...` commands to compare the game's ground with the model, only in the maps made by `build_bridge_map.py --dev`
  (`-probe status`, `-probe terrain x0 y0 x1 y1 [step]`, `-probe near R`, `-probe map`, `-probe trace on|off`, `-probe walk`),
  written to `CustomMapData/slide_ai/probe_*.txt`.

## Smoothness and slow disks

The game's state writes can slow down (antivirus, slow disk, OneDrive syncing `Documents`): the AIs then decide from
older states and die more. The script spaces its states out by itself (60 to 250 ms). `tools\slow_disk.bat`
(administrator, once) excludes the state folder from Windows Defender scanning and from indexing.

## Maps

A plain `build_maps.bat` makes the "... AI python" copy of these 65 maps when it finds them under `Documents\Warcraft III\Maps`
(and rebuilds every "... AI python" copy already there):

Aerial Slide, Alpha Slide, Another Fking Slide, Another fking Murloc Slide, Back This (Forest, Invasion, Originhard,
Straight), Clowny Slide, Clusterfuck, Continental Slide, Crab Slide Edit, Crew Slide, DS, Dinosaur Slide, Doodad
Slide, Fullskill Renewal, Fullskill Re-Renewal, God Slide, Hardcore Slide, Hell of a Slide, Impossible Slide, Insane
Slide, Insane Slide 2, Murloc Slide 2, Murloc Slide 2023-2024, Murloc Slide lava version, Murloc Slide v6.0, Ninja
Escape, Northrend Slide, Ogre Slide, Penguin Slide, Peon Slide, Project Standy, Rocky Road, Slide Is Magic, Slide
Kitty Slide, Slide Makes Me Murloc, Slide Performance, SlideProject, SlideProject 2, Slide Chaos V2, Straightforward
Slide, TRYHARD, The Slide Garden, The Slide Garden 2024, The Slide Garden 2026, Troll Slide, Turtle Slide, Yet Another
Murloc Slide, Zergling Slide, slideme 1 to 6 and 8 to 15.

A map is found by its name, whatever its folder and its MEC export date; with several files for one map, the newest
(the latest export, then the file changed last) is used and `build_maps.bat` says so. Another MEC map: drop its file on
`build_maps.bat`. The map's own triggers (gates, teleports, ground that changes, regions that kill) are run beforehand
to learn what they do (`mapscript.py`): the ways of doing it met in these maps are known, not every possible one.

## Paths

- The `Documents\Warcraft III` folder is asked from Windows, so a Documents folder redirected to OneDrive or another
  disk works. The environment variable `SLIDE_AI_WC3` forces another folder.
- Maps are searched by name anywhere under `Documents\Warcraft III\Maps`.

## Files

- `AI_slide.bat` companion, `build_maps.bat` maps, `install.bat` private Python, `piloter.py`, `build_bridge_map.py`.
- `slide_ai/`: the model (`mapdata.py`, `mpq.py`, `level.py`, `terrain.py`, `hidden.py`, `scripted.py`, `pathmobs.py`,
  `portals.py`, `slides.py`, `switches.py`, `spawners.py`, `mortars.py`, `relief.py`, `physics.py`, `monsters.py`), the
  map's own triggers and rarer monsters (`mapscript.py`, `triggers.py`, `killers.py`, `mobs.py`, `lava.py`), the
  simulator (`env.py`), the planner (`fast_planner.py`, `versions.py`, `profiles.py`, `goals.py`, `order.py`, `refuges.py`), the
  bridge with the game (`live.py`, `bridge/control.lua`), and `planner.py` / `batch_env.py` (reference planner).
- `data/<map>/`: computed levels (a map updated under the same name is computed again); `data/keys.json`: key
  calibration.
- `tools/`: `install_python.ps1`, `warmup.py`, `make_release.py` (archive to share, `--python` to include the private
  Python), `slow_disk.bat`, `check_levels.py` (computes the levels of every map of a folder and reports those with no
  way to the end).
