# Slide AI: play Warcraft III slide maps with bots

Slide AI adds up to 3 bots to Max Escape Creation (MEC) slide maps, in three modes:

- **coop**: the bots play with you, revive you and wait for you;
- **race**: you race against the bots;
- **demo**: the bots play everything, your hero included: you watch.

It works on a **copy** of each map (the "... AI" map); your original maps are never modified.

Without this program: [slide-ai-inmap](https://github.com/shelchock/slide-ai-inmap) has the same AI built into the
maps themselves (nothing to run beside the game). Its `make_maps.bat` uses this project to make the data of a new
version of a map.

## Requirements

- Windows and Warcraft III Reforged.
- **MEC maps only** (Max Escape Creation, in Lua). Not every MEC map has been tested, and some mechanics are not
  handled (monsters that teleport, casters that shoot, wandering monsters).

## Quick start

1. Download the maps you want to play (for instance from the MEC authors' server,
   https://cloud.maxslid.com/d/d694ab86e908401c9fa6/) and put them anywhere under `Documents\Warcraft III\Maps`.
2. Close Warcraft III and double-click **`build_maps.bat`**. The first time, it installs its own Python in the `python`
   folder (about 250 MB, Internet needed once, nothing installed on the system, no administrator rights). It makes the
   "... AI" copies of the **40 maps known to work** that it finds (list in [TECHNICAL.md](TECHNICAL.md#maps)) in
   `Documents\Warcraft III\Maps\slide_ai`, and computes their levels once:
   - about **11 minutes** for the 40 maps on a fast recent PC, roughly 15 to 30 minutes on an average one;
   - a few seconds to about a minute and a half per map;
   - another MEC map: drop its file on `build_maps.bat` (it may not work: not every MEC map has been tried);
   - the same map in several folders: the newest file is used.
3. Double-click **`AI_slide.bat`** (its window opens minimised in the taskbar: keep it open while you play).
4. In Warcraft III: Custom game, folder `slide_ai`, pick a map, then type **`-ai coop`**, **`-ai race`** or
   **`-ai demo`** in the chat.

Keep Warcraft in the foreground while the bots play: they are steered with simulated key presses, so opening the chat
or switching windows pauses them.

## Chat commands

| Command | Effect |
|---|---|
| `-ai coop [1\|2\|3]` | 1 to 3 bots play with you: 1 = best, 2 = best + guardian, 3 = best + guardian + rusher |
| `-ai race [racers] [rivals]` | race against the bots (`-ai race` = 1 racer + 1 rival) |
| `-ai demo` | the bots play everything, your hero included |
| `-ai stop` / `-ai start` / `-ai remove` | pause / resume / remove the bots |
| `-ai skill 1..5` | bot strength (5 = full) |
| `-ai log on\|off` | full details in the window, and logs saved to `logs\` (off by default) |
| `-ai follow <bot> <player\|auto>` | with other players: bot 1, 2 or 3 follows that player (1 = red) |
| `-sn 0\|1` | hide / show the names above the bots |

## What it does on your PC

- **Processor**: while the bots play, the companion uses about 10 % of one processor core per bot, at a lower priority
  than Warcraft. Computing the levels (`build_maps.bat`) uses 2 cores at a lower priority.
- **Disk**: the computed levels go to the `data` folder (a few MB per map). While you play, the game writes a small
  state file up to 16 times a second in `Documents\Warcraft III\CustomMapData\slide_ai` (once a second when no bot
  plays). Logs are written only after `-ai log on`.
- **Nothing keeps running**: closing the Slide AI window stops everything (no service, no background task).
- **The "... AI" map** is 15 to 25 KB bigger than the original, and costs almost nothing when no bot is used.

## Multiplayer (experimental)

Only the player who types `-ai` needs Slide AI; the others just join with the "... AI" map. Leave some player slots
free for the bots. The bots help every player: the guardian follows the last one, best the middle of the pack, the
rusher the front (a player who does not move is ignored). It has been tried online with one player only: a desync with
several players is possible.

## Antivirus

Everything is plain text (`.bat`, `.ps1`, `.py`, `.lua`): you can read it before running it. `install.bat` downloads
Python from python.org (checked by its hash), which some antivirus programs find suspicious, as they may the simulated
key presses. If your antivirus flags the files, it is a false positive.

More details (how the bots plan, the profiles, every command): [TECHNICAL.md](TECHNICAL.md).
