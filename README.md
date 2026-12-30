# Slide AI: bots for Warcraft III slide maps

Up to 3 bots in *Max Escape Creation* (MEC) slide maps: they play with you (**coop**), against you (**race**), or in your place (**demo**).
They are steered by a program that runs beside the game, on a **copy** of each map ("... AI python"); your maps are never modified.

> Simpler: [slide-ai-inmap](https://github.com/shelchock/slide-ai-inmap), the same bots built into the maps, nothing to run.

## Start

Windows, Warcraft III Reforged.

1. Put the maps anywhere under `Documents\Warcraft III\Maps` (for instance from the MEC authors' server,
   https://cloud.maxslid.com/d/d694ab86e908401c9fa6/).
2. Warcraft closed, double-click **`build_maps.bat`**. It installs its own Python in the folder `python` (once: 250 MB, Internet needed, no
   administrator rights), then makes the copies of the [65 maps it knows](TECHNICAL.md#maps) in `Maps\slide_ai` and computes their
   levels (once: 15 to 50 minutes for all). Another MEC map: drop its file on `build_maps.bat`.
3. Double-click **`AI_slide.bat`** and keep its window open while you play.
4. In Warcraft: Custom game, folder `slide_ai`, a map, then type a command in the chat.

Keep Warcraft in front: the bots are steered with simulated key presses. You can type in the chat while they play.

## Commands

| Command | Effect |
|---|---|
| `-ai coop [1-3]` | the bots play with you, revive you and wait for you |
| `-ai race [racers] [rivals]` | you against the bots: a racer plays the map at its own pace, a rival stays on your level |
| `-ai demo [coop\|race]` | the bots play your hero too: `-ai demo coop 3` is yours and 2 bots |
| `-ai save [bot]` | you are dead: a bot comes to revive you first |
| `-ai best\|guardian\|rusher\|racer\|rival [bot]` | the role of a bot (the first one by default) |
| `-ai skill 1-5 [bot]` | the strength of all the bots, or of one (5: full) |
| `-ai follow <bot> [player\|auto]` | whom a bot follows: you by default, a player's number (1 = red), or its own choice |
| `-ai stop`, `-ai start`, `-ai remove` | pause, resume, remove the bots |
| `-sn 0\|1` | hide or show, for you, the names above the bots |
| `-restartLevel` | MEC's own command, for the first player: starts the level again, the bots included |

Every player can type the `-ai` commands. `coop` and `race` add the bots at the start of the level and leave the players where they are; `demo` begins at
the start of the level.

## Good to know

- **Several players**: one of them runs this program; everybody needs the "... AI python" map.
- **A problem?** `-ai log on` shows the details in the window and writes them in `logs\`.
- **Antivirus**: the simulated key presses and the download of Python may raise a false alarm.

More details: [TECHNICAL.md](TECHNICAL.md). Public domain ([Unlicense](LICENSE)).
