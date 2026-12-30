
-- ===================================================================================
-- slide_ai: heroes piloted by a Python program (the planner): co-op, race and demo modes.
-- Appended to the end of war3map.lua by slide_ai/build_bridge_map.py --script control.
--
-- Game -> Python: Documents\Warcraft III\CustomMapData\slide_ai\state_0.txt and state_1.txt, in turn,
-- every 40 ms (Warcraft never rewrites the file Python has just read: always writing the same one,
-- the write sometimes took 10 to 130 ms):
--   S tick x y facing remaining turnRate sliding alive level appliedSeq appliedTick session cmdIndex reads
--     misses meteor keys appliedTarget keyMargin texts keyTarget fly speedZ lastZ oldDiffZ   (local hero)
--   S1 ... (same fields)                                                  (the other piloted heroes)
--   m <10 characters per monster>  (monsters within 1400 units of a hero; 2600 one state out of 4; a monster
--     that does not move is sent one state out of 8): id (3), x (3), y (3), facing (1), in base 64 (packMonster)
--   M id x y facing ; ...     (same in plain text: only the monsters outside the bounds of the compact format)
--   n <11 characters per monster>  (spawner monsters within 2600 units: handle (4), x, y, facing)
--   N handle x y facing ; ... (same in plain text, outside the bounds of the compact format)
--   B id alive x y ; ...      ("clickable" monsters of the heroes' levels: to be shot with a meteor)
--   I x y ; x y ...          (meteors still on the ground in the heroes' levels)
--   Z id id ...  Y id id ...  (monsters of the heroes' levels taken away since they were seen, those switched off)
--   O ; player x y facing sliding alive level ; ...   (the other human players; not the host)
--   F H host ; ai player ; ...  (the host's player id, the players the AIs are asked to follow: -ai follow)
--   U ; player ai ; ...         (dead players who asked for help, oldest first: -ai save; ai 0: any of them)
--   A request mode count roles paused log skills map   (a role per AI, then "0:role" for the host's hero in demo; a skill
--                               per hero, the host's first; both may change during a game, without a new request)
--   W id tick id tick ...      (mortars: the tick of the last shell of each, those of the last 10 s; MEC's sensor
--                               of a mortar, unit Ei01, is hit by its shells and holds its monster id)
--   K ...  (events received per candidate key)    P ...  (measurements, see perf)
-- Python -> game:
--   keys (see setupKeys): 4 keys per command, the last one names the hero;
--   B then the final key: this hero waits, stopped;
--   files slide_ai\cmd_<session>_<n>.txt at setup (read every 0.5 s for 60 s
--   after the launch or an -ai command, and as long as the companion has not sent its keys and its
--   handshake): "R vk0 ... vk19" (key roles), "L ..." (handshake), "M text" (message);
--   the same files during play, only while no key gets through (chat open, Warcraft behind another window: own.relay):
--   "C seq angle tick -2 hero" (angle -1: stop), "H hero 1" (wait), several separated by "|".
-- The lines between "-- <dev>" and "-- </dev>" (the probe: -probe ...) are not put in the maps of the players
-- (build_bridge_map.py, but with --dev).
-- Modes (chat command -ai): coop (the AIs help the player), race (the player against the AIs, "solo"
-- level progression: everyone advances alone; fast death and respawn, endless lives) and demo (the AIs
-- also play the player's hero). Each AI hero belongs to a computer player, else to a free slot.
-- Time is counted in steps of 10 ms (tick).
-- ===================================================================================
do
    local PERIOD = 0.01
    local STATE_EVERY = 6                 -- 60 ms (16 states/s; the AIs decide 11 times a second): fewer file writes
    -- states further apart when writing is expensive (measured in game: 2 to 13 ms per write depending on the game,
    -- with stutters at 13 ms; 36 to 48 ms for minutes on 2026-11-09, see README): 60 ms above
    -- 3 ms per write, 80 ms above 5 ms, 120 ms above 10 ms, 160 ms above 20 ms, 250 ms above 30 ms
    local stateEvery = STATE_EVERY
    -- Monsters sent in each state: those a hero can meet within the planner's horizon (2 s: 1100 units of slide plus
    -- the monster's own move), i.e. within NEAR_RADIUS; the others, up to MONSTER_RADIUS, one state out of FAR_EVERY
    -- (the companion only needs to have seen them before they matter). A monster that has not moved for STILL_AFTER
    -- states (static monsters, clickable ones) is sent one state out of STILL_EVERY. Measured on the games of
    -- 2026-11-10 (Impossible Slide, 150 to 160 monsters per state): 4.4 kB -> 1.0 kB per state with the compact line.
    local NEAR_RADIUS = 1400
    local FAR_EVERY = 4
    local MONSTER_RADIUS = 2600
    local STILL_AFTER = 3
    local STILL_EVERY = 8
    local lastSent = {}                   -- monster id -> packed position last looked at (x * 2^18 + y)
    local stillFor = {}                   -- monster id -> states in a row at that position
    local states = 0
    local stateFile = 1                   -- state file written last (0 or 1)
    local IDLE_STATE_EVERY = 100          -- nobody uses the AI: one state a second
    local stateMode = nil                 -- aiMode at the last state
    local IDLE_AFTER_KEYS = 300           -- (3 s without a key of the companion)
    local SETUP_READ_EVERY = 50           -- setup: one file read every 0.5 s (never during play)
    local SETUP_TIME = 6000               -- 60 s after the launch or an -ai command
    local setupUntil = SETUP_TIME
    local namesSeq = -1                   -- request (aiSeq) for which the companion made its handshake
    local ICON_ABILITY = 1097690227       -- FourCC("Amls"), like the map's File library
    local ticks = 0
    local failed = false
    local WALK_REORDER_ANGLE = 20
    -- Walk order towards a near point, renewed before reaching it: towards a point 1500 units away,
    -- the path Warcraft chose strayed from the straight line (120 deg instead of 135, death in the grass at
    -- the start of Back This, 2026-11-08); at 250 units, there is no path to search.
    local WALK_TARGET_DIST = 250
    local WALK_RENEW_DIST = 120
    local MOVE_ORDER = 851986             -- OrderId("move")
    -- Meteors: picked up when the hero walks over them, thrown at a "clickable" monster in range.
    local METEOR_NORMAL = FourCC("MND1")
    local METEOR_CHEAT = FourCC("MCD1")
    local PICKUP_RADIUS = 120
    local THROW_RANGE_DEFAULT = 600
    local pickRect = nil
    local meteorErrorShown = false
    -- keyboard commands
    local KEY_IDLE = 30                   -- setup: files read only after 0.3 s without a key
    local keyStage, keyDigits = 0, {0, 0, 0, 0}
    -- A command is 4 keys posted together; the game delivers the keys in batches (about 0.2 s apart), so the keys of
    -- one command arrive together or, at worst, in two consecutive batches. A sequence left unfinished for longer than
    -- that is dead (chat opened in the middle, window change): it must not swallow the first keys of the next
    -- command, which then read as another command (a STOP, or a wrong slot).
    local KEY_SEQUENCE_TIMEOUT = 50       -- 0.5 s
    local keyStageTick = -100000          -- tick of the last key of the sequence being received
    local keyCount = 0
    local lastKeyTick = -100000
    -- Candidate keys (Python keeps those the game receives without a screenshot: F13 takes one).
    -- Role of a key = (group, value): groups 0 = A, 1 = B (shared), 2 = final key of hero 0,
    -- 3 = of hero 1. By default candidate number i plays the role ((i // 4) % 4, i % 4); after its
    -- calibration, Python sends the list of the 16 chosen keys (command "R" in a file): role r = (r // 4,
    -- r % 4) for the r-th. The game confirms it in its state (line R: number of roles, checksum).
    local KEY_CANDIDATES = {0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,  -- F13..F24
                            0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F,                           -- non attribuees
                            0x97, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F, 0xE8, 0x0E, 0x0F}
    local keyHits = {}
    local roleOf = {}                     -- key code -> {group, value}
    local rolesSum = 0                    -- checksum of the list sent by Python (0: default)
    local rolesCount = 0
    -- hero names (planner version): small text under each piloted hero
    local heroNames = {}                  -- hero index -> name
    -- AI: mode chosen in the chat (-ai ...), passed to the Python companion by line A of the state
    local MAX_AI = 3                      -- 4 keys per AI: 3 AIs = 24 of the ~31 usable keys (4 AIs = 28 would still fit)
    -- Roles of the AIs (slide_ai/profiles.py): the word typed in the game, the name shown above the hero
    -- versus only: a "racer" plays the whole map on its own (it passes the levels without waiting for the player, and
    -- waits at the end of the last one); a "rival" (and every other profile) waits for the player at the end of each
    -- level and starts again with the player when the player dies.
    local PROFILE_LABEL = {best = "Best", rusher = "Rusher", guardian = "Guardian", racer = "Racer", rival = "Rival"}
    local DEFAULT_PROFILES = {"best", "guardian", "rusher"}      -- AI 1, AI 2, AI 3 when none is asked
    local MAP_ID = "__SLIDE_AI_MAP__"     -- replaced when the map is built (name of the original file)
    local aiMode = "none"                 -- "none", "coop", "versus" (-ai race)
    local aiDemo = false                  -- -ai demo coop / race: the companion plays your hero too, under the same rules
    local aiCount = 0
    local aiProfiles = {}                 -- AI number k -> its role (best, rusher, guardian, racer, rival)
    local aiPaused = false
    local aiWaiting = false               -- the AI heroes are held still until the companion has taken the request
    local aiLog = false
    local noCmdTicks, noCmdWarned = 0, false
    local noCmdDetail = nil               -- line NC of the state once the warning has been shown
    local aiSkills = {}                   -- AI number k (0: the host's hero in demo) -> its strength, 1 to 5 (nil: 5, full)
    local aiSeq = 0                       -- request number (the companion reconfigures itself on each change)
    local companionSeen = false
    local nextLevelOrig = nil
    local HOLD_LOCK = 60                  -- 0.6 s: commands already on their way ignored after a stop at the finish
    local humanDead = false
    local namesText = ""
    local nameTags, nameTagText = {}, {}
    local namesHidden = {}                -- -sn 0 / -sn 1 (like MEC's own -sn): player id -> does not see the names of the AIs
    local NAME_HEIGHT = 0.018             -- size of the text (~8 pt)
    local GRID = 9                        -- slots of 0.09 s (one planner step)
    local SLOTS = 16                      -- the slot number is given modulo 16 (1.44 s)
    -- Measurements (micro-freezes): os.clock is the real elapsed time on Windows.
    local clock = os and os.clock
    local perf = {last = nil, h50 = 0, h100 = 0, work = 0, write = 0, read = 0,
                  gap = 0, step = 0, gapShown = 0, stepShown = 0, windowStart = 0,
                  writeMax = 0, writeShown = 0, buildMax = 0, buildShown = 0,
                  preloadMax = 0, preloadShown = 0, genEndMax = 0, genEndShown = 0,
                  genStartMax = 0, genStartShown = 0, winWrite = 0, winCount = 0, readMax = 0, vain = 0}
    local session = 0
    local cmdIndex = 1
    local misses = 0                      -- reads without a file for the expected number
    local reads = 0
    local totalMisses = 0
    local SKIP_AFTER_MISSES = 10          -- 0.3 s without a file: move on to the next number

    -- State of each piloted hero (1: local player; 2+: the AI heroes)
    local function newHero(index)
        return {index = index, pending = {}, appliedSeq = -1, appliedTick = -1, appliedTarget = -1,
                keyMargin = 0, keyTarget = -1, lastWalkAngle = nil, castLockUntil = 0, nextThrow = 0,
                deadSince = nil, lastSeq = -1}
    end
    local heroes = {newHero(0)}           -- heroes[1]: local player; heroes[k + 1]: AI number k
    local aiEscs = {}                     -- AI number k -> its escaper
    local followOf = {}                   -- AI k -> player id it follows (-ai follow k p), nil: chosen by the companion
    local saves = {}                      -- -ai save: {player = id, ai = the AI asked for, 0: any}, oldest first (line U)
    local recentDeaths = {}               -- {id, x, y, cause, at}: what killed the latest heroes (line X of the state)
    local levelsPatched = false
    local REVIVE_AFTER = 600              -- 6 s: an AI hero still dead -> recreated at the start of its level

    local function memoryKb()
        local ok, kb = pcall(collectgarbage, "count")
        return ok and kb or -1
    end

    -- Multiplayer (2026-11-27): every machine runs this script, and Warcraft needs them all to do exactly the same. The
    -- companion runs on ONE of them, its "pilot": its keys reach every machine through the network, in the same turn (a key
    -- event is synchronised, like MEC's async clicks), and every machine applies them to the AIs' heroes. What only the
    -- pilot's machine has (the companion's files) is sent to the others with BlzSendSyncData before it changes anything;
    -- the states are written by the pilot's machine alone.
    -- The host is another thing (2026-12-22): the player who called the AIs last, hero 0 of the companion: theirs are the
    -- level, the race, the hero played in demo. Every player may command; the one who has the companion need not be the one
    -- who types. The pilot is found by the companion's files: until then the host's machine looks for them, and all of them
    -- once somebody has called the AIs.
    local hostId = nil
    local hostLeft = false                -- the host has just changed: the one before left the game
    local pilotId = nil                   -- the player whose machine runs the companion (nil: not found yet)

    local function inGame(p)
        return GetPlayerController(Player(p)) == rawget(_G, "MAP_CONTROL_USER")
            and GetPlayerSlotState(Player(p)) == PLAYER_SLOT_STATE_PLAYING
    end

    local function hostPlayerId()
        if hostId == nil then
            -- before any -ai: the first human player of the game (the same on every machine), else this machine's
            for p = 0, bj_MAX_PLAYERS - 1 do
                if inGame(p) then
                    hostId = p
                    break
                end
            end
            hostId = hostId or GetPlayerId(GetLocalPlayer())
        elseif not inGame(hostId) then
            -- the host left the game: the next human player still there (the AIs waited for the hero that was left behind)
            for p = 0, bj_MAX_PLAYERS - 1 do
                if inGame(p) then
                    hostId, hostLeft = p, true
                    break
                end
            end
        end
        return hostId
    end

    local function isPilotMachine()
        local here = GetPlayerId(GetLocalPlayer())
        if pilotId ~= nil then
            return here == pilotId
        end
        return here == hostPlayerId() or aiMode ~= "none"
    end

    -- (the host's escaper: hero 0 of the companion, the same on every machine; it used to be this machine's own player)
    local function localEscaper()
        local escapers = MEC_core and MEC_core.getEscapers()
        return escapers and escapers:get(hostPlayerId())
    end

    local function heroEscaper(h)
        if h.index == 0 then
            return localEscaper()
        end
        return aiEscs[h.index]
    end

    -- the `require` of MEC's bundle is local to it: build_bridge_map.py exports it as SLIDE_AI_REQUIRE
    local function mecRequire(name)
        if not SLIDE_AI_REQUIRE then
            return nil
        end
        local ok, m = pcall(SLIDE_AI_REQUIRE, name)
        if ok and type(m) == "table" then
            return m
        end
        return nil
    end

    -- <dev>
    -- ------------------------------------------------------------------------------------------------------------------
    -- Probe: what the GAME itself concludes about the ground, to calibrate the companion's model (2026-11-13).
    -- Three classes per point, letters S (slide), W (walk), D (death), N (none / not a MEC terrain):
    --   G  the native GetTerrainType (nearest vertex)             V  MEC's own getTerrainType (vToto's diamonds)
    --   F  what the terrain check concludes: V, then the death tolerance (s: forgiven towards ice, w: towards walking ground,
    --      D: touched = the hero is lost, it stops and dies timeToKill later)
    -- ------------------------------------------------------------------------------------------------------------------
    local probe = {trace = false}
    local probeKindOfId = nil

    function probe.types()
        local g = mecRequire("globals")
        if not g or not g.getUdgTerrainTypes then
            return nil
        end
        local ok2, types = pcall(g.getUdgTerrainTypes)
        if ok2 then
            return types
        end
        return nil
    end

    function probe.kind(t)
        if not t then
            return "N"
        end
        local k = t:getKind()
        if k == "slide" then
            return "S"
        elseif k == "walk" then
            return "W"
        elseif k == "death" then
            return "D"
        end
        return "N"
    end

    function probe.nativeKind(types, x, y)
        if not probeKindOfId then
            probeKindOfId = {}
            for _, t in pairs(types.data) do
                probeKindOfId[t:getTerrainTypeId()] = probe.kind(t)
            end
        end
        return probeKindOfId[GetTerrainType(x, y)] or "N"
    end

    -- the terrain check of MEC (CheckTerrainActions / measureDeathTerrainTouch), on the type found at (x, y)
    function probe.final(types, x, y, t)
        if not t then
            return "N"
        end
        local k = probe.kind(t)
        if k ~= "D" then
            return k
        end
        local tol = t:getToleranceDist()
        if tol == 0 then
            return "D"
        end
        local radius = 20
        while radius <= tol do
            local angle = 0
            while angle < 360 do
                local tt = types:getTerrainType(x + radius * CosBJ(angle), y + radius * SinBJ(angle))
                if not tt or probe.kind(tt) ~= "D" then
                    return probe.kind(tt) == "S" and "s" or "w"
                end
                angle = angle + 5
            end
            radius = radius + 20
        end
        return "D"
    end

    function probe.classes(types, x, y)
        local t = types:getTerrainType(x, y)
        return probe.kind(t), probe.nativeKind(types, x, y), probe.final(types, x, y, t)
    end

    function probe.rle(cells)
        local out, last, n = {}, nil, 0
        for i = 1, #cells do
            local c = cells[i]
            if c == last then
                n = n + 1
            else
                if last then
                    out[#out + 1] = last .. n
                end
                last, n = c, 1
            end
        end
        if last then
            out[#out + 1] = last .. n
        end
        return table.concat(out)
    end

    -- line G of the state (probe trace on): for every hero, V N F at its position
    function probe.traceLine(heroList)
        local types = probe.types()
        if not types then
            return nil
        end
        local parts = {"G"}
        for _, h in ipairs(heroList) do
            local esc = heroEscaper(h)
            if esc and esc:getHero() then
                local ok, v, n, f = pcall(probe.classes, types, esc:getHeroX(), esc:getHeroY())
                if ok then
                    parts[#parts + 1] = string.format("%d %s%s%s", h.index, v, n, f)
                end
            end
        end
        return #parts > 1 and table.concat(parts, " ; ") or nil
    end

    local probeDeathHook = false
    -- </dev>

    -- to everybody / to the player who typed the command
    local function say(text)
        DisplayTimedTextToPlayer(GetLocalPlayer(), 0, 0, 8, "|cff00ff00AI|r: " .. text)
    end
    local function tell(text)
        DisplayTimedTextToPlayer(GetTriggerPlayer() or GetLocalPlayer(), 0, 0, 12, "|cff00ff00AI|r: " .. text)
    end

    local function currentLevel(esc)
        local levels = MEC_core.getLevels()
        return levels and levels:getCurrentLevel(esc)
    end

    -- Monsters of the heroes' levels and of the next ones (getMonstersAll: the ~2500 monsters of the map,
    -- going through them 25 times a second cost the game).
    local function monsterLists(levelsOfHeroes)
        local lists, seen = {}, {}
        local ok = pcall(function()
            local levels = MEC_core.getLevels()
            for _, lv in ipairs(levelsOfHeroes) do
                for _, l in ipairs({lv, levels and levels.get and levels:get(lv.id + 1)}) do
                    if l and l.monsters and l.monsters.data and not seen[l] then
                        seen[l] = true
                        lists[#lists + 1] = l.monsters.data
                    end
                end
            end
        end)
        if not ok or not lists[1] then
            lists = {MEC_core.getMonstersAll()}
        end
        return lists
    end

    -- Compact monster record: 10 characters, id (3), x (3), y (3), facing (1), each digit in base 64 (alphabet of
    -- live.py MONSTER_ALPHABET: no quote, no backslash, nothing a preload file would escape). x and y are rounded to
    -- the unit and offset by 2^17 (maps are at most +-30 720 wide); the facing is given to 5.6 degrees (the companion
    -- only uses it to tell which way a monster it has never seen moving is going). nil: out of range (written in clear).
    local PACK_OFFSET = 131072
    local PACK_RANGE = 262144
    local PACK_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    local packByte = {}
    for i = 1, 64 do
        packByte[i - 1] = string.byte(PACK_ALPHABET, i)
    end

    local function packMonster(id, ix, iy, facing)
        local x, y = ix + PACK_OFFSET, iy + PACK_OFFSET
        if id < 0 or id >= PACK_RANGE or x < 0 or x >= PACK_RANGE or y < 0 or y >= PACK_RANGE then
            return nil
        end
        local f = math.floor((facing % 360) * 64 / 360) % 64
        return string.char(
            packByte[id // 4096], packByte[(id // 64) % 64], packByte[id % 64],
            packByte[x // 4096], packByte[(x // 64) % 64], packByte[x % 64],
            packByte[y // 4096], packByte[(y // 64) % 64], packByte[y % 64],
            packByte[f])
    end

    -- Same for a spawned monster, whose identifier is a handle (above 2^20): 11 characters, the handle on 4.
    local function packSpawned(id, ix, iy, facing)
        local x, y = ix + PACK_OFFSET, iy + PACK_OFFSET
        if id < 0 or id >= 16777216 or x < 0 or x >= PACK_RANGE or y < 0 or y >= PACK_RANGE then
            return nil
        end
        local f = math.floor((facing % 360) * 64 / 360) % 64
        return string.char(
            packByte[id // 262144], packByte[(id // 4096) % 64], packByte[(id // 64) % 64], packByte[id % 64],
            packByte[x // 4096], packByte[(x // 64) % 64], packByte[x % 64],
            packByte[y // 4096], packByte[(y // 64) % 64], packByte[y % 64],
            packByte[f])
    end

    -- MEC's own globals, when its `require` is there (looked at once): the shots of its casters are nowhere else
    -- (one table for all that follows the map's own script: Lua allows 200 local variables in a function)
    local own = {engine = nil, casters = false, delivered = {}, watches = {}, types = nil, found = {}, units = {}, at = nil,
                 nextRead = 0, unread = 0, always = false, period = 9}
    function own.look()
        own.engine = {udg_spawned_monster_units = {}}
        pcall(function()
            local g = SLIDE_AI_REQUIRE and SLIDE_AI_REQUIRE("globals")
            if g and g.udg_spawned_monster_units then
                own.engine = g
                own.casters = next(g.getUdgCasterTypes():getAll()) ~= nil
                own.spawners = SLIDE_AI_REQUIRE("src.core.04_STRUCTURES.MonsterSpawn.MonsterSpawn").MonsterSpawn.anyMonsterUnitId2MonsterSpawn
            end
        end)
    end

    -- The units of these spawners ({[spawner] = true}), from MEC's own lists: the states are written on the pilot's computer only, and a
    -- group is not to be gone through there (nothing of the game is to be used on one computer only). ForGroup: an older MEC
    function own.eachSpawned(of, what)
        if own.spawners then
            for _, u in pairs(own.engine.udg_spawned_monster_units) do
                local ms = own.spawners:get(GetHandleId(u))
                if ms and of[ms] then
                    what(u)
                end
            end
            return
        end
        for ms in pairs(of) do
            if ms.monsters then
                ForGroup(ms.monsters, function() what(GetEnumUnit()) end)
            end
        end
    end

    -- Clickable monsters of a level (the list is looked up again every 2 s: restarting a level makes new monsters)
    local clickables = {}
    -- own.delivered: unit types of the monsters a meteor carried to a region brings down (killers.py)
    for ty in string.gmatch("__SLIDE_AI_DELIVERED__", "[^,_]+") do
        if #ty == 4 then
            own.delivered[FourCC(ty)] = true
        end
    end
    local seenAlive = {}                  -- monster id -> seen alive (line Z: those taken away since)
    local lastShell = {}                  -- mortar monster id -> tick of its last shell (line W)
    local shellTrig = nil
    local SENSOR_TYPE = FourCC("Ei01")    -- (Death/MortarSplash: SENSOR_TYPE_ID)
    local function setupShells()
        shellTrig = CreateTrigger()
        for i = 0, bj_MAX_PLAYER_SLOTS - 1 do
            TriggerRegisterPlayerUnitEvent(shellTrig, Player(i), EVENT_PLAYER_UNIT_DAMAGING, nil)
        end
        TriggerAddAction(shellTrig, function()
            local target = BlzGetEventDamageTarget()
            if target and GetUnitTypeId(target) == SENSOR_TYPE then
                lastShell[GetUnitUserData(target)] = ticks
            end
        end)
    end
    local function clickableMonsters(lv)
        local c = clickables[lv]
        if not c or ticks - c.at > 200 then
            c = {at = ticks, list = {}}
            if lv.monsters and lv.monsters.data then
                for _, m in pairs(lv.monsters.data) do
                    if m.mt and m.mt.isClickable and m.mt:isClickable() then
                        c.list[#c.list + 1] = m
                    elseif next(own.delivered) and m.u and (own.delivered[GetUnitTypeId(m.u)] or own.delivered[m]) then
                        own.delivered[m] = true       -- (once it is taken away its type is gone)
                        c.list[#c.list + 1] = m
                    end
                end
            end
            clickables[lv] = c
        end
        return c.list
    end

    local function heldMeteor(hero)
        local item = UnitItemInSlot(hero, 0)
        if item then
            local id = GetItemTypeId(item)
            if id == METEOR_NORMAL or id == METEOR_CHEAT then
                return item
            end
        end
        return nil
    end

    local function handleMeteor(h, esc)
        local hero = esc:getHero()
        if not hero or not esc:isAlive() then
            return
        end
        local hx, hy = GetUnitX(hero), GetUnitY(hero)
        local item = heldMeteor(hero)
        if not item then
            if UnitItemInSlot(hero, 0) then
                return
            end
            -- made where the hero is, never around (0, 0) and moved: the game cuts a rect at the world's edge when it is
            -- made, and slideme14's world ends at y = 0 (a rect of no height: no meteor was ever picked up there)
            local x0, y0, x1, y1 = hx - PICKUP_RADIUS, hy - PICKUP_RADIUS, hx + PICKUP_RADIUS, hy + PICKUP_RADIUS
            if pickRect then
                SetRect(pickRect, x0, y0, x1, y1)
            else
                pickRect = Rect(x0, y0, x1, y1)
            end
            local found = nil
            EnumItemsInRect(pickRect, nil, function()
                local it = GetEnumItem()
                if not found and GetItemTypeId(it) == METEOR_NORMAL and GetWidgetLife(it) > 0 then
                    found = it
                end
            end)
            if found then
                UnitAddItem(hero, found)
            end
            return
        end
        if ticks < h.nextThrow or esc:isSliding() then
            return          -- a meteor can only be thrown while walking
        end
        local range = THROW_RANGE_DEFAULT
        local abil = BlzGetItemAbility(item, FourCC("A002"))
        if abil then
            local r = BlzGetAbilityRealLevelField(abil, ABILITY_RLF_CAST_RANGE, 0)
            if r and r > 0 then
                range = r
            end
        end
        local lv = currentLevel(esc)
        for _, list in ipairs(monsterLists({lv})) do
            for _, m in pairs(list) do
                local u = m.u
                if u and m.mt and m.mt.isClickable and m.mt:isClickable() and IsUnitAliveBJ(u) then
                    local dx, dy = GetUnitX(u) - hx, GetUnitY(u) - hy
                    if dx * dx + dy * dy <= (range - 10) * (range - 10) then
                        local owner = GetOwningPlayer(hero)
                        if IsUnitVisible(u, owner) then
                            UnitUseItemTarget(hero, item, u)
                            h.nextThrow = ticks + 50
                            h.castLockUntil = ticks + 80
                            return
                        elseif ticks >= (h.showUntil or 0) then
                            -- the game refuses a throw at a monster its player does not see (a level without a visible area: the AIs
                            -- stood beside it for minutes, Impossible Slide Vtest level 4, 2026-12-30): shown to him for 3 s
                            h.showUntil = ticks + 300
                            local shown = CreateFogModifierRadius(owner, FOG_OF_WAR_VISIBLE, GetUnitX(u), GetUnitY(u), 256, true, true)
                            local timer = CreateTimer()
                            FogModifierStart(shown)
                            TimerStart(timer, 3, false, function()
                                DestroyFogModifier(shown)
                                DestroyTimer(timer)
                            end)
                        end
                    end
                end
            end
        end
    end

    local function anglesDiff(a, b)
        local d = (a % 360) - (b % 360)
        if d < -180 then d = d + 360 end
        if d > 180 then d = d - 360 end
        return d
    end

    local function writeFile(name, text)
        if not isPilotMachine() then
            return
        end
        local cs = clock and clock()
        PreloadGenClear()
        PreloadGenStart()
        local c0 = clock and clock()
        if cs and c0 - cs > perf.genStartMax then perf.genStartMax = c0 - cs end
        for i = 1, #text, 250 do
            Preload(string.sub(text, i, i + 249))
        end
        local c1 = clock and clock()
        PreloadGenEnd(name)
        if c0 then
            local c2 = clock()
            if c1 - c0 > perf.preloadMax then perf.preloadMax = c1 - c0 end
            if c2 - c1 > perf.genEndMax then perf.genEndMax = c2 - c1 end
        end
    end

    local function readCommand(wait)          -- wait: the same number is looked for until it is there
        local original = BlzGetAbilityIcon(ICON_ABILITY)
        Preloader(string.format("slide_ai/cmd_%d_%d.txt", session, cmdIndex))
        local text = BlzGetAbilityIcon(ICON_ABILITY)
        BlzSetAbilityIcon(ICON_ABILITY, original)
        if text == nil or text == original then
            misses = misses + 1
            totalMisses = totalMisses + 1
            if misses >= SKIP_AFTER_MISSES and not wait then
                cmdIndex = cmdIndex + 1
                misses = 0
            end
            return nil
        end
        reads = reads + 1
        misses = 0
        cmdIndex = cmdIndex + 1
        return text
    end

    -- Key roles chosen by Python: "R vk0 vk1 ... vk15" (decimal codes)
    local function receiveRoles(text)
        local list = {}
        for v in string.gmatch(text, "%d+") do
            list[#list + 1] = tonumber(v)
        end
        roleOf, rolesSum = {}, 0
        for r, vk in ipairs(list) do
            roleOf[vk] = {(r - 1) // 4, (r - 1) % 4}
            rolesSum = (rolesSum + vk * r) % 100000
        end
        rolesCount = #list
    end

    -- In the queue of a hero, by time; the newest command for a tick replaces the one already there
    function own.enqueue(h, c)
        for j, o in ipairs(h.pending) do
            if o.target == c.target then
                table.remove(h.pending, j)
                break
            end
        end
        local i = #h.pending + 1                              -- (after the removal: otherwise out of the list)
        for j, o in ipairs(h.pending) do
            if o.at > c.at then
                i = j
                break
            end
        end
        table.insert(h.pending, i, c)
    end

    -- Command in a file: "C seq angle tick [kf [hero]]" (angle -1: stop). kf: keys accepted from this tick on
    -- (-1: refused, Python switched to files; -2: unchanged). Several commands (one per hero)
    -- can share a file, separated by "|": a single read (~38 ms) for both heroes.
    local function receiveOne(text)
        local seq, angle, at, kf, hi = string.match(text,
            "^%s*C (%-?%d+) (%-?[%d%.]+) ?(%-?%d*) ?(%-?%d*) ?(%-?%d*)")
        seq, angle, at, kf, hi = tonumber(seq), tonumber(angle), tonumber(at), tonumber(kf), tonumber(hi)
        local h = heroes[(hi or 0) + 1]
        if not seq or not angle or not h or seq == h.lastSeq then
            return
        end
        h.lastSeq = seq
        if h.hold and ticks < (h.holdUntil or 0) then
            return
        end
        at = at and at > 0 and at or ticks
        if at < ticks - 50 then
            return                                            -- left over from before
        end
        h.hold = false
        h.keyTarget, h.keyMargin = at, at - ticks
        own.enqueue(h, {seq = seq, angle = math.max(angle, 0), stop = angle < 0 or nil, at = math.max(at, ticks), target = at})
    end

    -- Names sent by Python when the companion starts ("L ..."): used as a handshake (the game sends them back in
    -- its state); the names shown come from the mode chosen in the chat
    local function receiveNames(text)
        namesText = text
        if text ~= "compagnon" then
            -- the companion has taken a request: "names@seq" (seq = the aiSeq it read in line A); without "@seq"
            -- (older companion), the current request
            local seq = string.match(text, "@(%d+)$")
            namesSeq = seq and tonumber(seq) or aiSeq
        end
        if not companionSeen then
            companionSeen = true
            say("companion connected")
        end
    end

    -- Text under each living hero; hidden otherwise
    local function updateNameTags()
        local seen = not namesHidden[GetPlayerId(GetLocalPlayer())]
        for _, h in ipairs(heroes) do
            local name = heroNames[h.index]
            local esc = heroEscaper(h)
            local tag = nameTags[h.index]
            if name and esc and esc:getHero() and esc:isAlive() then
                if not tag then
                    tag = CreateTextTag()
                    SetTextTagPermanent(tag, true)
                    nameTags[h.index] = tag
                end
                if nameTagText[h.index] ~= name then
                    SetTextTagText(tag, name, NAME_HEIGHT)
                    SetTextTagColor(tag, 255, 210, 60, 200)
                    nameTagText[h.index] = name
                end
                SetTextTagPos(tag, esc:getHeroX() - 7 * string.len(name), esc:getHeroY() - 90, 0)
                SetTextTagVisibility(tag, seen)
            elseif tag then
                SetTextTagVisibility(tag, false)
            end
        end
    end

    -- the hero waits, stopped (on foot: stop order) until its next command
    local function holdHero(h)
        h.hold = true
        h.pending, h.lastWalkAngle, h.walkX, h.walkY = {}, nil, nil, nil
        local esc = heroEscaper(h)
        local hero = esc and esc:getHero()
        if hero and not esc:isSliding() then
            pcall(IssueImmediateOrder, hero, "stop")
        end
    end

    local function receiveCommand(text)
        if string.sub(text, 1, 2) == "M " then          -- message du compagnon
            say(string.sub(text, 3))
            return
        end
        if string.sub(text, 1, 2) == "L " then
            receiveNames(string.sub(text, 3))
            return
        end
        if string.sub(text, 1, 2) == "R " then
            receiveRoles(string.sub(text, 3))
            return
        end
        for part in string.gmatch(text, "[^|]+") do
            local hi, on = string.match(part, "^H (%d+) (%d+)")     -- "H hero 1": this hero waits (stopped)
            local h = hi and heroes[tonumber(hi) + 1]
            if h and on == "1" then
                holdHero(h)
            elseif h then
                h.hold = false
            elseif not hi then
                receiveOne(part)
            end
        end
    end

    -- What the pilot's machine read in the companion's files, to every machine (BlzSendSyncData: the event reaches them all
    -- in the same turn, its own included). In pieces of 200 characters. Without the natives (tests): at once.
    local SYNC_PREFIX = "SLIDEAI"
    local syncParts = {}                  -- player id -> the pieces received
    local SendSync = rawget(_G, "BlzSendSyncData")                -- (absent in the tests)
    local RegisterSync = rawget(_G, "BlzTriggerRegisterPlayerSyncEvent")
    local function sendToAll(text)
        if not (SendSync and RegisterSync) then
            pilotId = GetPlayerId(GetLocalPlayer())
            receiveCommand(text)
            return
        end
        local n = math.max(1, math.ceil(#text / 200))
        for k = 1, n do
            SendSync(SYNC_PREFIX, string.format("%d/%d:", k, n) .. string.sub(text, (k - 1) * 200 + 1, k * 200))
        end
    end

    local function onSync()
        local from = GetTriggerPlayer() and GetPlayerId(GetTriggerPlayer()) or hostPlayerId()
        if pilotId ~= nil and from ~= pilotId then
            return                             -- (a second companion: the first one found has the AIs)
        end
        local data = BlzGetTriggerSyncData() or ""
        local k, n, body = string.match(data, "^(%d+)/(%d+):(.*)$")
        k, n = tonumber(k), tonumber(n)
        if not k then
            return
        end
        local parts = syncParts[from] or {}
        syncParts[from] = parts
        parts[k] = body
        if k == n then
            local all = {}
            for i = 1, n do
                all[i] = parts[i] or ""
            end
            syncParts = {}
            pilotId = from                     -- (only a companion writes these files)
            receiveCommand(table.concat(all))
        end
    end

    local function setupSync()
        if not (SendSync and RegisterSync) then
            return
        end
        local t = CreateTrigger()
        for p = 0, bj_MAX_PLAYERS - 1 do
            RegisterSync(t, Player(p), SYNC_PREFIX, false)
        end
        TriggerAddAction(t, function()
            local ok, err = pcall(onSync)
            if not ok then
                print("slide_ai: sync: " .. tostring(err))
            end
        end)
    end

    -- Lanes (static slides): MEC's own clicks go through turnSliderToDirection, which ignores them in a lane, or
    -- bounds them to +-canTurnAngle around the lane angle once the hero is aligned. This script turns the hero
    -- directly, so it applies the same rule (To_turn_on_slide.ts).
    local function mod360(a)
        return a - 360 * math.floor(a / 360)
    end

    local function laneAngle(esc, angle)
        local ok, res = pcall(function()
            local ss = esc:getStaticSliding()
            if not ss then
                return angle
            end
            local cta = ss.canTurnAngle
            if not cta or cta <= 0 or ss:isAligningHero(esc) then
                return nil                              -- the click is ignored
            end
            local lane = ss.angle
            local d = mod360(angle - lane)
            if d < cta or d > 360 - cta then
                return angle
            end
            if d < 180 or mod360(lane - angle) > 180 then
                return mod360(lane + cta)
            end
            return mod360(lane - cta)
        end)
        if ok then
            return res
        end
        return angle                                    -- no lane API (older map): normal click
    end

    -- Backward ice (MEC To_turn_on_slide.ts): when the slide turns the hero half a turn (onto ice that slides backwards, off
    -- it onto other ice, onto it from the ground), MEC ignores for 0.5 s a click asking for about that half turn back. This
    -- script turns the hero directly: it applies the same rule, or the AI's command sent a moment before the reversal undid it
    -- (The Slide Garden level 5, 2026-11-21: the hero turned back into the wall). The reversal times are MEC's own, taken
    -- from its markSlideDirectionSwitch; a map without it has no such rule.
    local SWITCH_HOLD_TICKS = 50
    local SWITCH_HALF_TURN = 165
    local KEEP_ON_ANGLE = 45              -- (MEC's: AutoContinueAfterSliding)
    local switchTicks = {}                -- escaper id -> ticks of the last half turn made by the slide

    -- What MEC keeps of a hero's slide: the turn it still has to make, its speed upwards... For a player's hero only his own computer
    -- knows them, and MEC keeps them when the hero is made again: the next slide was not the same on every computer, and the game stopped
    -- for everybody (an -ai command typed while sliding: 2026-12-24). On every machine, before a player's hero is made again.
    local function forgetSlide(e)
        pcall(function() if e:isSliding() then e:enableSlide(false) end end)      -- (refused in a lane: the rest is done one by one)
        for _, f in ipairs({{"setRemainingDegreesToTurn", 0}, {"setSlideCurrentTurnPerPeriod", 0}, {"setSlideLastAngleOrder", -1},
                            {"setSpeedZ", 0}, {"setOldDiffZ", 0}}) do
            if e[f[1]] then pcall(e[f[1]], e, f[2]) end
        end
        switchTicks[e:getId() + 1] = nil
    end
    local function hookSlideSwitch()
        pcall(function()
            local m = mecRequire("src.core.07_TRIGGERS.Slide_and_CheckTerrain_triggers.To_turn_on_slide")
            local t = m and m.TurnOnSlide
            if not t or type(t.markSlideDirectionSwitch) ~= "function" or t.slideAiHooked then
                return
            end
            local orig = t.markSlideDirectionSwitch
            t.markSlideDirectionSwitch = function(escaper, ...)
                pcall(function() switchTicks[escaper:getId() + 1] = ticks end)
                return orig(escaper, ...)
            end
            t.slideAiHooked = true
        end)
    end

    local function applyCommand(h, esc, seq, angle, stop)
        local hero = esc:getHero()
        if not hero or not esc:isAlive() then
            return
        end
        h.keepOn = not stop
        if stop then
            -- a walking hero stops where it is; nothing stops a sliding one, but it will stand where it leaves the ice
            h.lastWalkAngle, h.walkX, h.walkY = nil, nil, nil
            if not esc:isSliding() and ticks >= h.castLockUntil then      -- (not during the throw of a meteor)
                pcall(IssueImmediateOrder, hero, "stop")
            end
            h.appliedSeq = seq
            h.appliedTick = ticks
            return
        end
        if esc:isSliding() then
            angle = laneAngle(esc, angle)
            local sw = switchTicks[esc:getId() + 1]
            if angle ~= nil and sw and ticks - sw < SWITCH_HOLD_TICKS
                    and math.abs(anglesDiff(angle, esc:getHeroFacing())) >= SWITCH_HALF_TURN then
                angle = nil                             -- the half turn back, just after the reversal: ignored
            end
            if angle ~= nil then
                esc:setRemainingDegreesToTurn(anglesDiff(angle, esc:getHeroFacing()))
                esc:setSlideLastAngleOrder(angle)      -- like a click (used by terrains that reverse)
                h.lastWalkAngle = nil
            end
        else
            -- On grass: a move order, only if the direction changes clearly or if the
            -- hero has stopped (16 orders a second make it stamp on the spot).
            local moving = GetUnitCurrentOrder(hero) == MOVE_ORDER
            if ticks < h.castLockUntil then
                -- meteor throw in progress: do not interrupt it
            elseif h.lastWalkAngle == nil or not moving or math.abs(anglesDiff(angle, h.lastWalkAngle)) > WALK_REORDER_ANGLE
                    or (h.walkX and (esc:getHeroX() - h.walkX) ^ 2 + (esc:getHeroY() - h.walkY) ^ 2 < WALK_RENEW_DIST ^ 2) then
                local a = math.rad(angle)
                local x = esc:getHeroX() + WALK_TARGET_DIST * math.cos(a)
                local y = esc:getHeroY() + WALK_TARGET_DIST * math.sin(a)
                local area = bj_mapInitialPlayableArea
                x = math.max(GetRectMinX(area) + 64, math.min(GetRectMaxX(area) - 64, x))
                y = math.max(GetRectMinY(area) + 64, math.min(GetRectMaxY(area) - 64, y))
                IssuePointOrder(hero, "move", x, y)
                h.lastWalkAngle = angle
                h.walkX, h.walkY = x, y
            end
        end
        h.appliedSeq = seq
        h.appliedTick = ticks
    end

    -- relief (hero flight): flight height, vertical speed, lastZ, oldDiffZ of Slide.ts
    local function zField(esc, getter)
        local f = esc[getter]
        if not f then
            return 0
        end
        local ok, v = pcall(f, esc)
        return (ok and type(v) == "number") and v or 0
    end

    -- Terrain tiles that kill (injected at build time from the terrain types of the map)
    local DEATH_TILES = {}
    for id in string.gmatch("__SLIDE_AI_DEATH_TILES__", "[^,]+") do
        local ok, code = pcall(FourCC, id)
        if ok and code then
            DEATH_TILES[code] = true
        end
    end

    -- What the map's own triggers open and close (injected at build time: slide_ai/triggers.py, watches): the tile of a place
    -- (0, or its number in the list) and the triggers switched on (1) or off (0), one digit each on line C
    for w in string.gmatch("__SLIDE_AI_WATCHES__", "[^;]+") do
        local x, y, tiles = string.match(w, "^T (%S+) (%S+) (%S+)$")
        if x then
            local codes, n = {}, 0
            for id in string.gmatch(tiles, "[^,]+") do
                n = n + 1
                codes[FourCC(id)] = n
            end
            own.watches[#own.watches + 1] = {x = tonumber(x) + 0.0, y = tonumber(y) + 0.0, codes = codes}
        elseif string.sub(w, 1, 2) == "G " then
            own.watches[#own.watches + 1] = {name = "gg_trg_" .. string.sub(w, 3)}
        end
    end

    function own.watchLine()
        local out = {}
        for i, w in ipairs(own.watches) do
            if w.codes then
                out[i] = w.codes[GetTerrainType(w.x, w.y)] or 0
            else
                local t = _G[w.name]
                out[i] = (t and IsTriggerEnabled(t)) and 1 or 0
            end
        end
        return "C __SLIDE_AI_WATCH_LIST__ " .. table.concat(out)
    end

    -- Units of the map's own script that kill (slide_ai/killers.py): of these types, not made by MEC. Looked for every 0.25 s
    -- (they come and go), their places read in every state. nil: a map without
    for ty in string.gmatch("__SLIDE_AI_KILLERS__", "[^,_]+") do
        if #ty == 4 then
            own.types = own.types or {}
            own.types[FourCC(ty)] = ty
        end
    end
    -- (made by every computer: a group and a rect made on the pilot's only would stop the game for everybody)
    function own.prepare()
        own.group, own.world = CreateGroup(), GetWorldBounds()
        own.filter = Filter(function()
            local u = GetFilterUnit()
            if own.types[GetUnitTypeId(u)] then
                own.found[#own.found + 1] = u
            end
            return false
        end)
    end
    -- (every computer: the game goes through its units on all of them, or on none)
    function own.scan()
        own.found = {}
        GroupEnumUnitsInRect(own.group, own.world, own.filter)
    end
    function own.killerLine(lvs, near)
        if own.found ~= own.at then
            own.at = own.found
            local mec = {}
            for _, list in ipairs(monsterLists(lvs)) do
                for _, m in pairs(list) do
                    if m.u then
                        mec[GetHandleId(m.u)] = true
                    end
                end
            end
            for _, u in pairs(own.engine.udg_spawned_monster_units) do
                mec[GetHandleId(u)] = true
            end
            own.units = {}
            for _, u in ipairs(own.found) do
                if not mec[GetHandleId(u)] then
                    own.units[#own.units + 1] = u
                end
            end
        end
        local out = {"J"}
        for _, u in ipairs(own.units) do
            if IsUnitAliveBJ(u) and not IsUnitHidden(u) then
                local x, y = GetUnitX(u), GetUnitY(u)
                if near(x, y) then
                    out[#out + 1] = string.format("%d %.1f %.1f %.1f %s", GetHandleId(u), x, y, GetUnitFacing(u),
                        own.types[GetUnitTypeId(u)])
                end
            end
        end
        return table.concat(out, " ; ")
    end

    local function onDeathTile(x, y)
        local ok, t = pcall(GetTerrainType, x, y)
        return ok and t ~= nil and DEATH_TILES[t] == true
    end

    -- MEC takes a hero revived by a circle out of the death terrain by looking for a non-death point at 60 units, every
    -- 5 degrees. A hero that died deeper than that (it slides on for ~0.1 s after touching the terrain) is revived where it
    -- is, and dies again 0.3 s later: 2026-11-09, the rusher died 5 times at the same point in 25 s. True if MEC cannot
    -- take it out.
    local function trappedInDeathTerrain(x, y)
        if not onDeathTile(x, y) then
            return false
        end
        for a = 0, 71 do
            local r = math.rad(a * 5)
            if not onDeathTile(x + 60 * math.cos(r), y + 60 * math.sin(r)) then
                return false
            end
        end
        return true
    end

    -- static slide (lane) carrying the hero: x1, y1 of its entry rectangle (the companion finds it in the level)
    local function laneKey(esc)
        local ok, x, y = pcall(function()
            local ss = esc:getStaticSliding()
            if ss then
                return math.floor(ss.x1), math.floor(ss.y1)
            end
            return -99999, -99999
        end)
        if ok and x then
            return x, y
        end
        return -99999, -99999
    end

    local function heroLine(prefix, h, esc, lv)
        local ssx, ssy = laneKey(esc)
        return string.format("%s %d %.2f %.2f %.3f %.3f %.4f %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %.2f %.3f %.2f %.3f %d %d",
            prefix, ticks, esc:getHeroX(), esc:getHeroY(), esc:getHeroFacing(),
            esc:getRemainingDegreesToTurn() or 0, esc:getSlideCurrentTurnPerPeriod() or 0,
            esc:isSliding() and 1 or 0, esc:isAlive() and 1 or 0, lv and lv.id or -1, h.appliedSeq,
            h.appliedTick, session, cmdIndex, reads, totalMisses, heldMeteor(esc:getHero()) and 1 or 0,
            keyCount, h.appliedTarget, h.keyMargin, 0, h.keyTarget,
            zField(esc, "getHeroFlyHeight"), zField(esc, "getSpeedZ"), zField(esc, "getLastZ"),
            zField(esc, "getOldDiffZ"), ssx, ssy)
    end

    -- Slide speed and rotation forced on a hero by a command of MEC (-speededit / -se: 800 and 1.34 turns a second;
    -- -setSlideSpeed / -ss: any speed), for every ice whatever its own: "i speed rotation" (-1: not forced). The forced
    -- speed is the one of the command (slideSpeedCmd), not the speed of the moment (a portal's freeze sets it to 0).
    local function speedEdit(h, esc)
        local ok, spd, rot = pcall(function()
            local s = esc.slideSpeedCmd
            local r = esc.rotationSpeedAbsolute and esc.rotationSpeed or nil
            return s, r
        end)
        if not ok or (spd == nil and rot == nil) then
            return nil
        end
        return string.format("%d %.1f %.4f", h.index, spd or -1, rot or -1)
    end

    local function writeState()
        local b0 = clock and clock()          -- building the text (monsters...), then writing
        local lines, pos, lvs = {}, {}, {}
        local edits = {}
        for _, h in ipairs(heroes) do
            local esc = heroEscaper(h)
            if esc and esc:getHero() then
                local lv = currentLevel(esc)
                lines[#lines + 1] = heroLine(h.index == 0 and "S" or ("S" .. h.index), h, esc, lv)
                pos[#pos + 1] = {esc:getHeroX(), esc:getHeroY()}
                if lv then
                    lvs[#lvs + 1] = lv
                end
                local se = speedEdit(h, esc)
                if se then
                    edits[#edits + 1] = se
                end
            end
        end
        if #edits > 0 then
            lines[#lines + 1] = "SE " .. table.concat(edits, " ; ")
        end
        -- The other human players (multiplayer, 2026-11-28): the AIs follow and rescue them too. "O ; player x y facing
        -- sliding alive level ; ...", every human player but the host (hero 0), not the AIs.
        local others = {"O"}
        pcall(function()
            local escapers = MEC_core.getEscapers()
            for p = 0, bj_MAX_PLAYERS - 1 do
                if p ~= hostPlayerId() and inGame(p) then
                    local e = escapers:get(p)
                    local isAi = false
                    for _, a in pairs(aiEscs) do
                        if a == e then
                            isAi = true
                        end
                    end
                    if e and e:getHero() and not isAi then
                        local elv = currentLevel(e)
                        others[#others + 1] = string.format("%d %.1f %.1f %.1f %d %d %d", p, e:getHeroX(), e:getHeroY(),
                            e:getHeroFacing(), e:isSliding() and 1 or 0, e:isAlive() and 1 or 0, elv and elv.id or -1)
                    end
                end
            end
        end)
        if #others > 1 then
            lines[#lines + 1] = table.concat(others, " ; ")
        end
        local asked = {"U"}
        for _, s in ipairs(saves) do
            asked[#asked + 1] = string.format("%d %d", s.player, s.ai)
        end
        if #asked > 1 then
            lines[#lines + 1] = table.concat(asked, " ; ")
        end
        local follows = {}
        if next(followOf) ~= nil or #asked > 1 then
            follows[1] = "H " .. hostPlayerId()     -- (the host's player id: an AI may be asked to follow it)
        end
        for k, pid in pairs(followOf) do
            follows[#follows + 1] = string.format("%d %d", k, pid)
        end
        if #follows > 0 then
            lines[#lines + 1] = "F " .. table.concat(follows, " ; ")
        end
        local function near(x, y, radius)
            for _, p in ipairs(pos) do
                if math.abs(x - p[1]) < radius and math.abs(y - p[2]) < radius then
                    return true
                end
            end
            return false
        end
        -- <dev>
        if probe.trace then
            local okg, gl = pcall(probe.traceLine, heroes)
            if okg and gl then
                lines[#lines + 1] = gl
            end
        end
        -- </dev>
        local parts, packed = {"M"}, {"m "}
        -- flying monsters (V id height): MEC's contact needs |hero's height - monster's height| < 100, so a monster flying high
        -- touches only a hero in the air (Troll Slide level 2: the batriders over the jump pad)
        local flying = {"V"}
        states = states + 1
        local radius = (states % FAR_EVERY == 0) and MONSTER_RADIUS or NEAR_RADIUS
        for _, list in ipairs(monsterLists(lvs)) do
            for _, m in pairs(list) do
                local u = m.u
                if u and IsUnitAliveBJ(u) and not IsUnitHidden(u) then
                    local x, y = GetUnitX(u), GetUnitY(u)
                    if near(x, y, radius) then
                        local id = m:getId()
                        local ix, iy = math.floor(x + 0.5), math.floor(y + 0.5)
                        local fh = GetUnitFlyHeight(u)
                        if fh and fh > 1 then
                            flying[#flying + 1] = string.format("%d %d", id, math.floor(fh + 0.5))
                        end
                        -- a monster that stays where it is: sent one state out of STILL_EVERY
                        local key = (ix + PACK_OFFSET) * PACK_RANGE + iy + PACK_OFFSET
                        local still = (lastSent[id] == key) and (stillFor[id] or 0) + 1 or 0
                        lastSent[id], stillFor[id] = key, still
                        if still < STILL_AFTER or (states + id) % STILL_EVERY == 0 then
                            local text = packMonster(id, ix, iy, GetUnitFacing(u))
                            if text then
                                packed[#packed + 1] = text
                            else
                                parts[#parts + 1] = string.format("%d %d %d %d", id, ix, iy,
                                    math.floor(GetUnitFacing(u) + 0.5))
                            end
                        end
                    end
                end
            end
        end
        if #packed > 1 then
            lines[#lines + 1] = table.concat(packed)
        end
        if #flying > 1 then
            lines[#lines + 1] = table.concat(flying, " ; ", 1, 1) .. " " .. table.concat(flying, " ; ", 2)
        end
        lines[#lines + 1] = table.concat(parts, " ; ")
        -- clickable monsters (to bring down with a meteor) of the heroes' levels: alive or not, wherever the heroes are
        local blockers = {"B"}
        local seenLevel = {}
        for _, lv in ipairs(lvs) do
            if not seenLevel[lv] then
                seenLevel[lv] = true
                for _, m in ipairs(clickableMonsters(lv)) do
                    local u = m.u
                    -- id, alive, x, y (the position pairs the monster with the level data on the maps whose data has no ids)
                    blockers[#blockers + 1] = string.format("%d %d %d %d", m:getId(), (u and IsUnitAliveBJ(u)) and 1 or 0,
                        u and math.floor(GetUnitX(u) + 0.5) or 0, u and math.floor(GetUnitY(u) + 0.5) or 0)
                end
            end
        end
        -- (always written, even empty: its presence tells the companion not to guess from the monsters it sees)
        lines[#lines + 1] = table.concat(blockers, " ; ")
        -- monsters taken away by a script (the levers of Alpha Slide: removeUnit) or killed, after they were seen alive,
        -- and those a switch turned off (clearMob: Monster.temporarilyDisable): whoever touched the lever or the switch
        local gone, off = {"Z"}, {"Y"}
        local seenGone = {}
        for _, lv in ipairs(lvs) do
            if not seenGone[lv] and lv.monsters and lv.monsters.data then
                seenGone[lv] = true
                for _, m in pairs(lv.monsters.data) do
                    local u = m.u
                    local id = m:getId()
                    if u and IsUnitAliveBJ(u) then
                        seenAlive[id] = true
                        if m.isDisabledB then
                            off[#off + 1] = tostring(id)
                        end
                    elseif seenAlive[id] then
                        gone[#gone + 1] = tostring(id)
                    end
                end
            end
        end
        lines[#lines + 1] = table.concat(gone, " ")
        lines[#lines + 1] = table.concat(off, " ")
        if not shellTrig then
            pcall(setupShells)
            shellTrig = shellTrig or true
        end
        local shells = {"W"}
        for id, tk in pairs(lastShell) do
            if ticks - tk > 1000 then
                lastShell[id] = nil
            else
                shells[#shells + 1] = string.format("%d %d", id, tk)
            end
        end
        lines[#lines + 1] = table.concat(shells, " ")
        -- meteors still on the ground (not picked up, not used): where the AIs may still go to fetch one
        local ground = {"I"}
        local seenMeteors = {}
        for _, lv in ipairs(lvs) do
            if not seenMeteors[lv] then
                seenMeteors[lv] = true
                local ok, list = pcall(function() return lv.meteors and lv.meteors.data end)
                for _, met in pairs(ok and list or {}) do
                    local item = met.getItem and met:getItem()
                    if item and GetItemTypeId(item) ~= 0 and not IsItemOwned(item) then
                        -- where the item lies now (a meteor dropped by a hero that fell is not where it was made)
                        local okPos, ix, iy = pcall(function() return GetItemX(item), GetItemY(item) end)
                        if not okPos or not ix or not iy or (ix == 0 and iy == 0) then
                            ix, iy = met.x, met.y
                        end
                        ground[#ground + 1] = string.format("%d %d", math.floor(ix + 0.5), math.floor(iy + 0.5))
                    end
                end
            end
        end
        if #lvs > 0 then
            lines[#lines + 1] = table.concat(ground, " ; ")
        end
        if #own.watches > 0 then
            local ok, line = pcall(own.watchLine)
            if ok then
                lines[#lines + 1] = line
            end
        end
        -- spawner monsters: stored in each spawner's group (identifier: handle). Up to
        -- MONSTER_RADIUS, in every state: they often come head-on (500 + 325 units/s: 1650 units in 2 s, more
        -- than NEAR_RADIUS), and there are few of them. Line "n": 11 characters per monster (packSpawned).
        if not own.engine then
            own.look()
        end
        local spawned, spawnedPacked = {"N"}, {"n "}
        local spawners = {}
        for _, lv in ipairs(lvs) do
            for _, ms in pairs(lv.monsterSpawns and lv.monsterSpawns.data or {}) do
                spawners[ms] = true
            end
        end
        pcall(function()
            if next(spawners) == nil then
                return
            end
            own.eachSpawned(spawners, function(u)
                local x, y = GetUnitX(u), GetUnitY(u)
                if near(x, y, MONSTER_RADIUS) then
                    local id, ix, iy = GetHandleId(u), math.floor(x + 0.5), math.floor(y + 0.5)
                    local text = packSpawned(id, ix, iy, GetUnitFacing(u))
                    if text then
                        spawnedPacked[#spawnedPacked + 1] = text
                    else
                        spawned[#spawned + 1] = string.format("%d %d %d %.0f", id, ix, iy, GetUnitFacing(u))
                    end
                end
            end)
        end)
        if #spawnedPacked > 1 then
            lines[#lines + 1] = table.concat(spawnedPacked)
        end
        if own.types and own.group then
            local ok, line = pcall(own.killerLine, lvs, function(x, y) return near(x, y, MONSTER_RADIUS) end)
            if ok then
                lines[#lines + 1] = line
            end
        end
        -- shots of the casters (MEC: CasterShot): registered with the spawned monsters, in no spawner's group. Written in
        -- clear: the companion finds the caster from the way they go
        pcall(function()
            if not own.casters then
                return
            end
            local shots, mine = {"H"}, {}
            own.eachSpawned(spawners, function(u) mine[GetHandleId(u)] = true end)
            for number, u in pairs(own.engine.udg_spawned_monster_units) do
                if u and not mine[GetHandleId(u)] then
                    local x, y = GetUnitX(u), GetUnitY(u)
                    if near(x, y, MONSTER_RADIUS) then
                        shots[#shots + 1] = string.format("%d %.1f %.1f %.1f", number, x, y, GetUnitFacing(u))
                    end
                end
            end
            lines[#lines + 1] = table.concat(shots, " ; ")
        end)
        lines[#lines + 1] = table.concat(spawned, " ; ")
        lines[#lines + 1] = "K " .. table.concat(keyHits, " ")      -- events received per candidate key
        -- causes of the latest deaths (the map's own record: "death terrain Avin", "monster ...", "left static slide ...")
        if #recentDeaths > 0 then
            local parts = {"X"}
            local now = clock and clock() or 0
            for i = #recentDeaths, 1, -1 do
                local d = recentDeaths[i]
                if now - d.at > 8 then
                    table.remove(recentDeaths, i)
                end
            end
            for _, d in ipairs(recentDeaths) do
                parts[#parts + 1] = string.format("%d %d %d %s", d.id, d.x, d.y, d.cause)
            end
            if #parts > 1 then
                lines[#lines + 1] = table.concat(parts, " ; ")
            end
        end
        lines[#lines + 1] = string.format("R %d %d", rolesCount, rolesSum)   -- key roles received from Python
        lines[#lines + 1] = (own.always and "RF 2 " or "RF 1 ") .. own.period    -- (this map reads the files during play: own.relay; 2: no keys; ticks between two)
        lines[#lines + 1] = "L " .. namesText                                  -- hero names received from Python
        if noCmdDetail then
            lines[#lines + 1] = noCmdDetail                                    -- the "no command" warning: when, heroes
        end
        local roles, skills = {}, {aiSkills[0] or 5}
        for k = 1, MAX_AI do
            if k <= math.max(aiCount - (aiDemo and 1 or 0), 1) then
                roles[k] = aiProfiles[k] or DEFAULT_PROFILES[k]
            end
            skills[k + 1] = aiSkills[k] or 5
        end
        -- request for the companion: number, mode, number of AIs, their roles, pause, log, skills (hero 0, AI 1, ...), map
        lines[#lines + 1] = string.format("A %d %s %d %s %d %d %s %s", aiSeq, aiMode .. (aiDemo and "+demo" or ""), aiCount,
            table.concat(roles, ",") .. (aiDemo and aiProfiles[0] and ",0:" .. aiProfiles[0] or ""),
            aiPaused and 1 or 0, aiLog and 1 or 0, table.concat(skills, ","), MAP_ID)
        if clock then
            lines[#lines + 1] = string.format("P %d %d %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.0f %.1f %d",
                perf.h50, perf.h100,
                perf.work * 1000, perf.write * 1000, perf.read * 1000, perf.gapShown * 1000, perf.stepShown * 1000,
                perf.writeShown * 1000, perf.buildShown * 1000, perf.preloadShown * 1000, perf.genEndShown * 1000,
                memoryKb(), perf.genStartShown * 1000, stateEvery * 10)
        end
        local w0 = clock and clock()
        stateFile = 1 - stateFile
        writeFile(stateFile == 0 and "slide_ai/state_0.txt" or "slide_ai/state_1.txt", table.concat(lines, "\n") .. "\n")
        if w0 then
            local w = clock() - w0
            perf.winWrite, perf.winCount = perf.winWrite + w, perf.winCount + 1
            perf.write = perf.write + w
            if w > perf.writeMax then perf.writeMax = w end
            if w0 - b0 > perf.buildMax then perf.buildMax = w0 - b0 end
        end
    end

    -- Keyboard commands: each file read by Preloader costs the game ~38 ms. A command =
    -- four keys: A(d1) B(d2) A(d3) then the final key of the target hero (group 2: hero 0, group 3:
    -- hero 1) which carries d4; direction = d1 * 4 + d2 (0..15), slot = d3 * 4 + d4 (0..15).
    -- Keyboard events are synchronised by Warcraft (packets of ~0.2 s, variable delay): each
    -- command carries its slot and waits for its tick in the hero's queue.
    local function insertCommand(h, dir, target)
        h.keyMargin = target - ticks
        own.enqueue(h, {seq = -2, angle = dir * 22.5, at = math.max(target, ticks), target = target})
    end

    -- STOP (walking hero, planner v17): B, A(slot // 4), final key (slot % 4): a command without direction, applied at its
    -- tick like the others (it must not clear the queue: the next commands are already in it)
    local function scheduleStop(h, slot)
        local k0 = ticks // GRID - 4
        local k = k0 + ((slot - k0) % SLOTS)
        local target = k * GRID
        h.keyTarget = target
        lastKeyTick = ticks
        h.keyMargin = target - ticks
        own.enqueue(h, {seq = -2, stop = true, angle = 0, at = math.max(target, ticks), target = target})
    end

    local function schedule(h, dir, slot)
        local k0 = ticks // GRID - 4                          -- fenetre : de -0,36 s a +1,08 s
        local k = k0 + ((slot - k0) % SLOTS)
        local target = k * GRID
        h.keyTarget = target
        lastKeyTick = ticks
        if h.hold and ticks < (h.holdUntil or 0) then
            return                                            -- stopped at the finish: command from before the stop
        end
        h.hold = false                                        -- a command: end of the wait
        insertCommand(h, dir, target)
    end

    local function onKey(group, value)
        if keyStage ~= 0 and ticks - keyStageTick > KEY_SEQUENCE_TIMEOUT then
            keyStage = 0                       -- stale unfinished sequence: this key starts a new one
        end
        keyStageTick = ticks
        if group == 0 then                     -- A: first or third digit
            if keyStage == 10 then             -- B, A(slot // 4): a scheduled STOP, waiting for its final key
                keyDigits[3] = value
                keyStage = 11
            elseif keyStage == 2 then
                keyDigits[3] = value
                keyStage = 3
            else
                keyDigits[1] = value
                keyStage = 1
            end
        elseif group == 1 and keyStage == 1 then
            keyDigits[2] = value
            keyStage = 2
        elseif group == 1 then                 -- B without A before: a stop (B + final key, or B + A + final key)
            keyStage = 10
        elseif group >= 2 and keyStage == 3 then
            keyStage = 0
            keyCount = keyCount + 1
            local h = heroes[group - 1]
            if h then
                schedule(h, keyDigits[1] * 4 + keyDigits[2], keyDigits[3] * 4 + value)
            end
        elseif group >= 2 and keyStage == 11 then
            keyStage = 0
            keyCount = keyCount + 1
            local h = heroes[group - 1]
            if h then
                scheduleStop(h, keyDigits[3] * 4 + value)
            end
        elseif group >= 2 and keyStage == 10 then
            keyStage = 0
            keyCount = keyCount + 1
            lastKeyTick = ticks
            local h = heroes[group - 1]
            if h then
                holdHero(h)
            end
        else
            keyStage = 0                       -- sequence incomplete : on l'oublie
        end
    end

    local function setupKeys()
        for i = 0, #KEY_CANDIDATES - 1 do
            roleOf[KEY_CANDIDATES[i + 1]] = {(i // 4) % 4, i % 4}
        end
        for i = 0, #KEY_CANDIDATES - 1 do
            keyHits[i + 1] = 0
            local t = CreateTrigger()
            for p = 0, bj_MAX_PLAYER_SLOTS - 1 do
                BlzTriggerRegisterPlayerKeyEvent(t, Player(p), ConvertOsKeyType(KEY_CANDIDATES[i + 1]), 0, true)
            end
            TriggerAddAction(t, function()
                local tp = GetTriggerPlayer()
                if tp ~= nil and GetPlayerId(tp) ~= (pilotId or hostPlayerId()) then
                    return                     -- (the companion's keys only, on every machine)
                end
                keyHits[i + 1] = keyHits[i + 1] + 1
                local role = roleOf[KEY_CANDIDATES[i + 1]]
                if not role then
                    return                     -- key dropped by the calibration
                end
                local ok, err = pcall(onKey, role[1], role[2])
                if not ok then
                    print("slide_ai: key: " .. tostring(err))
                end
            end)
        end
    end

    -- AIs (heroes piloted by the Python companion). Each AI has its escaper: a computer player if there is
    -- one in the game, else the first free slot. Modes:
    --   coop   : the player plays, the AIs help (shared "all" progression, MEC revive circles);
    --   versus : race, the player against the AIs ("solo" progression: everyone advances alone);
    --   demo   : the AIs also play the player's hero (hero 0 piloted).
    -- In coop and in race, an AI never finishes a level before the player (it waits at the finish).
    local function aiIndexOf(escaper)
        for k, e in pairs(aiEscs) do
            if e == escaper then
                return k
            end
        end
        return nil
    end

    local function aiHero(k)
        return heroes[k + 1]
    end

    local function isRacer(k)
        return aiMode == "versus" and aiProfiles[k] == "racer"
    end

    local function patchLevels()
        if levelsPatched then
            return
        end
        local levels = MEC_core.getLevels()
        -- MEC switches a level off when no human player is left in it (hasPlayersInLevel): monsters removed, finish
        -- area inactive. The AI heroes count too.
        levelsPatched = true
        local original = levels.hasPlayersInLevel
        levels.hasPlayersInLevel = function(self, lvlId)
            for _, e in pairs(aiEscs) do
                if self.levelProgressionState[e:getId()] == lvlId then
                    return true
                end
            end
            return original(self, lvlId)
        end
        -- -gotl X (and restarting a level): in "solo" progression, MEC only moves the player who types the
        -- command; the AIs follow
        local goTo = levels.goToLevel
        if goTo then
            levels.goToLevel = function(self, escaper, finished, lvlId)
                local ok = goTo(self, escaper, finished, lvlId)
                local mine = localEscaper()
                if ok and (escaper == nil or (mine and escaper == mine)) then
                    for k, e in pairs(aiEscs) do
                        pcall(function()
                            self.levelProgressionState[e:getId()] = lvlId
                            if e:getHero() then
                                e:removeHero()
                            end
                            e:createHeroAtStart()
                            local h = aiHero(k)
                            if h then
                                h.pending, h.lastWalkAngle, h.deadSince = {}, nil, nil
                            end
                        end)
                    end
                    pcall(function() self:deactivateEmptyLevels() end)
                end
                return ok
            end
        end
        -- coop / race: an AI does not pass the level before the player (two levels loaded: lag; in coop, MEC
        -- would move the player along with it)
        nextLevelOrig = levels.goToNextLevel
        if nextLevelOrig then
            levels.goToNextLevel = function(self, escaper, finished)
                local k = escaper and aiIndexOf(escaper)
                if k and (aiMode == "coop" or aiMode == "versus") then
                    local mine = localEscaper()
                    local myLv, dLv = mine and currentLevel(mine), currentLevel(escaper)
                    if isRacer(k) and dLv and dLv.id < (self.lastInstanceId or dLv.id) then
                        -- a racer goes through every level but the last one (there it waits like a rival: finishing
                        -- the map is left to the player)
                        local h = aiHero(k)
                        if h then
                            h.pending, h.lastWalkAngle, h.walkX, h.walkY = {}, nil, nil, nil
                        end
                        local passed = nextLevelOrig(self, escaper, finished)
                        -- (MEC's level stays the player's: its -restartLevel took him to the AI's, and -gotl refused that one)
                        mine = localEscaper()
                        myLv = mine and currentLevel(mine)
                        if myLv and self.currentLevel ~= nil then
                            self.currentLevel = myLv.id
                        end
                        return passed
                    end
                    if myLv and dLv and dLv.id >= myLv.id and aiMode == "coop" and not mine:isAlive() then
                        -- the player is dead: it goes to save them and only passes over the trigger; no
                        -- stop (2026-11-08: stopped 0.6 s at each pass, hesitant rescue)
                        return true
                    end
                    if myLv and dLv and dLv.id >= myLv.id then
                        -- it stops on the trigger (stop order, commands on their way ignored for 0.6 s), and we
                        -- answer "done" without doing anything (answering "impossible": MEC thinks it is the last level,
                        -- "You have finished the game", and in coop it switches the finish off and restarts the game)
                        local h = aiHero(k)
                        if h then
                            h.waitEnd = true
                            h.pending, h.lastWalkAngle, h.walkX, h.walkY = {}, nil, nil, nil
                            h.hold, h.holdUntil = true, ticks + HOLD_LOCK
                            local hero = escaper:getHero()
                            if hero and not escaper:isSliding() then
                                pcall(IssueImmediateOrder, hero, "stop")
                            end
                        end
                        return true
                    end
                end
                return nextLevelOrig(self, escaper, finished)
            end
        end
    end

    -- an escaper for AI number k (1, 2, ...)
    -- The AIs' players: the ids of the escapers this script created. MEC lists every escaper on its leaderboard for good
    -- (removeHero leaves the player there): 3 more players at each -ai command, 11 after three (2026-11-09). An escaper
    -- already created and not in use is reused; the ones the AIs no longer need are destroyed (dropAiEscaper).
    local aiCreated = {}

    local function dropAiEscaper(e)
        pcall(function() e:removeHero() end)
        local escapers = MEC_core.getEscapers()
        for id in pairs(aiCreated) do
            if escapers:get(id) == e then
                pcall(function() escapers:destroyEscaper(id) end)
                aiCreated[id] = nil
            end
        end
    end

    local function newAiEscaper()
        local escapers = MEC_core.getEscapers()
        local me = localEscaper()
        local myId = me and me:getId() or 0
        for id in pairs(aiCreated) do
            local e = escapers:get(id)
            if not e then
                aiCreated[id] = nil
            else
                local used = false
                for _, u in pairs(aiEscs) do
                    if u == e then
                        used = true
                    end
                end
                if not used then
                    return e
                end
            end
        end
        local id = nil
        for p = 0, bj_MAX_PLAYERS - 1 do
            if p ~= myId and not escapers:get(p) and GetPlayerController(Player(p)) == MAP_CONTROL_COMPUTER
                    and GetPlayerSlotState(Player(p)) == PLAYER_SLOT_STATE_PLAYING then
                id = p
                break
            end
        end
        if not id then
            for p = 0, bj_MAX_PLAYERS - 1 do
                if p ~= myId and not escapers:get(p) then
                    id = p
                    break
                end
            end
        end
        if not id then
            return nil
        end
        escapers:newAt(id)
        aiCreated[id] = true
        for p = 0, bj_MAX_PLAYERS - 1 do
            SetPlayerAlliance(Player(id), Player(p), ALLIANCE_SHARED_VISION, true)
        end
        return escapers:get(id)
    end

    -- The revive circles exist only in MEC's co-op mode (chosen at the start of the game, or -enableCoop true), with
    -- coopCircles on. `-ai coop` used to leave a game started in solo mode without any circle (2026-11-09): it switches
    -- the game to co-op, as -enableCoop true would (MEC's mode switch of the creation dialogue). `require` is the one of
    -- the map bundle (a local of the same file); if it is not reachable, the player is told what to type.
    local raceNoobEdit = nil              -- -ai race: nil (not racing), true (the race switched -ne on), false (it was on)

    local function enableCoopCircles()
        -- (SLIDE_AI_REQUIRE: the `require` of MEC's bundle, exported by build_bridge_map.py; it is local to the bundle)
        local req = SLIDE_AI_REQUIRE
        local g
        local ok = pcall(function()
            g = req("globals").globals
        end)
        if not ok or type(g) ~= "table" then
            say("no revive circles? Type -enableCoop true")
            return
        end
        -- MEC's own switch (dialog + messages) first; whatever it does, the flags the death handler reads are set
        if not g.coopModeActive then
            pcall(function()
                req("src.core.08_GAME.Mode_coop.creation_dialogue").setCoopModeActive(true)
            end)
        end
        g.coopModeActive = true
        g.coopCircles = true
    end

    -- co-op: no automatic respawn (-ne), for the AIs nor for any player: a hero that has it does not count as alive for MEC
    -- (the player's death looked like the last hero's: back to the start, no circle)
    local function noAutorevive()
        for _, e in pairs(aiEscs) do
            e:setHasAutorevive(false)
        end
        for p = 0, bj_MAX_PLAYERS - 1 do
            local e = (p == hostPlayerId() or inGame(p)) and MEC_core.getEscapers():get(p)
            if e and e:hasAutorevive() then
                e:setHasAutorevive(false)
            end
        end
    end

    -- The players dead now: fn(escaper)
    local function forDeadPlayers(fn)
        for p = 0, bj_MAX_PLAYERS - 1 do
            local e = (p == hostPlayerId() or inGame(p)) and MEC_core.getEscapers():get(p)
            if e and e:getHero() and not e:isAlive() then
                pcall(fn, e)
            end
        end
    end

    -- Everybody on one level ("all") or each on his own ("solo"), the player staying on the level he is on. For "all" MEC keeps the last level
    -- anybody went to: after a race, the level of the AI ahead.
    local function setProgression(how)
        local levels = MEC_core.getLevels()
        if levels:getLevelProgression() == how then
            return
        end
        local me = localEscaper()
        local lv = me and currentLevel(me)
        if lv and how == "all" then
            if levels.currentLevel ~= nil then
                levels.currentLevel = lv.id
            end
        elseif lv and levels:getLevelProgression() == "all" then
            for p = 0, bj_MAX_PLAYERS - 1 do
                if MEC_core.getEscapers():get(p) then
                    levels.levelProgressionState[p] = lv.id
                end
            end
        end
        levels:setLevelProgression(how)
    end

    -- MEC settings for the mode (also checked continuously in tick)
    local function applyMode()
        if aiMode ~= "versus" and raceNoobEdit ~= nil then
            if raceNoobEdit then
                pcall(function() MEC_core.getLevels():setIsNoobEdit(false) end)
            end
            raceNoobEdit = nil
        end
        pcall(function()
            local levels = MEC_core.getLevels()
            local me = localEscaper()
            if aiMode == "coop" then
                enableCoopCircles()
                setProgression("all")
                noAutorevive()
            elseif aiMode == "versus" then
                -- race: everyone for themselves. Nobody revives anybody (MEC's co-op circles off, they may be on from a game
                -- started in co-op or from an earlier -ai coop), and every hero comes back by itself (-ne 1), the player's too.
                setProgression("solo")
                pcall(function()
                    local g = SLIDE_AI_REQUIRE("globals").globals
                    g.coopModeActive = false
                    g.coopCircles = false
                end)
                -- -ne 1, MEC's own "noob edit": back at the start 0.3 s after a death (instead of 4 s), endless lives, the
                -- death terrain kills in 0.3 s. Put back as it was when the race ends (unless the player had it on already).
                pcall(function()
                    if raceNoobEdit == nil then
                        local st = levels.modeState and levels.modeState.noobEdit
                        raceNoobEdit = not (st and st.active)          -- true: the race switched it on
                        if raceNoobEdit then
                            levels:setIsNoobEdit(true)
                        end
                    end
                end)
                for _, e in pairs(aiEscs) do
                    e:setHasAutorevive(true)
                end
                if me then
                    me:setHasAutorevive(true)
                end
            elseif aiMode == "demo" then
                setProgression("solo")
                for _, e in pairs(aiEscs) do
                    e:setHasAutorevive(me and me:hasAutorevive() or false)
                end
            else
                setProgression("all")                         -- (MEC's default)
            end
        end)
    end

    -- Holds the AI heroes still (even on ice: the slide is cut) / lets them go (MEC reads the ground again).
    -- A hero created by -ai slides on its own until the companion pilots it: 2026-11-09, the companion took 20 s to
    -- load the levels, and both AIs had slid into a wall and a monster before their first command.
    local function holdAiHeroes(on)
        for k, e in pairs(aiEscs) do
            local h = aiHero(k)
            if h then
                h.pending = {}
            end
            local hero = e:getHero()
            if hero then
                if on then
                    pcall(function() e:enableSlide(false) end)
                    pcall(IssueImmediateOrder, hero, "stop")
                    PauseUnit(hero, true)
                else
                    PauseUnit(hero, false)
                    pcall(function() e:setLastTerrainType(nil) end)    -- ice: the slide resumes
                end
            end
        end
    end

    -- the request changed (aiSeq): the companion must take it again; until then the AIs stay still
    local function waitForCompanion()
        if aiCount > 0 then
            aiWaiting = true
            holdAiHeroes(true)
        end
    end

    -- (Re)starts the AIs: n heroes, mode. The new ones appear at the start of the player's level; the players, and the AIs alive on
    -- that level, stay where they are. A demo starts from the start of the level: the player who asks for it and all the AIs, no other
    -- player. (Until 2026-12-25 every command did; MEC's -restartLevel does it)
    local function startAi(mode, n, demo)
        local me = localEscaper()
        if not me then
            return
        end
        local levels = MEC_core.getLevels()
        patchLevels()
        -- n AIs beside you; demo: and your hero, played by the companion too (aiCount: the heroes the companion plays)
        local own = demo and 1 or 0
        local nAi = math.max(0, math.min(MAX_AI, n or 1))
        if nAi == 0 and own == 0 then
            nAi = 1
        end
        n = nAi + own
        local lv = currentLevel(me)
        local levelId = lv and lv.id or 0
        -- the AIs that stay where they are (not one waiting at the finish when a race starts or ends: it only passes as it steps on it)
        local stay, elsewhere = {}, false
        for k, e in pairs(aiEscs) do
            local l, h = currentLevel(e), aiHero(k)
            local here = l and l.id == levelId
            elsewhere = elsewhere or not here
            stay[k] = not demo and here and e:getHero() and e:isAlive() and not (h and h.waitEnd and (mode == "versus" or aiMode == "versus")) or false
        end
        -- AI escapers: create the missing ones, remove the extra ones
        for k = 1, MAX_AI do
            if k <= nAi and not aiEscs[k] then
                aiEscs[k] = newAiEscaper()
                if not aiEscs[k] then
                    nAi = k - 1
                    n = nAi + own
                    say("no free slot left.")
                    break
                end
            elseif k > nAi and aiEscs[k] then
                dropAiEscaper(aiEscs[k])
                aiEscs[k] = nil
            end
        end
        for k = 1, MAX_AI do
            heroes[k + 1] = (k <= nAi) and (heroes[k + 1] or newHero(k)) or nil
        end
        aiMode, aiCount, aiPaused, aiDemo = mode, n, false, demo and true or false
        heroNames = {}
        for k = 1, math.max(n, 1) do
            aiProfiles[k] = aiProfiles[k] or DEFAULT_PROFILES[k]
            if k <= nAi then
                heroNames[k] = PROFILE_LABEL[aiProfiles[k]] or ("AI " .. k)
            end
        end
        if demo then
            heroNames[0] = "AI 0"
        end
        applyMode()
        levels.levelProgressionState[me:getId()] = levelId
        local function atStart(e)
            if e:getHero() then
                forgetSlide(e)
                e:removeHero()
            end
            e:createHeroAtStart()
        end
        for k = 1, nAi do
            levels.levelProgressionState[aiEscs[k]:getId()] = levelId
            if not stay[k] then
                pcall(atStart, aiEscs[k])
            end
        end
        if elsewhere then
            pcall(function() levels:deactivateEmptyLevels() end)
        end
        if demo or not me:getHero() then
            pcall(atStart, me)
        end
        -- A player who is dead: nobody would bring him back (he died before the circles, or his circle is no use in a race)
        forDeadPlayers(mode == "versus" and atStart or function(e) e:enableTrigCoopRevive() end)
        for i, h in ipairs(heroes) do
            h.pending = {}
            if not stay[i - 1] then
                h.lastWalkAngle, h.waitEnd, h.hold, h.deadSince = nil, nil, nil, nil
            end
        end
        aiSeq = aiSeq + 1
        waitForCompanion()
        say((demo and "demo, " or "") .. (mode == "coop" and "co-op" or "race")
            .. (nAi > 0 and ": " .. table.concat(aiProfiles, ", ", 1, nAi) or "")
            .. (companionSeen and "" or ". The companion is not running (AI_slide.bat)"))
    end

    local function removeAi()
        local me, elsewhere = localEscaper(), false
        local lv = me and currentLevel(me)
        for k, e in pairs(aiEscs) do
            local l = currentLevel(e)
            elsewhere = elsewhere or not (l and lv and l.id == lv.id)
            dropAiEscaper(e)
            aiEscs[k] = nil
        end
        for k = 1, MAX_AI do
            heroes[k + 1] = nil
        end
        aiMode, aiCount, aiPaused, aiDemo = "none", 0, false, false
        aiWaiting = false
        heroNames, followOf, aiSkills, saves = {}, {}, {}, {}
        for _, tag in pairs(nameTags) do
            SetTextTagVisibility(tag, false)
        end
        applyMode()
        if elsewhere then                    -- (a race: the level of the AI ahead)
            pcall(function() MEC_core.getLevels():deactivateEmptyLevels() end)
        end
        aiSeq = aiSeq + 1
    end

    -- Pause: the AI heroes stop (even on ice: slide cut); resume: MEC re-evaluates the ground
    local function pauseAi(on)
        if aiCount == 0 then
            return
        end
        aiPaused = on
        aiSeq = aiSeq + 1
        if on then
            holdAiHeroes(true)
            say("paused (-ai start)")
        else
            waitForCompanion()               -- the request changed: they go when the companion has taken it
        end
    end

    -- the players who asked for help and are not dead any more (or gone): forgotten
    local function pruneSaves()
        for i = #saves, 1, -1 do
            local e = MEC_core.getEscapers():get(saves[i].player)
            if aiMode ~= "coop" or not e or not e:getHero() or e:isAlive() then
                table.remove(saves, i)
            end
        end
    end

    local HELP = {
        "|cffffcc00-ai coop [1-3]|r  the AIs play with you and revive you",
        "|cffffcc00-ai race [racers] [rivals]|r  you against the AIs",
        "|cffffcc00-ai demo [coop|race]|r  the AI plays your hero too",
        "|cffffcc00-ai save [AI]|r  you are dead: an AI comes to revive you",
        "|cffffcc00-ai best | guardian | rusher | racer | rival [AI]|r  the role of an AI",
        "|cffffcc00-ai skill 1-5 [AI]|r  the strength of the AIs, or of one (5: full)",
        "|cffffcc00-ai follow <AI> [player | auto]|r  whom an AI follows (you by default)",
        "|cffffcc00-ai stop | start | remove|r",
    }

    local function aiCommand(msg)
        local words = {}
        for w in string.gmatch(string.lower(msg), "%S+") do
            words[#words + 1] = w
        end
        if words[1] ~= "-ai" then
            return
        end
        setupUntil = ticks + SETUP_TIME
        local cmd = words[2]
        -- -ai demo [coop|race] ...: the same as -ai coop ... / -ai race ..., your hero played by the companion too
        local demo = cmd == "demo"
        if demo then
            cmd = (words[3] == "race") and "race" or "coop"
        end
        -- the AI a command names (from `first` on; 0: the host's hero, in demo): nil if there is no such AI
        local function aiNamed(word, first)
            local k = tonumber(word)
            k = k and math.floor(k)
            if k and k >= first and k <= MAX_AI and heroes[k + 1] then
                return k
            end
            tell("no AI " .. (word or "given") .. " (" .. words[1] .. " for the commands)")
            return nil
        end
        local typer = GetTriggerPlayer() and GetPlayerId(GetTriggerPlayer()) or hostPlayerId()
        if PROFILE_LABEL[cmd] and aiCount > 0 and not demo then
            -- -ai <role> [AI number]: that AI (1 by default) plays that role from now on
            local k = aiNamed(words[3] or "1", aiDemo and 0 or 1)
            if k then
                aiProfiles[k] = cmd
                if heroNames[k] then heroNames[k] = PROFILE_LABEL[cmd] end
                say(string.format("AI %d: %s", k, cmd))
            end
            return
        end
        local n, tokens, nums = nil, {}, {}
        for i = 3, #words do
            if tonumber(words[i]) then
                n = tonumber(words[i])
                nums[#nums + 1] = math.floor(n)
            elseif PROFILE_LABEL[words[i]] then
                tokens[#tokens + 1] = words[i]
            end
        end
        if demo and cmd == "coop" then
            -- -ai demo coop N: N heroes played in all, yours included (AI 0, AI 1, ...): "-ai demo coop 3" used to give your
            -- hero and 3 AIs, 4 heroes (2026-11-18). -ai demo: 3 heroes.
            n = math.max(1, (#nums > 0 and n) or (#tokens > 0 and #tokens + 1) or 3) - 1
        end
        if cmd == "race" and #tokens == 0 then
            -- -ai race [racers] [rivals]: so many racers, then so many rivals (none given: one of each)
            local racers, rivals = nums[1] or 1, nums[2] or (nums[1] and 0 or 1)
            if demo and #nums > 0 and racers + (nums[2] or 0) == 0 then
                rivals = 0                        -- -ai demo race 0 0: your hero alone, played by the companion
            end
            racers = math.max(0, math.min(MAX_AI, racers))
            rivals = math.max(0, math.min(MAX_AI - racers, rivals))
            if racers + rivals == 0 and not demo then
                racers = 1
            end
            for k = 1, racers do tokens[#tokens + 1] = "racer" end
            for k = 1, rivals do tokens[#tokens + 1] = "rival" end
            n = racers + rivals
        elseif cmd == "race" then
            n = #tokens
        end
        local starting = cmd == "coop" or cmd == "race" or (cmd == "start" and aiCount == 0)
        if starting then
            -- (the player who calls the AIs: theirs are the level, the race, the hero played in demo)
            if inGame(typer) and MEC_core.getEscapers():get(typer) then
                hostId = typer
            end
        end
        if starting then
            aiProfiles[0] = nil
        end
        if #tokens > 0 and starting then
            n = n or #tokens
            for k = 1, MAX_AI do
                aiProfiles[k] = tokens[k] or DEFAULT_PROFILES[k]
            end
        elseif starting then
            for k = 1, MAX_AI do
                aiProfiles[k] = (cmd == "race") and "racer" or DEFAULT_PROFILES[k]
            end
        end
        if cmd == "coop" or cmd == "race" then
            startAi(cmd == "race" and "versus" or cmd, n, demo)
        elseif cmd == "skill" then
            -- -ai skill <1-5> [AI number]: all the AIs, or that one
            local v = tonumber(words[3])
            v = v and math.floor(v)
            if not v or v < 1 or v > 5 then
                tell("-ai skill 1-5 [AI]")
            elseif words[4] == nil then
                for k = 0, MAX_AI do aiSkills[k] = v end
                say("skill " .. v .. "/5")
            else
                local k = aiNamed(words[4], aiDemo and 0 or 1)
                if k then
                    aiSkills[k] = v
                    say(string.format("AI %d: skill %d/5", k, v))
                end
            end
        elseif cmd == "save" then
            local mine = MEC_core.getEscapers():get(typer)
            if aiCount == 0 or aiMode ~= "coop" then
                tell("only in co-op (-ai coop)")
            elseif aiPaused then
                tell("paused (-ai start)")
            elseif not mine or not mine:getHero() or mine:isAlive() then
                tell("you are alive")
            else
                local k = 0
                if words[3] then
                    k = aiNamed(words[3], 1)
                    if not k then return end
                end
                for i = #saves, 1, -1 do
                    if saves[i].player == typer then table.remove(saves, i) end
                end
                saves[#saves + 1] = {player = typer, ai = k}
                -- (the companion sends the nearest one along the course: here, is there one left for this player?)
                local free, lv = 1 - #saves, currentLevel(mine)
                for _, e in pairs(aiEscs) do
                    local l = e:getHero() and e:isAlive() and currentLevel(e)
                    if l and lv and l.id == lv.id then free = free + 1 end
                end
                tell(free > 0 and "an AI is coming" or "no AI is free: the first one that is will come")
            end
        elseif cmd == "stop" then
            pauseAi(true)
        elseif cmd == "start" then
            if aiCount == 0 then
                startAi("coop", n)
            else
                pauseAi(false)
            end
        elseif cmd == "remove" then
            removeAi()
        elseif cmd == "follow" then
            -- -ai follow <AI> [player number | auto]: that AI follows that player (the one who types it by default)
            local k = aiNamed(words[3], 1)
            local who = words[4] or tostring(typer + 1)
            local pn = tonumber(who)
            pn = pn and math.floor(pn)
            if not k then
                return
            elseif who == "auto" then
                followOf[k] = nil
                say(string.format("AI %d follows whom it chooses", k))
            elseif pn and pn >= 1 and pn <= bj_MAX_PLAYERS and inGame(pn - 1) then
                followOf[k] = pn - 1
                say(string.format("AI %d follows player %d", k, pn))
            else
                tell("no player " .. who)
            end
        elseif cmd == "log" then
            -- (not in the help: for the analysis of a game, TECHNICAL.md)
            aiLog = words[3] ~= "off"
            aiSeq = aiSeq + 1
            waitForCompanion()
            say(aiLog and "log on" or "log off")
        else
            for _, line in ipairs(HELP) do
                tell(line)
            end
        end
    end

    -- <dev>
    -- -probe: scans of the ground by the game itself (files slide_ai/probe_<id>_<n>.txt, read by tools/probe_report.py)
    --   -probe terrain x0 y0 x1 y1 [step]   a rectangle, rows from y0 up, points x0, x0 + step ...   (step 64 by default)
    --   -probe near R [step]                 around the player's hero, +-R units (step 8 by default)
    --   -probe map [step]                    the whole playable map (step 128 by default)
    --   -probe trace on|off                  line G in every state: the game's classes at each hero's position
    --   -probe stop | status
    local scan = nil
    local PROBE_BUDGET = 0.006            -- s of script per tick while scanning
    local PROBE_FLUSH = 5000              -- characters per file

    function probe.flush(final)
        if not scan or (#scan.buf == 0 and not final) then
            return
        end
        if final then
            scan.buf[#scan.buf + 1] = "E " .. scan.j .. " " .. scan.ny
        end
        scan.file = scan.file + 1
        writeFile(string.format("slide_ai/probe_%d_%d.txt", scan.id, scan.file), table.concat(scan.buf, "\n") .. "\n")
        scan.buf, scan.size = {}, 0
    end

    function probe.tick()
        if not scan then
            return
        end
        local types = probe.types()
        if not types then
            say("probe: MEC's terrain types are not reachable (require globals failed).")
            scan = nil
            return
        end
        local t0 = clock and clock() or 0
        while scan.j < scan.ny do
            local y = scan.y0 + scan.j * scan.step
            local F, V, G = {}, {}, {}
            for i = 0, scan.nx - 1 do
                local ok, v, n, f = pcall(probe.classes, types, scan.x0 + i * scan.step, y)
                if ok then
                    V[#V + 1], G[#G + 1], F[#F + 1] = v, n, f
                else
                    V[#V + 1], G[#G + 1], F[#F + 1] = "N", "N", "N"
                end
            end
            local rows = {"F " .. scan.j .. " " .. probe.rle(F), "V " .. scan.j .. " " .. probe.rle(V), "G " .. scan.j .. " " .. probe.rle(G)}
            for _, r in ipairs(rows) do
                scan.buf[#scan.buf + 1] = r
                scan.size = scan.size + #r + 1
            end
            scan.j = scan.j + 1
            if scan.size > PROBE_FLUSH then
                probe.flush(false)
            end
            if clock and clock() - t0 > PROBE_BUDGET then
                break
            end
        end
        if scan.j >= scan.ny then
            probe.flush(true)
            say(string.format("probe %d done: %d rows of %d points (files slide_ai/probe_%d_*.txt).", scan.id, scan.ny, scan.nx, scan.id))
            scan = nil
        elseif scan.j % 25 == 0 then
            -- (a short message from time to time: how far it is)
        end
    end

    function probe.start(x0, y0, x1, y1, step, label)
        step = math.max(step or 64, 2)
        if x1 <= x0 or y1 <= y0 then
            say("probe: empty rectangle.")
            return
        end
        local nx, ny = math.floor((x1 - x0) / step) + 1, math.floor((y1 - y0) / step) + 1
        if nx * ny > 2500000 then
            say(string.format("probe: %d points is too many (step %d): use a larger step or a smaller rectangle.", nx * ny, step))
            return
        end
        local lvl = -1
        pcall(function()
            local esc = localEscaper()
            local lv = esc and currentLevel(esc)
            lvl = lv and lv.id or -1
        end)
        scan = {id = GetRandomInt(100000, 999999), x0 = x0, y0 = y0, step = step, nx = nx, ny = ny, j = 0, buf = {}, size = 0, file = 0}
        scan.buf[1] = string.format("H %d %d %d %d %d %d %d", scan.id, lvl, math.floor(x0), math.floor(y0), step, nx, ny)
        say(string.format("probe %d (%s): %d x %d points, step %d, level %d. Do not play meanwhile; it takes a while.",
            scan.id, label or "terrain", nx, ny, step, lvl))
    end

    -- -probe walk [ms] [hero]: how the engine makes a walking hero start, turn and stop (2026-11-16). The hero (the player's own
    -- by default; [hero] 1..3: an AI's) goes back to where it stood when the test began, stops, then gets a move order exactly as
    -- applyCommand gives them (a point 250 units away), at an angle from its facing; position, facing and current order are written
    -- at every tick (0.01 s) for [ms] (400 by default). Kinds of trial: "start" (standing, then a move order), "turn" (walking,
    -- then an order at another angle), "stop" (walking, then stop). Files slide_ai/walk_<id>_<n>.txt, read by tools/walk_report.py.
    -- Stand on a wide walking area, a few hundred units from deadly ground; do not touch the hero (about 2 minutes).
    local walkTest = nil
    local WALK_DELTAS = {0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5, 180, -45, -90, -135}

    local function walkOrder(hero, esc, angle)
        local a = math.rad(angle)
        IssuePointOrder(hero, "move", esc:getHeroX() + WALK_TARGET_DIST * math.cos(a), esc:getHeroY() + WALK_TARGET_DIST * math.sin(a))
    end

    local function walkTestStart(ms, who)
        local esc = (who and who >= 1) and aiEscs[who] or localEscaper()
        if not esc or not esc:getHero() or not esc:isAlive() then
            say("probe walk: no hero alive.")
            return
        end
        if esc:isSliding() then
            say("probe walk: the hero is on ice: put it on a wide walking area first.")
            return
        end
        local trials = {}
        for rep = 1, 2 do
            for _, d in ipairs(WALK_DELTAS) do trials[#trials + 1] = {kind = "start", delta = d} end
            for _, d in ipairs(WALK_DELTAS) do trials[#trials + 1] = {kind = "turn", delta = d} end
            trials[#trials + 1] = {kind = "stop", delta = 0}
        end
        walkTest = {id = GetRandomInt(100000, 999999), esc = esc, x0 = esc:getHeroX(), y0 = esc:getHeroY(), dur = math.floor((ms or 400) / 10),
                    trials = trials, k = 1, phase = "home", t = 0, rec = nil}
        say(string.format("probe walk %d: %d trials of %d ms; do not touch the hero (about %d s).", walkTest.id, #trials, walkTest.dur * 10,
            math.floor(#trials * (1.6 + walkTest.dur / 100))))
    end

    local function walkTestTick()
        local w = walkTest
        if not w then
            return
        end
        local esc = w.esc
        local hero = esc:getHero()
        if not hero or not esc:isAlive() or esc:isSliding() then
            say(string.format("probe walk %d stopped at trial %d: the hero %s.", w.id, w.k, (hero and esc:isAlive()) and "is on ice" or "is dead"))
            walkTest = nil
            return
        end
        local tr = w.trials[w.k]
        local x, y, f = esc:getHeroX(), esc:getHeroY(), esc:getHeroFacing()
        w.t = w.t + 1
        if w.phase == "home" then
            if w.t == 1 then
                IssuePointOrder(hero, "move", w.x0, w.y0)
            end
            if (x - w.x0) ^ 2 + (y - w.y0) ^ 2 < 100 or w.t > 250 then
                w.phase, w.t = "settle", 0
                IssueImmediateOrder(hero, "stop")
            end
        elseif w.phase == "settle" then
            if w.t >= 40 then
                w.phase, w.t, w.f0 = "run", 0, f
                w.rec = {string.format("T %d %d %s %.1f %.2f %.1f %.1f", w.id, w.k, tr.kind, tr.delta, f, x, y)}
            end
        elseif w.phase == "run" then
            local pre = (tr.kind == "start") and 0 or 25            -- turn / stop: walking first, at the facing, 0.25 s
            local t = w.t - 1
            if t == 0 then
                if tr.kind == "start" then
                    walkOrder(hero, esc, w.f0 + tr.delta)
                else
                    walkOrder(hero, esc, w.f0)
                end
            elseif t == pre and pre > 0 then
                if tr.kind == "turn" then
                    walkOrder(hero, esc, w.f0 + tr.delta)
                else
                    IssueImmediateOrder(hero, "stop")
                end
            end
            -- (t - pre: ticks since the order of the trial; the rows before it show the walk before the turn)
            w.rec[#w.rec + 1] = string.format("R %d %.1f %.1f %.2f %d", t - pre, x, y, f, GetUnitCurrentOrder(hero))
            if t - pre >= w.dur then
                writeFile(string.format("slide_ai/walk_%d_%d.txt", w.id, w.k), table.concat(w.rec, "\n") .. "\n")
                w.k = w.k + 1
                w.phase, w.t = "home", 0
                if w.k > #w.trials then
                    IssueImmediateOrder(hero, "stop")
                    say(string.format("probe walk %d done: %d trials (files slide_ai/walk_%d_*.txt).", w.id, #w.trials, w.id))
                    walkTest = nil
                end
            end
        end
    end

    -- "-probe files" / "-probe keys": the AIs' commands by files only, or by keys (files while no key gets through); "-probe end".
    -- What each stretch cost, in slide_ai\files_test.txt: the reads and the time between two ticks (10 ms without a stutter)
    function own.meterTo(name)
        local m = own.meter
        if m and clock then
            local s = (ticks - m.t) / 100
            own.meterLines[#own.meterLines + 1] = string.format(
                "%s %.0f s: files read %d, looked for in vain %d, %.2f ms each (in vain %.2f), worst %.1f ms, %.1f ms a second; states %.1f ms a second; "
                    .. "ticks after more than 20 ms %d, 30 ms %d, 50 ms %d, 100 ms %d, worst %.0f ms; keys %d",
                m.name, s, reads - m.reads, totalMisses - m.misses,
                1000 * (perf.read - m.read) / math.max(reads - m.reads + totalMisses - m.misses, 1),
                1000 * (perf.vain - m.vain) / math.max(totalMisses - m.misses, 1), perf.readMax * 1000,
                1000 * (perf.read - m.read) / math.max(s, 1), 1000 * (perf.write - m.write) / math.max(s, 1),
                m[20], m[30], m[50], m[100], m.worst * 1000, keyCount - m.keys)
            if isPilotMachine() then
                writeFile("slide_ai/files_test.txt", table.concat(own.meterLines, "\n") .. "\n")
                say(own.meterLines[#own.meterLines])
            end
        end
        perf.readMax = 0
        own.meter = name and {name = name, t = ticks, reads = reads, misses = totalMisses, read = perf.read, vain = perf.vain, write = perf.write,
                              keys = keyCount, worst = 0, [20] = 0, [30] = 0, [50] = 0, [100] = 0} or nil
    end
    own.meterLines = {}
    function own.meterGap(gap)
        local m = own.meter
        for _, k in ipairs({20, 30, 50, 100}) do
            if gap > k / 1000 then m[k] = m[k] + 1 end
        end
        if gap > m.worst then m.worst = gap end
    end

    function probe.command(msg)
        local words = {}
        for w in string.gmatch(string.lower(msg), "%S+") do
            words[#words + 1] = w
        end
        if words[1] ~= "-probe" then
            return
        end
        local cmd = words[2]
        local n = {}
        for i = 3, #words do
            n[#n + 1] = tonumber(words[i])
        end
        if cmd == "files" or cmd == "keys" or cmd == "end" then
            own.always = cmd == "files"
            own.period = n[1] and n[1] >= 3 and n[1] <= 50 and n[1] // 1 or 9
            own.meterTo(cmd ~= "end" and (words[3] and cmd .. " " .. words[3] or cmd) or nil)
        elseif cmd == "terrain" and #n >= 4 then
            probe.start(n[1], n[2], n[3], n[4], n[5], "terrain")
        elseif cmd == "near" and n[1] then
            local esc = localEscaper()
            if not esc or not esc:getHero() then
                say("probe: no hero.")
                return
            end
            local x, y, r = esc:getHeroX(), esc:getHeroY(), n[1]
            probe.start(x - r, y - r, x + r, y + r, n[2] or 8, "near")
        elseif cmd == "map" then
            local m = mecRequire("globals")
            local g = m and m.globals
            if not g or not g.MAP_MIN_X then
                say("probe: the map bounds are not reachable.")
                return
            end
            probe.start(g.MAP_MIN_X, g.MAP_MIN_Y, g.MAP_MAX_X, g.MAP_MAX_Y, n[1] or 128, "map")
        elseif cmd == "walk" then
            if words[3] == "stop" then
                walkTest = nil
                say("probe walk stopped.")
            else
                walkTestStart(n[1], n[2])
            end
        elseif cmd == "trace" then
            probe.trace = (words[3] == "on" or words[3] == "1")
            say("probe trace " .. (probe.trace and "on (line G in the states)" or "off"))
        elseif cmd == "stop" then
            if scan then
                probe.flush(true)
            end
            scan = nil
            say("probe stopped.")
        else
            local types = probe.types()
            say(string.format("probe: terrain types %s, death causes %s, trace %s, scan %s. Commands: -probe terrain x0 y0 x1 y1 [step], "
                .. "-probe near R [step], -probe map [step], -probe trace on|off, -probe walk [ms] [hero], -probe stop.",
                types and "reachable" or "NOT reachable", probeDeathHook and "recorded" or "not recorded",
                probe.trace and "on" or "off", scan and string.format("running (%d/%d rows)", scan.j, scan.ny) or "idle"))
        end
    end
    -- </dev>

    local function chatOfAll(t, text, exact)
        for p = 0, bj_MAX_PLAYERS - 1 do
            TriggerRegisterPlayerChatEvent(t, Player(p), text, exact)
        end
    end

    local function setupAiCommands()
        local t = CreateTrigger()
        chatOfAll(t, "-ai", false)
        TriggerAddAction(t, function()
            local ok, err = pcall(aiCommand, GetEventPlayerChatString())
            if not ok then
                print("slide_ai: -ai: " .. tostring(err))
            end
        end)
        -- <dev>
        local tp = CreateTrigger()
        chatOfAll(tp, "-probe", false)
        TriggerAddAction(tp, function()
            local ok, err = pcall(probe.command, GetEventPlayerChatString())
            if not ok then
                print("slide_ai: -probe: " .. tostring(err))
            end
        end)
        -- </dev>
        -- -sn 0 / -sn 1: names of the AIs (MEC's own -sn hides the names of the players, not ours)
        local t3 = CreateTrigger()
        chatOfAll(t3, "-sn", false)
        TriggerAddAction(t3, function()
            local id = GetTriggerPlayer() and GetPlayerId(GetTriggerPlayer()) or 0
            local arg = string.match(string.lower(GetEventPlayerChatString() or ""), "^%-sn%s+(%S+)")
            if arg == "0" or arg == "false" or arg == "off" then
                namesHidden[id] = true
            elseif arg == "1" or arg == "true" or arg == "on" then
                namesHidden[id] = nil
            end
            pcall(updateNameTags)
        end)
    end

    -- Rights on MEC's own commands (-el end of the level, -gotl X go to level X, ...) for the first player, as MEC does in
    -- test mode: it keeps them for the names the map's author chose. Nothing else of MEC's commands is touched.
    local rightsGiven = false
    local function giveRights(esc)
        rightsGiven = true
        pcall(function() esc:setIsTrueMaximaxou(true) end)
    end

    -- Race: the player has just respawned; the AI heroes restart with them (same level, same place,
    -- same facing). Dead ones are recreated first.
    local function syncAiToHuman(me, k, e)
        local levels = MEC_core.getLevels()
        local lv = currentLevel(me)
        if lv then
            levels.levelProgressionState[e:getId()] = lv.id
        end
        if not e:getHero() or not e:isAlive() then
            if e:getHero() then
                e:removeHero()
            end
            e:createHeroAtStart()
        end
        local hero = e:getHero()
        if not hero then
            return
        end
        pcall(function() e:enableSlide(false) end)            -- plus de glissade en cours ni de vol
        pcall(function()
            e:setLastZ(0)
            e:setOldDiffZ(0)
            e:setSpeedZ(0)
            e:setHeroFlyHeight(0, 0)
        end)
        pcall(IssueImmediateOrder, hero, "stop")              -- (StopUnit is internal to MEC)
        e:moveHero(me:getHeroX(), me:getHeroY())
        pcall(function() e:setHeroFacing(me:getHeroFacing()) end)
        local h = aiHero(k)
        if h then
            h.pending, h.lastWalkAngle, h.deadSince, h.walkX, h.walkY = {}, nil, nil, nil, nil
        end
    end

    -- MEC restarts the level when the last hero dies, but when two heroes die together each one sees the other still
    -- alive and nobody restarts it: 2026-11-10, Impossible Slide level 7, the player and the 3 AIs dead for minutes. After
    -- 6 s with everybody dead (no one left to revive anyone), the level is started again for all, as startAi does.
    local allDeadSince = nil

    local function restartIfAllDead(me)
        if aiMode ~= "coop" and aiMode ~= "demo" then
            allDeadSince = nil
            return
        end
        local dead = not me:isAlive()
        for _, e in pairs(aiEscs) do
            if e:getHero() and e:isAlive() then
                dead = false
            end
        end
        -- (the other players: one of them alive can revive the others. The level used to start again under their feet)
        local lv0 = currentLevel(me)
        local others = {}
        for p = 0, bj_MAX_PLAYERS - 1 do
            local e = p ~= hostPlayerId() and inGame(p) and MEC_core.getEscapers():get(p) or nil
            local l = e and e:getHero() and currentLevel(e)
            if l and lv0 and l.id == lv0.id then
                others[#others + 1] = e
                if e:isAlive() then
                    dead = false
                end
            end
        end
        if not dead then
            allDeadSince = nil
            return
        end
        allDeadSince = allDeadSince or ticks
        if ticks - allDeadSince < 600 then
            return
        end
        allDeadSince = nil
        local levels = MEC_core.getLevels()
        local lv = currentLevel(me)
        local levelId = lv and lv.id or 0
        local list = {me}
        for _, e in pairs(aiEscs) do
            list[#list + 1] = e
        end
        for _, e in ipairs(others) do
            list[#list + 1] = e
        end
        for _, e in ipairs(list) do
            pcall(function()
                levels.levelProgressionState[e:getId()] = levelId
                if e:getHero() then
                    forgetSlide(e)
                    e:removeHero()
                end
                e:createHeroAtStart()
            end)
        end
    end

    -- No key for 0.05 s while an AI plays: the chat is open on the companion's computer, or Warcraft is behind another window
    -- (11 of the 29 deaths of the AIs in the games of 2026-12-29: 1 to 10 s without a command). The companion then writes the
    -- same commands in files, read here and sent to every computer like those of the setup. In the game (2026-12-30) a file read costs
    -- 20 ms, one that is not there 0.3 ms: one file every own.period ticks, looked for often from when it is due.
    function own.relay()
        local RELAY_IDLE, RELAY_AGAIN, RELAY_SLOW = 5, 3, 25
        if not own.always and ticks - lastKeyTick < RELAY_IDLE then
            own.nextRead, own.unread = 0, 0
            return
        elseif ticks < own.nextRead then
            return
        end
        local wanted = false
        for _, h in ipairs(heroes) do
            if (h.index >= 1 or aiDemo) and not h.hold then
                local esc = heroEscaper(h)
                wanted = wanted or (esc and esc:getHero() and esc:isAlive()) and true or false
            end
        end
        local r0 = clock and clock()
        local text = readCommand(true)
        if r0 then
            local r = clock() - r0
            perf.read = perf.read + r
            if r > perf.readMax then perf.readMax = r end
            if not text then perf.vain = perf.vain + r end
        end
        own.unread = text and 0 or own.unread + 1
        own.nextRead = ticks + (text and own.period or (wanted and own.unread < 100) and RELAY_AGAIN or RELAY_SLOW)
        if text then
            -- (left over from the silence before, all its commands past: the next one at once)
            local last = nil
            for at in string.gmatch(text, "C %-?%d+ %-?[%d%.]+ (%-?%d+)") do last = math.max(last or -1, tonumber(at)) end
            if last and last > 0 and last < ticks then
                own.nextRead = ticks + 1
            end
        end
        if text then
            sendToAll(text)
        end
    end

    local function tick()
        local me = localEscaper()
        if hostLeft then
            hostLeft = false
            if aiDemo then
                removeAi()                   -- (never play the hero of a player who did not ask for it)
            end
        end
        if ticks % 100 == 0 and pilotId ~= nil and not inGame(pilotId) and inGame(hostPlayerId()) then
            -- the player who had the companion left: the AIs wait for another one
            pilotId, companionSeen, rolesCount, namesSeq = nil, false, 0, -1
            if aiMode ~= "none" then
                aiSeq = aiSeq + 1
                waitForCompanion()
            end
        end
        if not me or not me:getHero() then
            ticks = ticks + 1
            return
        end
        if not rightsGiven then
            giveRights(me)
        end
        -- companion files: at setup, and while its keys do not get through (own.relay)
        if setupUntil > ticks and aiMode ~= "none" and not aiPaused and rolesCount > 0 and namesSeq == aiSeq then
            setupUntil = ticks                -- the companion is on its way: no more reading
        end
        local setup = ticks < setupUntil
            or (aiMode ~= "none" and not aiPaused and (rolesCount == 0 or namesSeq ~= aiSeq))
        if setup and ticks % SETUP_READ_EVERY == 0 and ticks - lastKeyTick > KEY_IDLE then
            local r0 = clock and clock()
            local text = isPilotMachine() and readCommand() or nil
            if r0 then
                perf.read = perf.read + (clock() - r0)
            end
            if text then
                sendToAll(text)                -- (every machine applies it)
            end
        elseif not setup and aiMode ~= "none" and not aiPaused and not aiWaiting
                and isPilotMachine() then
            own.relay()
        end
        -- The AIs must never be "AFK" for MEC (20 s without click, order, mouse or camera). On ice, they
        -- turn without giving orders: AFK after 20 s. And if all living heroes are AFK while a hero
        -- is dead (the player), MEC kills the AFK ones 8 s later: everyone restarts from the start, a life lost. MEC
        -- counts a move of the player's mouse (escaper.mouseX, read every 0.1 s): we move it
        -- by one unit, on the hero, every second.
        if aiCount > 0 and ticks % 100 == 50 then
            for _, e in pairs(aiEscs) do
                pcall(function()
                    if e:getHero() and e:isAlive() then
                        e.mouseX = e:getHeroX() + ((ticks // 100) % 2 == 0 and 1 or -1)
                        e.mouseY = e:getHeroY()
                    end
                end)
            end
        end
        if aiCount > 0 and ticks % 50 == 25 then
            pcall(function()
                local levels = MEC_core.getLevels()
                if aiMode == "coop" then
                    -- (the heroes must count as alive for MEC, and the player must not respawn alone)
                    setProgression("all")
                    noAutorevive()
                end
                -- each AI's level switched on (MEC only counts human players)
                for _, e in pairs(aiEscs) do
                    local l = levels:get(levels.levelProgressionState[e:getId()])
                    if l and not l:isActivated() then
                        l:activate(true)
                    end
                end
            end)
        end
        if aiWaiting and not aiPaused and namesSeq == aiSeq then
            aiWaiting = false                -- the companion has taken the request: the AIs go
            holdAiHeroes(false)
        end
        if aiMode == "versus" and aiCount > 0 and ticks % 10 == 0 then
            -- race: a rival is always on the player's level. The player passed a level (or went to another one) while the
            -- rival was dead or still on its way: it is put at the start of the player's level, alive, at once (it used to
            -- follow only when it was waiting at the finish, or when the player came back to life)
            local myLv = currentLevel(me)
            for k, e in pairs(aiEscs) do
                local dLv = currentLevel(e)
                if not isRacer(k) and myLv and dLv and myLv.id ~= dLv.id then
                    pcall(function()
                        local levels = MEC_core.getLevels()
                        levels.levelProgressionState[e:getId()] = myLv.id
                        if e:getHero() then
                            e:removeHero()
                        end
                        e:createHeroAtStart()
                        local h = aiHero(k)
                        if h then
                            h.pending, h.lastWalkAngle, h.deadSince, h.waitEnd, h.walkX, h.walkY = {}, nil, nil, nil, nil, nil
                        end
                        levels:deactivateEmptyLevels()
                    end)
                end
            end
        end
        if aiCount > 0 and ticks % 10 == 0 then
            for k, e in pairs(aiEscs) do
                local h = aiHero(k)
                if h and h.waitEnd then
                    -- the AI was waiting at the finish: the player passed (race: it passes too; coop: MEC did it)
                    local myLv, dLv = currentLevel(me), currentLevel(e)
                    if not (myLv and dLv) or myLv.id ~= dLv.id then
                        h.waitEnd = false
                        if aiMode == "versus" and not isRacer(k) and myLv and dLv and myLv.id > dLv.id
                                and nextLevelOrig then
                            pcall(nextLevelOrig, MEC_core.getLevels(), e, true)
                        end
                    end
                end
            end
        end
        if ticks % 50 == 0 then
            pcall(restartIfAllDead, me)
        end
        if #saves > 0 and ticks % 10 == 0 then
            pruneSaves()
        end
        -- AIs that never received a command: say so (keys not confirmed, companion not piloting)
        if aiMode ~= "none" and aiCount > 0 and not aiPaused and not aiWaiting and not noCmdWarned then
            -- counted only while an AI hero is there to be commanded (alive, not held at the start): MEC creates the
            -- heroes some time after the game starts, and a hero held or dead gets no command
            local any, ready, detail = false, false, {}
            for _, h in ipairs(heroes) do
                if h.index >= 1 then
                    local esc = heroEscaper(h)
                    local alive = esc and esc:getHero() and esc:isAlive() and true or false
                    if h.appliedSeq ~= -1 then     -- (-1: none yet; the commands by keys have no number: -2)
                        any = true
                    end
                    if alive and not h.hold then
                        ready = true
                    end
                    detail[#detail + 1] = string.format("%d:%d:%s:%s", h.index, h.appliedSeq, alive and 1 or 0, h.hold and 1 or 0)
                end
            end
            noCmdTicks = (any or not ready) and 0 or noCmdTicks + 1
            if noCmdTicks > 1500 then
                noCmdWarned = true
                -- (line NC of the state: the companion prints when and why, 2026-11-26: the warning came at every game,
                -- 20 to 30 s in, while the AIs played)
                noCmdDetail = string.format("NC %d %d %s %s", ticks, aiSeq, tostring(namesSeq), table.concat(detail, " "))
                say("the AIs get no command: look at the companion's window")
            end
        end
        if aiMode == "versus" and aiCount > 0 then
            local alive = me:isAlive()
            if humanDead and alive then
                for k, e in pairs(aiEscs) do
                    if not isRacer(k) then        -- (a racer runs its own game)
                        local ok, err = pcall(syncAiToHuman, me, k, e)
                        if not ok then
                            print("slide_ai: versus: " .. tostring(err))
                        end
                    end
                end
            end
            humanDead = not alive
        end
        for _, h in ipairs(heroes) do
            local esc = heroEscaper(h)
            if esc and esc:getHero() then
                if not esc:isAlive() then
                    h.pending = {}             -- dead: commands decided for the previous life
                    if not h.deadSince and (h.index >= 1 or aiDemo) then
                        -- where it was alive 0.5 s before it died (on the ice, away from the wall that killed it)
                        h.safe = nil
                        for i = #(h.trail or {}), 1, -1 do
                            if h.trail[i][1] <= ticks - 50 then
                                h.safe = h.trail[i]
                                break
                            end
                        end
                    end
                    h.deadSince = h.deadSince or ticks
                    if h.index >= 1 and aiMode ~= "coop" and ticks - h.deadSince > REVIVE_AFTER then
                        -- MEC did not respawn it (it only counts human players); coop: the player
                        -- (or another AI) revives it
                        h.deadSince = nil
                        pcall(function()
                            esc:removeHero()
                            esc:createHeroAtStart()
                        end)
                    end
                else
                    if h.deadSince and (h.index >= 1 or aiDemo) and h.safe then
                        -- just revived (circle): trapped in death terrain -> back to where it was safe (demo: the
                        -- player's hero too, the companion plays it)
                        local ok, err = pcall(function()
                            if trappedInDeathTerrain(esc:getHeroX(), esc:getHeroY()) then
                                esc:moveHero(h.safe[2], h.safe[3])
                                h.trail = {}
                            end
                        end)
                        if not ok then
                            print("slide_ai: revive: " .. tostring(err))
                        end
                    end
                    h.deadSince = nil
                    if (h.index >= 1 or aiDemo) and ticks % 10 == 0 and laneKey(esc) == -99999 then
                        h.trail = h.trail or {}
                        h.trail[#h.trail + 1] = {ticks, esc:getHeroX(), esc:getHeroY()}
                        if #h.trail > 40 then
                            table.remove(h.trail, 1)
                        end
                    end
                end
                if (aiPaused or aiWaiting) and h.index >= 1 then
                    h.pending = {}             -- AI paused: no command
                end
                while h.pending[1] and ticks >= h.pending[1].at do
                    local c = table.remove(h.pending, 1)
                    applyCommand(h, esc, c.seq, c.angle, c.stop)
                    if c.target >= 0 then
                        h.appliedTarget = c.target
                    end
                end
                -- Off the ice, the game stops the hero (MEC sends a player's on to its last click: AutoContinueAfterSliding): it gets
                -- its last order again at once, unless that was "stop" or a sharp turn; it stood there until the next order
                -- otherwise, some 0.1 s. (The planner counts on it: fast_planner.py, keep_on.)
                if h.index >= 1 or aiDemo then
                    if not esc:isAlive() then
                        h.iceTurn = nil
                    elseif esc:isSliding() then
                        -- (ice that slides backwards: MEC turns the hero round as it leaves it, it stops there)
                        h.iceTurn = (not esc.getSlideSpeed or esc:getSlideSpeed() >= 0) and (esc:getRemainingDegreesToTurn() or 0) or nil
                    elseif h.iceTurn then
                        if h.keepOn and not (aiPaused or aiWaiting) and h.lastWalkAngle == nil and math.abs(h.iceTurn) <= KEEP_ON_ANGLE then
                            local tick = h.appliedTick
                            applyCommand(h, esc, h.appliedSeq, (esc:getHeroFacing() + h.iceTurn) % 360, false)
                            h.appliedTick = tick           -- (the companion's command was applied when it was)
                        end
                        h.iceTurn = nil
                    end
                end
                if ticks % 3 == 1 then
                    local ok, err = pcall(handleMeteor, h, esc)
                    if not ok and not meteorErrorShown then
                        meteorErrorShown = true
                        print("slide_ai: meteor: " .. tostring(err))
                    end
                end
            end
        end
        -- (keyStage used to be reset here while the player was dead: in co-op that is exactly when the AIs must be
        -- piloted to the rescue, and a command split over two ticks was lost; the timeout of onKey replaces it)
        if ticks % 2 == 0 and aiCount > 0 then
            local ok, err = pcall(updateNameTags)
            if not ok then
                print("slide_ai: hero names: " .. tostring(err))
            end
        end
        -- <dev>
        if walkTest then
            local ok, err = pcall(walkTestTick)
            if not ok then
                walkTest = nil
                print("slide_ai: probe walk: " .. tostring(err))
            end
        end
        -- </dev>
        -- The states: built and written by the pilot's machine only (the companion runs there; every machine looking for it
        -- writes one a second). With no AI playing and no
        -- key of the companion for 3 s (nobody uses Slide AI in this game), one a second instead of 16: the "... AI" map
        -- then costs next to nothing more than the map itself; the companion's keys (its calibration, its first
        -- commands) or -ai bring the full rate back at once.
        local every = stateEvery
        if aiMode == "none" and not setup and ticks - lastKeyTick > IDLE_AFTER_KEYS then
            every = IDLE_STATE_EVERY
        end
        if pilotId == nil and aiMode ~= "none" and GetPlayerId(GetLocalPlayer()) ~= hostPlayerId() then
            every = IDLE_STATE_EVERY
        end
        -- <dev>
        if probe.trace or scan or walkTest then
            every = stateEvery
        end
        -- </dev>
        -- (and at once when the mode changes: -ai stop, the companion learns it without waiting the second)
        if own.group and aiMode ~= "none" and ticks % 25 == 0 then
            pcall(own.scan)
        end
        if (ticks % every == 0 or aiMode ~= stateMode) and isPilotMachine() then
            writeState()
        end
        stateMode = aiMode
        ticks = ticks + 1
    end

    local function start()
        session = GetRandomInt(1, 999999)
        hookSlideSwitch()
        setupKeys()
        setupAiCommands()
        setupSync()
        if not shellTrig then
            pcall(setupShells)                 -- (a trigger made by every machine, not only by the one writing the states)
            shellTrig = shellTrig or true
        end
        if own.types then
            pcall(own.prepare)
        end
        -- what killed each hero, as the map records it (MEC DeathCause): the companion shows it in its console. (The map's
        -- desync probe uses the same hook when it is on: it then takes over.)
        pcall(function()
            local dc = mecRequire("src.core.Log.DeathCause")
            if dc and dc.setHeroDeathListener then
                probeDeathHook = true          -- <dev/>
                dc.setHeroDeathListener(function(id, x, y, cause)
                    local text = tostring(cause or "?"):gsub("[;%c]", " "):sub(1, 90)
                    recentDeaths[#recentDeaths + 1] = {id = id or -1, x = math.floor((x or 0) + 0.5), y = math.floor((y or 0) + 0.5),
                                                       cause = text, at = clock and clock() or 0}
                    while #recentDeaths > 8 do table.remove(recentDeaths, 1) end
                end)
            end
        end)
        TimerStart(CreateTimer(), PERIOD, true, function()
            if failed then
                return
            end
            local t0 = clock and clock()
            if t0 then
                if perf.last then
                    local gap = t0 - perf.last
                    -- <dev>
                    if own.meter then own.meterGap(gap) end
                    -- </dev>
                    if gap > 0.05 then perf.h50 = perf.h50 + 1 end
                    if gap > 0.1 then perf.h100 = perf.h100 + 1 end
                    if gap > perf.gap then perf.gap = gap end
                end
                perf.last = t0
                if t0 - perf.windowStart > 1.0 then      -- one-second window for the worst values
                    perf.gapShown, perf.stepShown = perf.gap, perf.step
                    perf.writeShown, perf.buildShown = perf.writeMax, perf.buildMax
                    perf.preloadShown, perf.genEndShown = perf.preloadMax, perf.genEndMax
                    perf.preloadMax, perf.genEndMax = 0, 0
                    perf.genStartShown, perf.genStartMax = perf.genStartMax, 0
                    if perf.winCount > 0 then           -- average write over the second: space the states out?
                        local avg = perf.winWrite / perf.winCount
                        stateEvery = (avg > 0.030 and 25) or (avg > 0.020 and 16) or (avg > 0.010 and 12)
                            or (avg > 0.005 and 8) or STATE_EVERY
                    end
                    perf.winWrite, perf.winCount = 0, 0
                    perf.gap, perf.step, perf.writeMax, perf.buildMax = 0, 0, 0, 0
                    perf.windowStart = t0
                end
            end
            local ok, err = pcall(tick)
            if not ok then
                failed = true
                print("slide_ai: error, piloting stopped: " .. tostring(err))
            end
            if t0 then
                local w = clock() - t0
                perf.work = perf.work + w
                if w > perf.step then perf.step = w end
            end
        end)
        -- <dev>
        -- (after the main timer: the tests take the first one)
        TimerStart(CreateTimer(), 0.03, true, function()
            local ok, err = pcall(probe.tick)
            if not ok then
                scan = nil
                print("slide_ai: probe: " .. tostring(err))
            end
        end)
        -- </dev>
        say("type -ai to play with the AIs")
    end

    local slideAiOldMain = main
    function main()
        slideAiOldMain()
        -- heroes appear earlier: MEC starts it by itself at 3 s (start sound at 2 s); at 0.5 s, the
        -- heroes arrive ~1.5 s after the launch (MEC does not do it again afterwards)
        local early = CreateTrigger()
        TriggerRegisterTimerEvent(early, 0.5, false)
        TriggerAddAction(early, function()
            pcall(function() MEC_core.spawnHeroes() end)
        end)
        local t = CreateTrigger()
        TriggerRegisterTimerEvent(t, 0.6, false)
        TriggerAddAction(t, function()
            local ok, err = pcall(start)
            if not ok then
                print("slide_ai: cannot start: " .. tostring(err))
            end
        end)
    end
end
