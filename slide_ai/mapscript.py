"""The map's own triggers (the World Editor's GUI triggers, converted to Lua in war3map.lua), RUN in a small Lua world.

scripted.py reads two patterns of these triggers with regular expressions (a region that repaints the terrain, a region that
wins). The maps of 2026-12-23 do much more: regions that teleport the hero (Slideme4's planets), circles that must all be
entered before a gate opens (The Slide Garden 2026), ground that comes and goes on a timer (slideme15 level 9), regions that
kill, some of them switched on and off (slideme6), units created and ordered about. Instead of one pattern per map, the
triggers are run, with the few natives they use written here; everything else (effects, texts, sounds, cameras) does nothing.

Only what the World Editor wrote is loaded: InitGlobals, the regions, the units placed on the map, the functions Trig_* and
InitTrig_*. MEC's own code (3 MB) is not.

    w = ScriptWorld(source)            source: MapScript(lua text of the map)
    w.hero(0, x, y)                    place / move a hero (the regions it enters fire their triggers at the next step)
    w.step(dt)                         advance the clock
    w.events()                         what happened since the last call: [(time, kind, ...)]
        ("paint", x, y, tile, size, shape)  ("teleport", hero, x, y)  ("kill", hero)  ("victory",)  ("enable" / "disable",
        trigger)  ("unit", id, type, x, y)  ("gone", id)
"""
from __future__ import annotations

import re

MAPSCRIPT_VERSION = 1

_HEAD = re.compile(r"^function\s+(\w+)\s*\(([^)]*)\)[ \t\r]*\n", re.M)
_END = re.compile(r"^end[ \t\r]*$", re.M)
_RECT_LINE = re.compile(r"^\s*(gg_rct_\w+\s*=\s*Rect\([^)]*\))", re.M)
_GLOBAL_LINE = re.compile(r"^udg_\w+\s*=\s*[^\n]+$", re.M)
_TRIG_NAME = re.compile(r"^\s*(gg_trg_\w+)\s*=\s*CreateTrigger\(\)", re.M)

PRELUDE = r"""
local stub = {}
local zero = function() return 0 end
local nope = function() return false end
setmetatable(stub, {__index = function() return stub end, __newindex = function() end, __call = function() return stub end,
    __add = zero, __sub = zero, __mul = zero, __div = zero, __mod = zero, __unm = zero, __pow = zero, __idiv = zero,
    __concat = function() return "" end, __lt = nope, __le = nope, __len = zero})
local G = _G
local floor, sqrt, abs, cos, sin, rad = math.floor, math.sqrt, math.abs, math.cos, math.sin, math.rad
local create, resume, yield, status = coroutine.create, coroutine.resume, coroutine.yield, coroutine.status

W = {now = 0.0, out = {}, sleeping = {}, units = {}, cells = {}, timers = {}, inrange = {}, seed = 1, speeds = {}, nid = 0,
     errors = {}, deaths = {}, herotype = "E000"}
local W = W
W.enter = {}                         -- every (trigger, region) registered with an "enter" event
local ctx = {}                       -- the event being handled: trigger, unit, enum unit...

local function log(...) W.out[#W.out + 1] = {W.now, ...} end
local function fourcc(s) return s end      -- (type codes stay readable: every use of them is a comparison)
G.FourCC = fourcc

-- threads (TriggerSleepAction) --------------------------------------------------------------------------------------------
local function run(co, c)
    local before = ctx
    ctx = c
    local ok, wait = resume(co)
    ctx = before
    if not ok then
        W.errors[#W.errors + 1] = tostring(c.trigger and c.trigger.name) .. ": " .. tostring(wait)
    elseif status(co) ~= "dead" then
        W.sleeping[#W.sleeping + 1] = {at = W.now + math.max(wait or 0.0, 0.0), co = co, c = c}
    end
end
G.TriggerSleepAction = function(s) if coroutine.isyieldable() then yield(s) end end
G.PolledWait = G.TriggerSleepAction

-- triggers ----------------------------------------------------------------------------------------------------------------
local function check(t)
    for _, f in ipairs(t.conditions) do
        local ok, v = pcall(f)
        if ok and v == false then return false end
        if not ok then W.errors[#W.errors + 1] = tostring(t.name) .. " (condition): " .. tostring(v) end
    end
    return true
end
local function start(t, c)
    for _, f in ipairs(t.actions) do run(create(f), c) end
end
local function fire(t, c)
    if not t.on then return end
    c.trigger = t
    local before = ctx
    ctx = c
    local ok = check(t)
    ctx = before
    if ok then start(t, c) end
end
G.CreateTrigger = function() return {on = true, actions = {}, conditions = {}} end
G.TriggerAddAction = function(t, f) t.actions[#t.actions + 1] = f end
G.TriggerAddCondition = function(t, f) t.conditions[#t.conditions + 1] = f end
G.Condition = function(f) return f end
G.Filter = G.Condition
G.EnableTrigger = function(t) if t ~= stub and not t.on then t.on = true; log("enable", t.name) end end
G.DisableTrigger = function(t) if t ~= stub and t.on then t.on = false; log("disable", t.name) end end
G.DestroyTrigger = G.DisableTrigger
G.IsTriggerEnabled = function(t) return t.on end
G.GetTriggeringTrigger = function() return ctx.trigger end
G.TriggerExecute = function(t) start(t, {trigger = t, unit = ctx.unit}) end
G.ConditionalTriggerExecute = function(t) if check(t) then start(t, {trigger = t, unit = ctx.unit}) end end
G.TriggerEvaluate = check
G.GetTriggerUnit = function() return ctx.unit end
G.GetEnteringUnit, G.GetLeavingUnit, G.GetDyingUnit = G.GetTriggerUnit, G.GetTriggerUnit, G.GetTriggerUnit
G.GetFilterUnit = function() return ctx.filter end
G.GetEnumUnit = function() return ctx.enum end

-- places ------------------------------------------------------------------------------------------------------------------
G.Rect = function(a, b, c, d) return {math.min(a, c), math.min(b, d), math.max(a, c), math.max(b, d)} end
G.GetRectMinX = function(r) return r[1] end
G.GetRectMinY = function(r) return r[2] end
G.GetRectMaxX = function(r) return r[3] end
G.GetRectMaxY = function(r) return r[4] end
G.GetRectCenterX = function(r) return 0.5 * (r[1] + r[3]) end
G.GetRectCenterY = function(r) return 0.5 * (r[2] + r[4]) end
G.Location = function(x, y) return {x = x, y = y} end
G.GetRectCenter = function(r) return {x = 0.5 * (r[1] + r[3]), y = 0.5 * (r[2] + r[4])} end
local function rnd() W.seed = (W.seed * 1103515245 + 12345) % 2147483648; return W.seed / 2147483648 end
G.GetRandomReal = function(a, b) return a + (b - a) * rnd() end
G.GetRandomInt = function(a, b) return a + floor((b - a + 1) * rnd()) end
G.GetRandomDirectionDeg = function() return 360 * rnd() end
G.GetRandomLocInRect = function(r) return {x = r[1] + (r[3] - r[1]) * rnd(), y = r[2] + (r[4] - r[2]) * rnd()} end
G.GetLocationX = function(p) return p.x end
G.GetLocationY = function(p) return p.y end
G.OffsetLocation = function(p, dx, dy) return {x = p.x + dx, y = p.y + dy} end
G.PolarProjectionBJ = function(p, d, a) return {x = p.x + d * cos(rad(a)), y = p.y + d * sin(rad(a))} end
G.DistanceBetweenPoints = function(p, q) return sqrt((p.x - q.x) ^ 2 + (p.y - q.y) ^ 2) end
G.AngleBetweenPoints = function(p, q) return math.deg(math.atan(q.y - p.y, q.x - p.x)) end
G.RectContainsCoords = function(r, x, y) return r[1] <= x and x <= r[3] and r[2] <= y and y <= r[4] end
G.RectContainsUnit = function(r, u) return G.RectContainsCoords(r, u.x, u.y) end
G.RectContainsLoc = function(r, p) return G.RectContainsCoords(r, p.x, p.y) end

-- regions: a region covers the 32 x 32 cells its rectangle touches ----------------------------------------------------------
local function key(i, j) return i * 65536 + j + 32768 end
local nregion = 0
local function region(t, r, leave)
    if r == nil or r == stub or t == nil then return end
    nregion = nregion + 1
    local g = {t = t, leave = leave, n = nregion, rect = r}
    for i = floor(r[1] / 32), floor(r[3] / 32) do
        for j = floor(r[2] / 32), floor(r[4] / 32) do
            local k = key(i, j)
            local c = W.cells[k]
            if not c then c = {}; W.cells[k] = c end
            c[#c + 1] = g
        end
    end
    if not leave then W.enter[#W.enter + 1] = {t = t, r = r} end
end
G.TriggerRegisterEnterRectSimple = function(t, r) region(t, r, false) end
G.TriggerRegisterLeaveRectSimple = function(t, r) region(t, r, true) end
G.TriggerRegisterUnitInRangeSimple = function(t, d, u) if u and u ~= stub then W.inrange[#W.inrange + 1] = {t = t, d = d, u = u, seen = {}} end end
G.TriggerRegisterUnitInRange = function(t, u, d) G.TriggerRegisterUnitInRangeSimple(t, d, u) end
G.TriggerRegisterTimerEventPeriodic = function(t, s) W.timers[#W.timers + 1] = {t = t, period = math.max(s, 0.01), at = W.now + s} end
G.TriggerRegisterTimerEventSingle = function(t, s) W.timers[#W.timers + 1] = {t = t, at = W.now + s} end
G.TriggerRegisterTimerEvent = function(t, s, p) if p then G.TriggerRegisterTimerEventPeriodic(t, s) else G.TriggerRegisterTimerEventSingle(t, s) end end
G.TriggerRegisterUnitEvent = function(t, u, e) if e == "death" then t.unitDeath = u; W.deaths[#W.deaths + 1] = t end end
G.TriggerRegisterAnyUnitEventBJ = function(t, e) if e == "death" then W.deaths[#W.deaths + 1] = t end end
G.TriggerRegisterDeathEvent = function(t, u) G.TriggerRegisterUnitEvent(t, u, "death") end
G.EVENT_UNIT_DEATH, G.EVENT_PLAYER_UNIT_DEATH = "death", "death"

-- timers -------------------------------------------------------------------------------------------------------------------
G.CreateTimer = function() return {} end
G.StartTimerBJ = function(tm, periodic, s) G.bj_lastStartedTimer = tm; if tm then tm.at, tm.period = W.now + s, periodic and s or nil; W.timers[#W.timers + 1] = tm end end
G.CreateTimerBJ = function(periodic, s) local tm = {}; G.StartTimerBJ(tm, periodic, s); return tm end
G.GetLastCreatedTimerBJ = function() return G.bj_lastStartedTimer end
G.TriggerRegisterTimerExpireEventBJ = function(t, tm) if tm then tm.trigs = tm.trigs or {}; tm.trigs[#tm.trigs + 1] = t end end
G.TriggerRegisterTimerExpireEvent = G.TriggerRegisterTimerExpireEventBJ

-- units --------------------------------------------------------------------------------------------------------------------
G.UNIT_TYPE_HERO = "hero"
G.Player = function(p) return p end
G.PLAYER_NEUTRAL_AGGRESSIVE, G.PLAYER_NEUTRAL_PASSIVE = "aggressive", "passive"
local function newUnit(owner, ty, x, y, a)
    W.nid = W.nid + 1
    local u = {id = W.nid, type = ty, x = x, y = y, owner = owner, facing = a or 270.0, alive = true, speed = W.speeds[ty] or 0.0, inside = {}}
    W.units[#W.units + 1] = u
    G.bj_lastCreatedUnit = u
    log("unit", u.id, ty, x, y)
    return u
end
W.newUnit = newUnit
G.BlzCreateUnitWithSkin = newUnit
G.CreateUnit = newUnit
G.CreateUnitAtLoc = function(p, ty, l, a) return newUnit(p, ty, l.x, l.y, a) end
G.CreateNUnitsAtLoc = function(n, ty, p, l, a)
    local g = {}
    for i = 1, n do g[i] = newUnit(p, ty, l.x, l.y, a) end
    G.bj_lastCreatedGroup = g
    return g
end
G.CreateNUnitsAtLocFacingLocBJ = function(n, ty, p, l, q) return G.CreateNUnitsAtLoc(n, ty, p, l, 0.0) end
G.GetLastCreatedUnit = function() return G.bj_lastCreatedUnit end
G.GetLastCreatedGroup = function() return G.bj_lastCreatedGroup end
local function gone(u, kind)
    if u == nil or u == stub or not u.alive then return end
    if u.hero then log("kill", u.hero); return end
    u.alive = false
    u.removed = true
    log(kind, u.id)
    for _, t in ipairs(W.deaths) do
        if kind == "gone" and (t.unitDeath == nil or t.unitDeath == u) and u.died then fire(t, {unit = u}) end
    end
end
G.RemoveUnit = function(u) gone(u, "gone") end
G.KillUnit = function(u) if u and u ~= stub then u.died = true; gone(u, "gone") end end
G.UnitDamageTargetBJ = function(a, u, d) if u and u.hero and d >= 100 then log("kill", u.hero) end; return true end
G.UnitDamageTarget = G.UnitDamageTargetBJ
G.UnitDamagePointLoc = function(a, delay, radius, l, d) end
G.SetUnitX = function(u, x) if u and u ~= stub then u.x = x end end
G.SetUnitY = function(u, y) if u and u ~= stub then u.y = y end end
G.SetUnitPosition = function(u, x, y)
    if u == nil or u == stub then return end
    u.x, u.y, u.tx = x, y, nil
    if u.hero then log("teleport", u.hero, x, y) else log("moved", u.id, x, y) end
end
G.SetUnitPositionLoc = function(u, l) if l and l ~= stub then G.SetUnitPosition(u, l.x, l.y) end end
G.SetUnitPositionLocFacingBJ = G.SetUnitPositionLoc
G.SetUnitPositionLocFacingLocBJ = G.SetUnitPositionLoc
G.IssuePointOrder = function(u, o, x, y)
    if u and u ~= stub and not u.hero and u.alive and (o == "move" or o == "smart" or o == "patrol" or o == "attack") then
        u.tx, u.ty = x, y
        log("order", u.id, x, y)
    end
end
G.IssuePointOrderLocBJ = function(u, o, l) if l and l ~= stub then G.IssuePointOrder(u, o, l.x, l.y) end end
G.IssuePointOrderLoc = G.IssuePointOrderLocBJ
G.IssueImmediateOrderBJ = function(u, o) if u and u ~= stub then u.tx = nil end end
G.IssueImmediateOrder = G.IssueImmediateOrderBJ
G.SetUnitMoveSpeed = function(u, s) if u and u ~= stub then u.speed = s end end
G.GetUnitX = function(u) return u and u.x or 0.0 end
G.GetUnitY = function(u) return u and u.y or 0.0 end
G.GetUnitLoc = function(u) return u and {x = u.x, y = u.y} or {x = 0.0, y = 0.0} end
G.GetUnitFacing = function(u) return u.facing end
G.GetUnitTypeId = function(u) return u and u.type end
G.GetOwningPlayer = function(u) return u and u.owner end
G.IsUnitType = function(u, k) if k == "hero" then return u ~= nil and u.hero ~= nil end return false end
G.IsUnitAliveBJ = function(u) return u ~= nil and u ~= stub and u.alive end
G.IsUnitDeadBJ = function(u) return not G.IsUnitAliveBJ(u) end
G.ShowUnitHide = function(u) if u and u ~= stub then u.hidden = true end end
G.ShowUnitShow = function(u) if u and u ~= stub then u.hidden = false end end
G.ShowUnit = function(u, on) if u and u ~= stub then u.hidden = not on end end

-- groups -------------------------------------------------------------------------------------------------------------------
G.CreateGroup = function() return {} end
G.GroupAddUnitSimple = function(u, g) if u and g and g ~= stub then for _, v in ipairs(g) do if v == u then return end end g[#g + 1] = u end end
G.GroupAddUnit = function(g, u) G.GroupAddUnitSimple(u, g) end
G.GroupRemoveUnitSimple = function(u, g) if g and g ~= stub then for i = #g, 1, -1 do if g[i] == u then table.remove(g, i) end end end end
G.IsUnitInGroup = function(u, g) if g and g ~= stub then for _, v in ipairs(g) do if v == u then return true end end end return false end
G.CountUnitsInGroup = function(g) if g == nil or g == stub then return 0 end return #g end
G.ForGroupBJ = function(g, f)
    if g == nil or g == stub then return end
    local copy, before = {}, ctx.enum
    for i, u in ipairs(g) do copy[i] = u end
    for _, u in ipairs(copy) do ctx.enum = u; f() end
    ctx.enum = before
end
G.ForGroup = G.ForGroupBJ
local function pick(test, cond)
    local g, before = {}, ctx.filter
    local all = {}
    for _, u in ipairs(W.units) do all[#all + 1] = u end
    for _, u in pairs(W.heroes or {}) do all[#all + 1] = u end
    for _, u in ipairs(all) do
        if u.alive and test(u) then
            ctx.filter = u
            if cond == nil or cond == stub or cond() then g[#g + 1] = u end
        end
    end
    ctx.filter = before
    return g
end
G.GetUnitsInRectAll = function(r) return pick(function(u) return G.RectContainsUnit(r, u) end) end
G.GetUnitsInRectMatching = function(r, c) return pick(function(u) return G.RectContainsUnit(r, u) end, c) end
G.GetUnitsOfTypeIdAll = function(ty) return pick(function(u) return u.type == ty end) end
G.GetUnitsInRangeOfLocMatching = function(d, l, c) return pick(function(u) return (u.x - l.x) ^ 2 + (u.y - l.y) ^ 2 <= d * d end, c) end
G.GetUnitsInRangeOfLocAll = function(d, l) return G.GetUnitsInRangeOfLocMatching(d, l) end
G.GetPlayersAll = function() return stub end
G.ForForce = function(p, f) f() end

-- what the maps ask MEC ------------------------------------------------------------------------------------------------------
G.MEC_core = setmetatable({
    isHero = function(u) return u ~= nil and u ~= stub and u.hero ~= nil end,
    hero2Escaper = function(u)
        return setmetatable({kill = function() if u and u.hero then log("kill", u.hero) end end}, getmetatable(stub))
    end}, {__index = function() return stub end})

-- terrain, end of the game ------------------------------------------------------------------------------------------------
G.SetTerrainType = function(x, y, tile, var, size, shape) log("paint", x, y, tile, size, shape) end
G.SetTerrainTypeBJ = function(l, tile, var, size, shape) log("paint", l.x, l.y, tile, size, shape) end
G.CustomVictoryBJ = function() log("victory") end
G.CustomDefeatBJ = function(p) if ctx.unit and ctx.unit.hero then log("kill", ctx.unit.hero) end end
G.GetBooleanAnd = function(a, b) return a and b end
G.GetBooleanOr = function(a, b) return a or b end
G.IntegerTertiaryOp = function(a, op, b) return 0 end
G.ModuloInteger = function(a, b) return a % b end
G.I2R = function(v) return v end
G.R2I = function(v) return floor(v) end
G.RAbsBJ, G.RMaxBJ, G.RMinBJ, G.IMaxBJ, G.IMinBJ = abs, math.max, math.min, math.max, math.min
G.bj_UNIT_FACING = 270.0
G.bj_PI, G.bj_DEGTORAD, G.bj_RADTODEG = math.pi, math.pi / 180, 180 / math.pi
G.bj_FORCE_PLAYER = stub
G.__jarray = function(d) return setmetatable({}, {__index = function() return d end}) end

-- the clock ---------------------------------------------------------------------------------------------------------------
W.heroes = {}
local function visit(u)                    -- the regions a unit enters and leaves
    local c = W.cells[key(floor(u.x / 32), floor(u.y / 32))]
    local now = {}
    if c then for _, g in ipairs(c) do now[g] = true end end
    local was = u.inside
    u.inside = now
    if c then
        for _, g in ipairs(c) do
            if not was[g] and not g.leave then fire(g.t, {unit = u}) end
        end
    end
    for g in pairs(was) do
        if g.leave and not now[g] then fire(g.t, {unit = u}) end
    end
end
function W.setHero(k, x, y, alive)
    local h = W.heroes[k]
    if not h then
        h = {id = -1 - k, hero = k, type = W.herotype, x = x, y = y, owner = 0, facing = 0.0, alive = true, speed = 0.0, inside = {}}
        W.heroes[k] = h
    end
    h.x, h.y, h.alive = x, y, alive ~= false
end
function W.monster(k, x, y)          -- a monster of MEC appears there: it enters the regions it stands in
    visit({id = -1000 - k, type = "mec_", x = x, y = y, owner = 0, facing = 0.0, alive = true, speed = 0.0, inside = {}})
end
function W.dropHero(k) W.heroes[k] = nil end
function W.advance(dt)
    local now = W.now + dt
    W.now = now
    for i = #W.sleeping, 1, -1 do
        if W.sleeping[i].at <= now then W.ready = W.ready or {}; W.ready[#W.ready + 1] = table.remove(W.sleeping, i) end
    end
    if W.ready then
        local r = W.ready
        W.ready = nil
        table.sort(r, function(a, b) return a.at < b.at end)
        for _, s in ipairs(r) do run(s.co, s.c) end
    end
    local n = #W.timers
    for i = 1, n do
        local tm = W.timers[i]
        if tm and tm.at and tm.at <= now then
            if tm.period then tm.at = tm.at + tm.period else tm.at = nil end
            if tm.t then fire(tm.t, {}) end
            for _, t in ipairs(tm.trigs or {}) do fire(t, {}) end
        end
    end
    local live = {}
    local us = W.units
    for i = 1, #us do
        local u = us[i]
        if u.alive then
            if u.tx and u.speed > 0 then
                local dx, dy = u.tx - u.x, u.ty - u.y
                local d = sqrt(dx * dx + dy * dy)
                local s = u.speed * dt
                if d <= s then u.x, u.y, u.tx = u.tx, u.ty, nil else u.x, u.y = u.x + dx * s / d, u.y + dy * s / d end
                u.facing = math.deg(math.atan(dy, dx))
                visit(u)
            elseif u.x ~= u.lx or u.y ~= u.ly then
                visit(u)
            end
            u.lx, u.ly = u.x, u.y
        end
    end
    for i = 1, #us do if us[i].alive then live[#live + 1] = us[i] end end
    for i = #live + 1, #us do us[i] = nil end
    for i = 1, #live do us[i] = live[i] end
    for _, h in pairs(W.heroes) do if h.alive then visit(h) end end
    for _, r in ipairs(W.inrange) do
        for _, h in pairs(W.heroes) do
            local near = r.u.alive and h.alive and (h.x - r.u.x) ^ 2 + (h.y - r.u.y) ^ 2 <= r.d * r.d
            if near and not r.seen[h.hero] then fire(r.t, {unit = h}) end
            r.seen[h.hero] = near
        end
    end
end
function W.names() for k, v in pairs(G) do if type(k) == "string" and k:sub(1, 7) == "gg_trg_" and type(v) == "table" then v.name = k:sub(8) end end end
setmetatable(G, {__index = function(_, k)
    if k:sub(1, 8) == "gg_unit_" or k:sub(1, 7) == "gg_trg_" or k:sub(1, 4) == "udg_" then return nil end
    return stub
end})
"""


def _functions(text, wanted) -> list:
    """[(name, whole text, body)] of the top-level functions whose name matches `wanted`. The editor does not indent: the `end`
    of an `if` is at the start of its line too, so a function ends at the first `end` where it compiles."""
    from lupa.lua53 import LuaRuntime
    compiles = LuaRuntime(encoding="latin1").eval("function(s) return load(s) ~= nil end")
    out = []
    for m in _HEAD.finditer(text):
        if not wanted.fullmatch(m.group(1)):
            continue
        for e in _END.finditer(text, m.end()):
            whole = text[m.start():e.end()]
            if compiles(whole):
                out.append((m.group(1), whole, text[m.end():e.start()]))
                break
    return out


class MapScript:
    """What is kept of a map's war3map.lua to run its triggers."""

    def __init__(self, lua_source, speeds=None):
        text = lua_source.decode("latin1") if isinstance(lua_source, bytes) else lua_source
        self.speeds = dict(speeds or {})
        found = _functions(text, re.compile(r"(?:Trig|InitTrig)_\w+|InitGlobals|InitCustomTriggers|RunInitializationTriggers"
                                            r"|Create(?:Units|Buildings|Neutral)\w*"))
        named = {}
        for name, _, body in found:
            if "old()" not in body:                      # (MEC wraps some of them in its own: the editor's are wanted)
                named.setdefault(name, body)
        funcs = [whole for name, whole, _ in found if name.startswith(("Trig_", "InitTrig_"))]
        self.source = "\n".join(funcs)
        self.triggers = [m.group(1)[7:] for m in _TRIG_NAME.finditer(self.source)]
        self.bodies = {t: "\n".join(body for name, _, body in found if name.startswith("Trig_%s_" % t)) for t in self.triggers}
        self.inits = ["\n".join(_GLOBAL_LINE.findall(text)), "do\n%s\nend" % named.get("InitGlobals", ""), "\n".join(_RECT_LINE.findall(text))]
        self.inits += ["do\n%s\nend" % body for name, body in named.items() if name.startswith("Create")]
        # the order of the editor: InitCustomTriggers, then the triggers that "run on map initialization"
        self.order = re.findall(r"InitTrig_(\w+)\(\)", named.get("InitCustomTriggers", "")) or self.triggers
        self.at_start = re.findall(r"ConditionalTriggerExecute\(gg_trg_(\w+)\)", named.get("RunInitializationTriggers", ""))

    def __bool__(self):
        return bool(self.triggers)


class ScriptWorld:
    """One game of a map's triggers (see the module)."""

    STEP = 0.03

    def __init__(self, script: MapScript, seed: int = 1):
        from lupa.lua53 import LuaRuntime
        self.lua = lua = LuaRuntime(unpack_returned_tuples=True, encoding="latin1")
        lua.execute(PRELUDE)
        self.w = lua.eval("W")
        self.w.seed = seed * 7919 + 17
        for k, v in script.speeds.items():
            self.w.speeds[k] = float(v)
        lua.execute(script.source)
        self.failed = []
        for part in script.inits:
            self._try(part)
        for t in script.order:
            self._try("InitTrig_%s()" % t)
        self.w.names()
        for t in script.at_start:
            self._try("ConditionalTriggerExecute(gg_trg_%s)" % t)
        self._drain = lua.eval("function() local o = W.out; W.out = {}; local r = {} for i, e in ipairs(o) do r[i] = table.concat({tostring(e[1]), "
                               "tostring(e[2]), tostring(e[3] == nil and '' or e[3]), tostring(e[4] == nil and '' or e[4]), tostring(e[5] == nil and '' or e[5]), "
                               "tostring(e[6] == nil and '' or e[6]), tostring(e[7] == nil and '' or e[7])}, '\\t') end return table.concat(r, '\\n') end")

    def _try(self, code):
        try:
            self.lua.execute(code)
        except Exception as e:                      # (one bad trigger does not lose the others)
            self.failed.append("%s: %s" % (code[:60].replace("\n", " "), str(e)[:160]))

    @property
    def now(self):
        return float(self.w.now)

    @property
    def errors(self):
        return self.failed + [str(v) for v in self.w.errors.values()]

    def hero(self, k, x, y, alive=True):
        self.w.setHero(k, float(x), float(y), bool(alive))

    def monsters(self, places):
        """The monsters of a level appear at these places: that enters regions too (slideme15 level 9: one starts the tiles that come
        and go)."""
        for k, (x, y) in enumerate(places):
            self.w.monster(k, float(x), float(y))

    def hero_at(self, k):
        h = self.w.heroes[k]
        return float(h.x), float(h.y)

    def step(self, dt=None):
        self.w.advance(self.STEP if dt is None else dt)

    def events(self):
        text = self._drain()
        out = []
        if text:
            for line in text.split("\n"):
                f = line.split("\t")
                out.append((float(f[0]), f[1]) + tuple(_value(v) for v in f[2:] if v != ""))
        return out

    def entries(self):
        """[(trigger, (x0, y0, x1, y1))] of the regions that fire a trigger when a unit enters them."""
        return [(str(e.t["name"]), tuple(float(e.r[k]) for k in (1, 2, 3, 4))) for e in self.w.enter.values()]

    def enabled(self, trigger):
        t = self.lua.eval("gg_trg_" + trigger)
        return bool(t is not None and t["on"])

    def units(self):
        """[(id, type, x, y, facing, hidden)] of the living units that are not heroes."""
        return [(int(u.id), str(u.type), float(u.x), float(u.y), float(u.facing), bool(u.hidden)) for u in self.w.units.values()]


def _value(v):
    try:
        f = float(v)
        return int(f) if f == int(f) and "." not in v and "e" not in v else f
    except (ValueError, OverflowError):
        return v


# -- what the triggers do to a level ------------------------------------------------------------------------------------------
PARK = 1e6                   # a hero "nowhere": in no region
PROBE_STEP = 0.05
PROBE_TIME = 24.0            # s a region's effects are followed after a hero entered it
COMBO_TIME = 3.0             # ... after the last of several regions


def painted_vertices(x, y, size, shape, origin, shape_hw):
    """The vertices (j, i) SetTerrainType repaints: the one nearest the point and, for a size n, those within n - 1 of it, a
    square (shape 1) or a disc (shape 0)."""
    ci, cj = int((x - origin[0]) / 128.0 + 0.5), int((y - origin[1]) / 128.0 + 0.5)
    r = max(int(size) - 1, 0)
    h, w = shape_hw
    return [(cj + dj, ci + di) for dj in range(-r, r + 1) for di in range(-r, r + 1)
            if (int(shape) != 0 or di * di + dj * dj <= r * r) and 0 <= cj + dj < h and 0 <= ci + di < w]


class _Prober:
    """Runs a map's triggers over and over, a hero entering one region after another, and reads what comes out."""

    def __init__(self, script, origin, shape_hw):
        self.script, self.origin, self.shape_hw = script, origin, shape_hw
        w = ScriptWorld(script)
        self.at = {}                             # region -> its triggers
        for t, r in w.entries():
            if t not in self.at.setdefault(r, []):
                self.at[r].append(t)
        self.on = {t: w.enabled(t) for ts in self.at.values() for t in ts}
        self.enabled = w.enabled
        self.lua = w.lua

    def rect_of(self, name):
        """The region gg_rct_<name>, or None."""
        r = self.lua.eval("gg_rct_" + name)
        try:
            return [float(r[k]) for k in (1, 2, 3, 4)]
        except (TypeError, ValueError, KeyError):
            return None

    def run(self, steps, force=(), after=PROBE_TIME, stay=False):
        """A game where a hero enters the regions `steps` one after the other (it stays in the last one if `stay`): (effects,
        time the last one was entered). Effects: [(time, kind, subject, value)]: ("tile", (j, i), tile), ("on", trigger, bool),
        ("teleport", None, (x, y)), ("kill", None, None)."""
        w = ScriptWorld(self.script)
        w.hero(0, PARK, PARK)
        w.step(PROBE_STEP)
        for t in force:
            w.lua.eval("gg_trg_" + t)["on"] = True
        w.events()
        last = w.now
        for k, r in enumerate(steps):
            w.hero(0, 0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3]))
            w.step(PROBE_STEP)
            last = w.now
            if not (stay and k == len(steps) - 1):
                w.hero(0, PARK, PARK)
                w.step(PROBE_STEP)
        for _ in range(int(after / PROBE_STEP)):
            w.step(PROBE_STEP)
        out = []
        for e in w.events():
            if e[1] == "paint":
                out += [(e[0], "tile", v, str(e[4])) for v in painted_vertices(e[2], e[3], e[5], e[6], self.origin, self.shape_hw)]
            elif e[1] in ("enable", "disable"):
                out.append((e[0], "on", str(e[2]), e[1] == "enable"))
            elif e[1] == "teleport":
                out.append((e[0], "teleport", None, (e[3], e[4])))
            elif e[1] == "kill":
                out.append((e[0], "kill", None, None))
        return out, last


def _timer(changes):
    """{value: seconds it lasts} of something that takes two values in turn by itself ([(time, value)]), or None."""
    runs = [c for k, c in enumerate(changes) if k == 0 or c[1] != changes[k - 1][1]]
    if len(runs) < 4 or len({v for _, v in runs}) != 2:
        return None
    last = {}
    for (t, v), (t2, _) in zip(runs, runs[1:]):
        if v in last and abs(last[v] - (t2 - t)) > 0.3:
            return None
        last[v] = t2 - t
    return {v: round(s, 2) for v, s in last.items()}


def _near(vertices, reach=3) -> list:
    """The vertices in groups no two of which are within `reach` of each other (one region's tiles may lie in several levels)."""
    left, out = {tuple(v) for v in vertices}, []
    while left:
        part, todo = [], [left.pop()]
        while todo:
            j, i = todo.pop()
            part.append([j, i])
            for q in [q for q in left if abs(q[0] - j) <= reach and abs(q[1] - i) <= reach]:
                left.discard(q)
                todo.append(q)
        out.append(part)
    return out


def map_model(lua_source, origin, shape_hw) -> dict:
    """What the map's own triggers do to its heroes and to its ground, worked out by running them (JSON-able):
      "teleports": [{"trigger", "rect", "on", "to": [x, y], "delay", "deadly" (it kills just after)}]
      "kills": [{"trigger", "rect", "on" (at the start of the game), "keys", "every"}]
      "paints": [{"vertices": [[j, i], ...], "states": {tile: {"keys", "delay", "back"}}, "every"}]
    keys: [[[region, trigger], ...], ...]: a hero (or several) that enters all the regions of ONE of the lists switches the kill
    off, or paints that tile; the trigger named (or None) switches itself off once its region has been entered.
    back: s after which it is undone, or None. every: {value: s it lasts} for what comes and goes on a timer, or None.
    {} for a map without triggers of its own. ImportError when lupa (the Lua runtime) is not installed."""
    script = MapScript(lua_source)
    if not script:
        return {}
    p = _Prober(script, origin, shape_hw)
    teleports, kills, tiles = [], {}, {}

    def key_trigger(r, effects):
        own = [e[2] for e in effects if e[1] == "on" and not e[3] and e[2] in p.at[r]]
        return own[0] if own else None

    # each region alone: what it does to the hero (its triggers forced on: some are switched on by another region) ...
    counters = []
    for r, trigs in p.at.items():
        for t in trigs:
            eff, t0 = p.run([r], force=(t,), stay=True)
            first = next((e for e in eff if e[1] in ("teleport", "kill")), None)
            if first is not None and first[1] == "teleport":
                deadly = any(e[1] == "kill" for e in eff)
                got = {"trigger": t, "rect": list(r), "on": p.on[t], "to": list(first[3]), "delay": round(max(first[0] - t0, 0.0), 2),
                       "deadly": deadly}
                if not any(g["rect"] == got["rect"] and g["to"] == got["to"] for g in teleports):
                    teleports.append(got)
            elif first is not None and first[0] - t0 < 0.5:
                alone, _ = p.run([], force=(t,), after=1.0)
                if not any(e[1] == "kill" for e in alone):
                    kills[(t, r)] = {"trigger": t, "rect": list(r), "on": p.on[t], "keys": [], "every": None}
            if first is None and any(e[1] == "on" and not e[3] and e[2] == t for e in eff) and r not in counters:
                counters.append(r)
    # (zones read by a timer: every so often, the heroes standing in a region die)
    for name, body in script.bodies.items():
        for r in {tuple(p.rect_of(k)) for k in re.findall(r"GetUnitsInRect\w+\(gg_rct_(\w+)", body) if p.rect_of(k)}:
            eff, t0 = p.run([r], force=(name,), after=1.0, stay=True)
            if any(e[1] == "kill" for e in eff):
                kills[(name, r)] = {"trigger": name, "rect": list(r), "on": p.on.setdefault(name, p.enabled(name)), "keys": [], "every": None}
    killers = {t for t, _ in kills}

    # ... and to the ground and to the triggers that kill, in the game as it starts
    def visible(effects):
        return [e for e in effects if e[1] == "tile" or (e[1] == "on" and e[2] in killers)]

    idle = visible(p.run([], after=2 * PROBE_TIME)[0])
    seen = {(round(e[0], 1),) + e[1:] for e in idle}
    every = {}                                       # subject -> {value: seconds}

    def timers(effects):
        by = {}
        for e in effects:
            by.setdefault((e[1], e[2]), []).append((e[0], e[3]))
        out = set()
        for subject, changes in by.items():
            got = _timer(changes)
            if got:
                every.setdefault(subject, got)
                out.add(subject)
        return out

    def note(effects, key, t0):
        """The lasting effects of the regions `key` ([[region, trigger], ...])."""
        by = {}
        for e in effects:
            by.setdefault((e[1], e[2]), []).append((e[0], e[3]))
        for (kind, subject), changes in by.items():
            for k, (t, v) in enumerate(changes):
                later = [c[0] - t for c in changes[k + 1:] if c[1] != v]
                back = round(later[0], 1) if later else None
                if back is not None and back < 1.0:
                    continue                         # (a step on the way to something else)
                if kind == "on":
                    if not v:
                        for (t_, r_), g in kills.items():
                            if t_ == subject and key not in g["keys"]:
                                g["keys"].append(key)
                                g["back"] = back
                else:
                    s = tiles.setdefault(subject, {}).setdefault(v, {"keys": [], "delay": round(max(t - t0, 0.0), 1), "back": back})
                    if key not in s["keys"]:
                        s["keys"].append(key)

    timers(idle)
    alone, enablers = {}, []
    for r in p.at:
        eff, t0 = p.run([r])
        vis = [e for e in visible(eff) if (round(e[0], 1),) + e[1:] not in seen]
        on_timer = timers(vis)
        alone[r] = vis
        note([e for e in vis if (e[1], e[2]) not in on_timer], [[list(r), key_trigger(r, eff)]], t0)
        if any(e[1] == "on" and e[3] and e[2] not in p.at[r] and e[2] in p.on for e in eff):
            enablers.append(r)

    # several regions together (circles that count: the last one opens the way), after each region that switches others on
    known = {(e[1], e[2], e[3]) for v in alone.values() for e in v} | {e[1:] for e in idle}
    for first in [None] + enablers:
        head = [first] if first is not None else []
        body = [r for r in counters if r != first]
        if len(body) < 2:
            continue

        def new(steps):
            eff, t0 = p.run(head + steps, after=COMBO_TIME)
            before = {(e[1], e[2], e[3]) for e in alone.get(first, [])}
            return [e for e in visible(eff) if (e[1], e[2], e[3]) not in before], t0, eff

        got, _, _ = new(body)
        fresh = {(e[1], e[2], e[3]) for e in got}
        single = {(e[1], e[2], e[3]) for r in body for e in alone[r]}
        for what in sorted(fresh - single, key=str):
            if what in known and what[0] == "on":
                continue
            need = list(body)
            for r in body:
                less = [q for q in need if q != r]
                if any((e[1], e[2], e[3]) == what for e in new(less)[0]):
                    need = less
            eff, t0, whole = new(need)
            key = [[list(r), next((e[2] for e in whole if e[1] == "on" and not e[3] and e[2] in p.at[r]), None)] for r in need]
            note([e for e in eff if (e[1], e[2], e[3]) == what], key, t0)

    def shortest(ks):                                # (a list that holds another one is of no use)
        sets = [{(tuple(r), t) for r, t in k} for k in ks]
        rects = [{r for r, _ in s_} for s_ in sets]
        return [k for i, k in enumerate(ks) if not any(rects[j] < rects[i] or (rects[j] == rects[i] and j < i) for j in range(len(ks)))]

    for (t, r), g in kills.items():
        g["keys"] = shortest(g["keys"])
        got = every.get(("on", t))
        g["every"] = [got[True], got[False]] if got else None
    # the vertices that always change together
    groups = {}
    for subject in set(tiles) | {s for k, s in every if k == "tile"}:
        body = {"states": tiles.get(subject, {}), "every": every.get(("tile", subject))}
        groups.setdefault(repr(sorted(body["states"].items())) + repr(body["every"]), [body, []])[1].append(list(subject))
    paints = []
    for body, vs in groups.values():
        for s in body["states"].values():
            s["keys"] = shortest(s["keys"])
        for part in _near(vs):
            paints.append(dict(body, vertices=sorted(part)))
    return {"teleports": teleports, "kills": list(kills.values()), "paints": sorted(paints, key=lambda g: g["vertices"])}
