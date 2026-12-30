"""Simulator of the "Slide" game, after the map's script (one hero, the patrols, the terrain).

Action: one direction of `n_directions` (like a right click far from the hero in that direction).
On ice the hero turns towards that angle with its inertia; on grass it walks in that
direction. Between two decisions, the game advances `decision_ticks` slide steps (7.5 ms).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .level import Level
from .mapdata import KIND_SLIDE
from .monsters import PatrolSet
from .physics import (CHECK_PERIOD, KEEP_ON_ANGLE, SLIDE_PERIOD, SWITCH_HALF_TURN, SWITCH_HOLD, angles_diff, bounded_turn,
                      max_turn_per_period, turn_one_period)
from .relief import CONTACT_HEIGHT, gravity_pair

PAD_REPEAT = 1.0                # s (fast_planner.PAD_REPEAT)
from .slides import ALIGNED_TOLERANCE
from .terrain import CODE_KILL


@dataclass
class EnvConfig:
    n_directions: int = 16
    decision_ticks: int = 12            # 12 x 7,5 ms = 0,09 s entre deux decisions
    max_episode_time: float = 90.0      # secondes de jeu
    random_start_prob: float = 0.5      # share of the episodes starting in the middle of the level
    domain_randomization: bool = True
    monster_jitter: int = 16            # init_randomMobs : extremites a +-16 unites
    monster_speed_range: tuple = (0.97, 1.03)
    monster_pause_range: tuple = (0.07, 0.16)  # U-turn at the ends, measured in the game (median 0.12 s)
    n_rays: int = 32
    ray_length: float = 1200.0
    ray_step: float = 16.0
    n_monsters_obs: int = 12
    monster_obs_radius: float = 1200.0
    reward_progress_per_1000: float = 1.0
    reward_death: float = -3.0
    reward_win: float = 10.0
    reward_time: float = -0.005
    stall_time: float = 6.0             # no new record of progress for this long: failure
    walk_start_delay: float = 0.0       # a standing hero starts walking only after this delay (measured: ~0.1 s)
    walk_start_jitter: float = 0.0      # +- at random around it (measured in game: 0.04 to 0.2 s)
    # > 0: the delay of every walking order is walk_start_delay + max(0, |order - facing| - walk_turn_free) / walk_turn_rate,
    # standing or walking (-probe walk in the game, 2026-11-16: 1050 deg/s, 10 deg, rms error 0.012 s on 50 trials)
    walk_turn_rate: float = 0.0
    walk_turn_free: float = 0.0
    extra: dict = field(default_factory=dict)


MONSTER_FEATURES = 15
NEAR_SCALE = 300.0      # "fine" scale for what is near
CPA_HORIZON = 3.0       # secondes : horizon du point de rapprochement maximal


class SlideEnv:
    """(Formerly a Gymnasium environment: the library is no longer needed, only reset / order / advance
    serve the companion, the bench and the tests.)"""

    def __init__(self, level: Level, config: EnvConfig | None = None):
        self.np_random = np.random.default_rng()
        self.level = level
        self.cfg = config or EnvConfig()
        self.patrols = PatrolSet(level.mon_a, level.mon_b, level.mon_speed, level.mon_reach + level.hero_radius)
        c = self.cfg
        self.obs_dim = 8 + c.n_rays + c.n_monsters_obs * MONSTER_FEATURES
        ray_angles = np.arange(c.n_rays) * (2 * math.pi / c.n_rays)
        self._ray_d = np.arange(c.ray_step, c.ray_length + 1e-6, c.ray_step)
        # Raster "kills / does not kill" surrounded by a deadly margin: the rays read it without bounds checks.
        res = level.raster_res
        self._pad = int(math.ceil(c.ray_length / res)) + 2
        kill = np.pad(level.codes == CODE_KILL, self._pad, constant_values=True)
        self._kill_w = kill.shape[1]
        self._kill_flat = kill.ravel()
        oi = np.rint(np.cos(ray_angles)[:, None] * self._ray_d[None, :] / res).astype(np.int64)
        oj = np.rint(np.sin(ray_angles)[:, None] * self._ray_d[None, :] / res).astype(np.int64)
        self._ray_offsets = oj * self._kill_w + oi
        self.last_target = None
        self.relief = getattr(level, "relief", None)     # None : sol plat, jamais de vol
        self.fly = self.speed_z = self.last_z = self.old_dz = 0.0
        self.zpair = 0
        self.walk_wait = 0.0
        self.walk_turn_t = 1.0          # s since the walking order in force (ramp of the facing's turn)
        # revival in co-op (MEC: absoluteSlideSpeed(0) for 1.4 s): in place, it can turn
        self.freeze = 0.0
        self.pend = (0.0, 0.0, 0.0)     # region of the script that teleports, entered: (s left, x, y)
        self.pcool = 0.0                # portals: no portal takes the hero again before this ends (s)
        self.switch_until = -math.inf   # backward ice: half-turn-back orders ignored until then (SWITCH_HOLD)
        self.invul = 0.0                # ... and safe from the monsters for 2 s (freeze + 0.6 s)
        self.ss = -1                    # lane (static slide) carrying the hero, -1: none (slides.py)
        self.ss_align = False           # lane with a free angle: the hero aligns first
        self.ss_in = frozenset()        # entries of lanes the hero was in at the last slide step (taken on entering one)
        # straight-line monsters of the simulated world (spawners, bench): rows x0, y0, vx, vy, t0, t1, reach
        self.hazards = None

    # ------------------------------------------------------------------ episode
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)      # (the generator Gymnasium made from a seed)
        rng = self.np_random
        c, lv = self.cfg, self.level
        if c.domain_randomization:
            self.patrols.randomize(rng, c.monster_jitter, c.monster_speed_range, c.monster_pause_range)
        else:
            self.patrols.randomize(rng, 0, (1.0, 1.0), (0.12, 0.12))
        # The monsters have been going for a long time: random phase, in an "absolute" game time.
        self.t = float(rng.uniform(0.0, 1000.0))
        self.t0 = self.t
        # portal ends carried by a patrolling monster (portals.PortalMovers): somewhere on their round trip
        pmv = getattr(lv, "portal_movers", None)
        self.portal_phase = {r[7]: float(rng.uniform(0.0, 1000.0)) for r in pmv.rows} if pmv is not None else {}
        self.next_check = self.t + CHECK_PERIOD
        self.sliding = False
        self.remaining = 0.0
        self.turn_rate = 0.0
        self.walk_angle = None
        self.keep_on = False
        self.slide_move = 0.0
        self.max_turn = 0.0
        self.inertia = 1.0
        self.walk_speed = 522.0
        self.dead = None
        self.won = False
        self.last_target = None
        self.freeze = self.invul = 0.0
        self.pcool = 0.0
        self.pend = (0.0, 0.0, 0.0)
        self.switch_until = -math.inf
        self.pad_free = None
        self.ss, self.ss_align = -1, False
        self.ss_in = frozenset()

        random_start = options.get("random_start") if options else None
        if random_start is None:
            random_start = rng.random() < c.random_start_prob and len(lv.start_samples) > 0
        self.full_start = not random_start
        for _ in range(20):
            if random_start:
                x, y, a = lv.start_samples[rng.integers(len(lv.start_samples))]
                self.x, self.y = float(x), float(y)
                self.facing = float(a + rng.normal(0.0, 15.0))
            else:
                r = lv.start_rect
                self.x = float(rng.uniform(r[0], r[2]))
                self.y = float(rng.uniform(r[1], r[3]))
                self.facing = float(rng.uniform(0.0, 360.0))
            if not self._monster_within(self.x, self.y, 250.0):
                break
            self.patrols.phase = rng.uniform(0.0, 1.0, size=self.patrols.n) * self.patrols.cycle
        self.check_x, self.check_y = self.x, self.y
        self.fly = self.speed_z = self.old_dz = 0.0
        self.zpair = 0
        self.last_z = self.relief.at(self.x, self.y) if self.relief is not None else 0.0
        self._apply_terrain(lv.code_at(self.x, self.y))
        self.start_dist = lv.distance_to_end(self.x, self.y)
        self.prev_dist = self.start_dist
        self.best_dist = self.start_dist
        self.last_record_t = self.t
        return self._observation(), self._info()

    def _monster_within(self, x, y, radius):
        idx = self.patrols.near(x, y, radius)
        if len(idx) == 0:
            return False
        pos = self.patrols.positions(self.t, idx)
        return bool(np.any(np.hypot(pos[:, 0] - x, pos[:, 1] - y) < radius))

    # ------------------------------------------------------------------ dynamique
    def order(self, angle: float):
        """One click: the hero aims at `angle` (degrees)."""
        self.keep_on = angle >= 0.0
        if angle < 0.0:                 # STOP: a walking hero stops; nothing stops a sliding one
            if not self.sliding:
                self.walk_angle = None
            return
        self.last_target = angle
        if self.sliding:
            if self.ss >= 0:                      # in a lane: clicks ignored, unless the lane has a free angle
                sl = self.level.slides
                if sl.cta[self.ss] <= 0.0 or self.ss_align:
                    return
                rel = angles_diff(angle, float(sl.ang[self.ss]))
                if abs(rel) > sl.cta[self.ss]:
                    angle = float(sl.ang[self.ss]) + math.copysign(float(sl.cta[self.ss]), rel)
            if self.max_turn > 0:
                rem = angles_diff(angle, self.facing)
                if self.t < self.switch_until and abs(rem) >= SWITCH_HALF_TURN:
                    return                        # (just turned by backward ice: the half turn back is ignored)
                rem = bounded_turn(rem)           # (the pilot never sends a half turn: physics.MAX_ORDER_TURN)
                self.remaining = 0.0 if abs(rem) < 0.01 else rem
        else:
            c = self.cfg
            if c.walk_turn_rate > 0:
                ref = self.facing if self.walk_angle is None else self.walk_angle
                turn = abs(angles_diff(angle, ref))
                if self.walk_angle is None or turn > 0.5:
                    self.walk_turn_t = 0.0
                    self.walk_wait = c.walk_start_delay + max(turn - c.walk_turn_free, 0.0) / c.walk_turn_rate
                    if c.walk_start_jitter > 0:
                        self.walk_wait = max(0.0, self.walk_wait + float(self.np_random.uniform(-1, 1)) * c.walk_start_jitter)
            elif self.walk_angle is None:
                self.walk_wait = self.cfg.walk_start_delay      # hero stopped: starting delay
                if self.cfg.walk_start_jitter > 0:
                    self.walk_wait += float(self.np_random.uniform(-1, 1)) * self.cfg.walk_start_jitter
            self.walk_angle = angle

    def advance(self, ticks: int):
        """Advances the game by `ticks` slide steps (stops at a death or at the finish)."""
        margin = ticks * SLIDE_PERIOD * 600.0 + 60.0
        self._near = self.patrols.near(self.x, self.y, margin)
        relief = self.relief
        slides = getattr(self.level, "slides", None)
        for _ in range(ticks):
            self.t += SLIDE_PERIOD
            if self.invul > 0.0:
                self.invul -= SLIDE_PERIOD
            if self.pcool > 0.0:
                self.pcool -= SLIDE_PERIOD
            if self.pend[0] > 0.0:                    # (a region of the map's script that teleports was entered)
                left = self.pend[0] - SLIDE_PERIOD
                if left <= 0.0:
                    self.x, self.y = self.check_x, self.check_y = self.pend[1], self.pend[2]
                    left = 0.0
                self.pend = (left, self.pend[1], self.pend[2])
            if self.sliding:
                z_now = relief.at(self.x, self.y) if relief is not None else 0.0   # ground before the step
                step = None
                locked = self.ss >= 0 and slides is not None and slides.cta[self.ss] <= 0.0
                if not locked and (self.fly < 1.0 or (relief is not None and relief.turn_in_air)):
                    step = turn_one_period(self.remaining, self.max_turn, self.turn_rate, self.inertia)
                if step is not None:
                    self.turn_rate = step
                    self.remaining -= step
                    if abs(self.remaining) < 0.01:
                        self.remaining = 0.0
                    self.facing = (self.facing + step) % 360.0
                a = math.radians(self.facing)
                if self.freeze > 0.0:
                    self.freeze -= SLIDE_PERIOD
                else:
                    self.x += self.slide_move * math.cos(a)
                    self.y += self.slide_move * math.sin(a)
                if slides is not None and self._lane_step(slides):
                    return
                if relief is not None:
                    self.zpair += 1
                    if self.zpair >= 2:
                        self.zpair = 0
                        self.fly, self.speed_z, self.last_z, self.old_dz = gravity_pair(
                            z_now, self.fly, self.speed_z, self.last_z, self.old_dz, relief.g)
            elif self.walk_angle is not None and self.walk_wait > 0.0:
                self._turn_walking()
                self.walk_wait -= SLIDE_PERIOD
            elif self.walk_angle is not None:
                self._turn_walking()
                a = math.radians(self.walk_angle)
                d = self.walk_speed * SLIDE_PERIOD
                self.x += d * math.cos(a)
                self.y += d * math.sin(a)
                if slides is not None:
                    # (walking into an entry: the lane refuses a hero that does not slide (StaticSlide.takeHero), and does
                    # not take it later when it starts sliding there: no new "enter" event)
                    self.ss_in = slides.entries_at(self.x, self.y)
            while self.t >= self.next_check:
                self.next_check += CHECK_PERIOD
                self._check()
                if self.dead or self.won:
                    return

    def _turn_walking(self):
        """One period of the facing of a walking hero: at once on the order (older model), or turning towards it as the game
        does (walk_turn_rate > 0; fast_planner.WALK_FACE_*: the hero goes along the order, its facing lags, and the ice it
        reaches meanwhile takes it the way it faces)."""
        if self.cfg.walk_turn_rate <= 0:
            self.facing = self.walk_angle
            return
        from .fast_planner import WALK_FACE_K, WALK_FACE_RAMP, WALK_FACE_RATE
        dr = angles_diff(self.walk_angle, self.facing)
        tr = min(WALK_FACE_RATE * min(1.0, self.walk_turn_t / WALK_FACE_RAMP), WALK_FACE_K * abs(dr)) * SLIDE_PERIOD
        self.walk_turn_t += SLIDE_PERIOD
        if abs(dr) <= tr or abs(dr) < 0.3:
            self.facing = self.walk_angle
        else:
            self.facing = (self.facing + math.copysign(tr, dr)) % 360.0

    def _lane_step(self, sl) -> bool:
        """Lanes (StaticSlide.ts) after a slide step: the hero is taken entering the entry, aligned, dies leaving
        by the side, is released at the exit. True if the hero died."""
        inside = sl.entries_at(self.x, self.y)
        entered, self.ss_in = inside - self.ss_in, inside
        if self.ss < 0:
            k = min(entered) if entered else -1
            if k >= 0:
                self.ss = k
                self.slide_move = float(sl.mv[k])
                if sl.cta[k] > 0.0:
                    self.remaining = angles_diff(float(sl.ang[k]), self.facing)
                    self.ss_align = True
                else:
                    self.remaining, self.turn_rate = 0.0, 0.0
                    self.facing = float(sl.ang[k])
                    self.ss_align = False
            return False
        if self.ss_align and (self.remaining == 0.0 or abs(angles_diff(float(sl.ang[self.ss]), self.facing)) <= ALIGNED_TOLERANCE):
            self.ss_align = False
        if not sl.in_box(self.ss, self.x, self.y):
            self.dead = "static slide"            # left the lane by its side
            return True
        if sl.in_exit(self.ss, self.x, self.y):
            self.ss, self.ss_align = -1, False     # the ground is read again at the next check
        return False

    def _apply_terrain(self, code: int):
        lv = self.level
        if code == CODE_KILL:
            self.dead = "terrain"
            return
        if lv.code_kind[code] == KIND_SLIDE:
            # MEC (SlideTerrainCheck, escaper.reverse): a hero that comes onto ice sliding backwards (slideSpeed < 0), or
            # leaves it, is turned half a turn at once, its order too: it goes on the same way, facing the other one
            was_rev = self.sliding and self.slide_move < 0.0
            self.slide_move = float(lv.code_slide_move[code])
            # a speed / rotation forced on this hero by a command of MEC (-se, -ss: line SE), on every ice whatever its own
            spd = getattr(self, "speed_cmd", None)
            if spd is not None:
                self.slide_move = math.copysign(spd * SLIDE_PERIOD, self.slide_move if self.slide_move != 0.0 else 1.0)
            if was_rev != (self.slide_move < 0.0):
                self.facing = (self.facing + 180.0) % 360.0
                self.switch_until = self.t + SWITCH_HOLD
            rot = getattr(self, "rotation_cmd", None)
            self.max_turn = float(lv.code_max_turn[code]) if rot is None else max_turn_per_period(rot)
            self.inertia = float(lv.code_inertia[code])
            if not self.sliding:
                # enableSlide(true); the turn towards the walking order is already done (it was walking towards it)
                self.sliding = True
                self.remaining = 0.0
                self.turn_rate = 0.0
                if self.relief is not None:
                    self.last_z = self.relief.at(self.x, self.y) + self.fly
        else:
            if self.sliding:
                if self.slide_move < 0.0:     # (WalkTerrainCheck: off backward ice, half a turn back)
                    self.facing = (self.facing + 180.0) % 360.0
                # enableSlide(false): the hero stops; the game script gives it its last order again at once, unless that was STOP
                # or asks for a sharp turn (as MEC does for a player's last click: AutoContinueAfterSliding)
                rem, back = self.remaining, self.slide_move < 0.0
                self.sliding = False
                self.remaining = 0.0
                self.turn_rate = 0.0
                self.walk_angle = None
                if self.keep_on and not back and abs(rem) <= KEEP_ON_ANGLE:
                    self.order((self.facing + rem) % 360.0)
            self.walk_speed = float(lv.code_walk_speed[code])

    lava_lit = math.inf         # when the lava of the level was lit (lava.py), in the time of the env

    def _in_lava(self):
        f = getattr(self.level, "lava", None)
        return f is not None and self.lava_lit < self.t and f.code_burns(self.level.lava_origin, self.x, self.y, self.t - self.lava_lit)

    def _check(self):
        lv = self.level
        if self.fly < 1.0 and self.ss < 0:    # in the air or in a lane: no check of the ground
            self._apply_terrain(CODE_KILL if self._in_lava() else lv.code_at(self.x, self.y))
        if self.dead:
            return
        # jump pads (portals.jump_pads): touched, the hero is given oldDiffZ = the pad's strength; the next update of the flight
        # (gravity_pair, every 2 slide steps) makes it take off (MEC: escaper.setOldDiffZ(jumpPad))
        pads = getattr(lv, "jump_pads", None)
        track = getattr(self, "pad_track", None)
        if track is not None and pads is not None and len(pads):
            moving = track([self.t])            # (pads of a turning ring: where they are now, fast_planner._pad_rows)
            if moving:
                pads = pads.copy()
                for k, xy in moving.items():
                    pads[k, 0], pads[k, 1] = xy[0, 0], xy[0, 1]
        if pads is not None and len(pads) and self.fly < CONTACT_HEIGHT:
            fx, fy = self.check_x, self.check_y
            sx, sy = self.x - fx, self.y - fy
            l2 = sx * sx + sy * sy
            r = np.clip(((pads[:, 0] - fx) * sx + (pads[:, 1] - fy) * sy) / l2, 0.0, 1.0) if l2 > 0 else 0.0
            qx, qy = fx + r * sx - pads[:, 0], fy + r * sy - pads[:, 1]
            hit = qx * qx + qy * qy <= pads[:, 2] * pads[:, 2]
            free = getattr(self, "pad_free", None)
            if free is None or len(free) != len(pads):
                free = self.pad_free = np.full(len(pads), -1e18)
            hit &= self.t >= free                  # (MEC: a contact with the same monster again only 1 s later)
            if hit.any():
                free[hit] = self.t + PAD_REPEAT
                self.old_dz = max(self.old_dz, float(pads[hit, 3].max()))
        # ContactCheck: distance of the monsters to the segment covered since the last check (in the air, a
        # monster touches only within 100 of height)
        # (a flying monster, level.mon_z, touches only within 100 of its own height: Troll Slide's batriders)
        mz = getattr(lv, "mon_z", None)
        near = self._near
        if len(near) and mz is not None and len(mz) == len(self.patrols.reach):
            near = near[np.abs(self.fly - mz[near]) < CONTACT_HEIGHT]
        elif self.fly >= CONTACT_HEIGHT:
            near = near[:0]
        if len(near) and self.invul <= 0.0:
            pos = self.patrols.positions(self.t, near)
            fx, fy, tx, ty = self.check_x, self.check_y, self.x, self.y
            sx, sy = tx - fx, ty - fy
            l2 = sx * sx + sy * sy
            if l2 > 0:
                r = np.clip(((pos[:, 0] - fx) * sx + (pos[:, 1] - fy) * sy) / l2, 0.0, 1.0)
            else:
                r = 0.0
            cx = fx + r * sx - pos[:, 0]
            cy = fy + r * sy - pos[:, 1]
            reach = self.patrols.reach[near]
            if np.any(cx * cx + cy * cy <= reach * reach):
                self.dead = "monster"
                return
        hz = self.hazards
        if hz is not None and len(hz) and self.fly < CONTACT_HEIGHT and self.invul <= 0.0:
            on = (hz[:, 4] <= self.t) & (hz[:, 5] >= self.t)
            if on.any():
                h = hz[on]
                px = h[:, 0] + h[:, 2] * (self.t - h[:, 4])
                py = h[:, 1] + h[:, 3] * (self.t - h[:, 4])
                fx, fy = self.check_x, self.check_y
                sx, sy = self.x - fx, self.y - fy
                l2 = sx * sx + sy * sy
                r = np.clip(((px - fx) * sx + (py - fy) * sy) / l2, 0.0, 1.0) if l2 > 0 else 0.0
                qx, qy = fx + r * sx - px, fy + r * sy - py
                if np.any(qx * qx + qy * qy <= h[:, 6] * h[:, 6]):
                    self.dead = "monster"
                    return
        if lv.in_end(self.x, self.y):
            self.won = True
            return
        if getattr(self, "switch_sim", False) and (getattr(lv, "switches", None) or getattr(lv, "levers", None)):
            self._switch_step()
        # portals (portals.portal_table): an end touched carries the hero to the other one, frozen, then 0.5 s of cooldown
        pt = getattr(lv, "portal_table", None)
        if pt is not None and len(pt) and self.fly < CONTACT_HEIGHT:
            fx, fy = self.check_x, self.check_y
            sx, sy = self.x - fx, self.y - fy
            l2 = sx * sx + sy * sy
            # the blocks of a switch that is on: sw_portals_off (switch_sim, the bench's own world) and portals_off (the
            # pilot: switches.off_blocks from the game). The pilot's world read only the first: its prediction of the
            # commands in flight still teleported the hero through the open troll row of Penguin Slide level 11 back to
            # the start, so every plan started there, frozen, and none went south (2026-11-26)
            poff = getattr(self, "sw_portals_off", None) or {}
            if getattr(self, "portals_off", None):
                poff = {**self.portals_off, **poff}
            pmv = getattr(lv, "portal_movers", None)
            moving = {}
            if pmv is not None and len(pmv) and getattr(self, "portal_phase", None):
                for row in pmv.rows:
                    ph = self.portal_phase.get(row[7])
                    if ph is not None:
                        moving[(row[0], row[1])] = pmv.position(row, self.t, ph)
            c_q, c_t = getattr(self, "_contact", (-1, -math.inf))
            lag = float(getattr(self, "portal_lag", 0.0) or 0.0)     # (fast_planner: the player's hero, later teleports)
            for q, (ax, ay, bx, by, one, r, frz) in enumerate(pt):
                r = max(r - lag, 1.0)
                if poff.get(q, -math.inf) > self.t:
                    continue                      # a block of a switch that is on: no contact
                if q == c_q and self.t - c_t < 1.0:
                    continue                      # (MEC ContactCheck: a contact is acted on again only 1 s later)
                if moving:
                    ax, ay = moving.get((q, 0), (ax, ay))
                    bx, by = moving.get((q, 1), (bx, by))
                for ex, ey, tx, ty in ((ax, ay, bx, by), (bx, by, ax, ay))[:1 if one > 0.5 else 2]:
                    rr = min(max(((ex - fx) * sx + (ey - fy) * sy) / l2, 0.0), 1.0) if l2 > 0 else 0.0
                    if (fx + rr * sx - ex) ** 2 + (fy + rr * sy - ey) ** 2 <= r * r:
                        if frz < 0.0:             # (a region of the script, fast_planner._simulate_py: pend_t)
                            if self.pend[0] <= 0.0:
                                self.pend = (-float(frz), float(tx), float(ty))
                            break
                        if self.pcool > 0.0:      # touched during the cooldown: spent (taken 1 s later at best)
                            self._contact = (q, self.t)
                            break
                        self._contact = (-1, -math.inf)       # (a teleport clears the memory of the contacts)
                        self.x, self.y = float(tx), float(ty)
                        self.freeze = max(self.freeze, float(frz))
                        self.pcool = float(frz) + 0.5
                        self.teleports = getattr(self, "teleports", 0) + 1
                        self.check_x, self.check_y = self.x, self.y
                        return
        self.check_x, self.check_y = self.x, self.y

    def _switch_step(self):
        """Switches (clearMobs, switches.py) in the simulated world (switch_sim, the bench): the hero touching a trigger
        switches its blocks off for its duration (for good if 0); a block monster leaves the patrols until then, a block
        portal takes nobody. Not in the pilot's own world: there the game says where the monsters are."""
        lv = self.level
        p = self.patrols
        saved = self.__dict__.setdefault("_sw_saved", {})
        until = self.__dict__.setdefault("_sw_until", {})
        poff = self.__dict__.setdefault("sw_portals_off", {})
        for tx, ty, r, idx, rows, dur in lv.switches:
            if math.hypot(self.x - tx, self.y - ty) <= r:
                t_end = math.inf if dur <= 0.0 else self.t + dur
                for k in idx:
                    until[int(k)] = t_end
                for q in rows:
                    poff[int(q)] = t_end
        # levers (Alpha Slide): the first touch of each takes away, for good, the obstacle nearest to the hero still there
        used = self.__dict__.setdefault("_lv_used", set())
        for j, (tx, ty, r, idx, _) in enumerate(getattr(lv, "levers", None) or []):
            if j not in used and math.hypot(self.x - tx, self.y - ty) <= r:
                used.add(j)
                left = [int(k) for k in idx if int(k) not in until]
                if left:
                    k = min(left, key=lambda k: math.hypot(lv.mon_a[k, 0] - self.x, lv.mon_a[k, 1] - self.y))
                    until[k] = math.inf
        names = [n for n in ("a", "d", "box_lo", "box_hi") if hasattr(p, n)]
        for k, t_end in list(until.items()):
            if t_end > self.t and k not in saved:
                saved[k] = [getattr(p, n)[k].copy() for n in names]
                for n in names:
                    getattr(p, n)[k] = (1e7, 1e7) if n != "d" else (0.0, 0.0)
            elif t_end <= self.t and k in saved:
                for n, v in zip(names, saved.pop(k)):
                    getattr(p, n)[k] = v
                del until[k]

    # ------------------------------------------------------------------ gym API
    def step(self, action):
        c = self.cfg
        self.order(float(action) * 360.0 / c.n_directions)
        self.advance(c.decision_ticks)
        dist = self.level.distance_to_end(self.x, self.y)
        reward = c.reward_time
        if math.isfinite(dist) and math.isfinite(self.prev_dist):
            reward += c.reward_progress_per_1000 * (self.prev_dist - dist) / 1000.0
        if math.isfinite(dist):
            self.prev_dist = dist
            if dist < self.best_dist - 1.0 or not math.isfinite(self.best_dist):
                self.best_dist = dist
                self.last_record_t = self.t
        if not (self.dead or self.won) and self.t - self.last_record_t > c.stall_time:
            self.dead = "stall"   # goes round without progress (on grass or on ice)
        terminated = False
        if self.dead:
            reward += c.reward_death
            terminated = True
        elif self.won:
            reward += c.reward_win
            terminated = True
        truncated = not terminated and (self.t - self.t0) >= c.max_episode_time
        return self._observation(), float(reward), terminated, truncated, self._info()

    def _info(self):
        lv = self.level
        progress = 0.0
        if lv.path_length and math.isfinite(lv.path_length) and math.isfinite(self.best_dist):
            progress = 1.0 - self.best_dist / lv.path_length
        return {"win": bool(self.won), "death": self.dead or "", "progress": float(progress),
                "time": float(self.t - self.t0), "full_start": bool(self.full_start)}

    # ------------------------------------------------------------------ observation
    def _observation(self):
        c, lv = self.cfg, self.level
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        a = math.radians(self.facing)
        dist = lv.distance_to_end(self.x, self.y)
        px, py = lv.path_direction(self.x, self.y)
        mt = self.max_turn if self.max_turn > 0 else 1.0
        obs[0:8] = (math.cos(a), math.sin(a), self.turn_rate / mt, self.remaining / 180.0,
                    1.0 if self.sliding else 0.0, px, py,
                    min(dist / 5000.0, 3.0) if math.isfinite(dist) else 3.0)
        # Rays: distance to the first point that kills, in fixed directions of the world
        ci = int(math.floor((self.x - lv.raster_origin[0]) / lv.raster_res + 0.5)) + self._pad
        cj = int(math.floor((self.y - lv.raster_origin[1]) / lv.raster_res + 0.5)) + self._pad
        center = cj * self._kill_w + ci
        if 0 <= ci < self._kill_w and 0 <= center < len(self._kill_flat) - self._pad * self._kill_w:
            kill = self._kill_flat[center + self._ray_offsets]
            hit = kill.any(axis=1)
            first = np.argmax(kill, axis=1)
            ray = np.where(hit, self._ray_d[first] - c.ray_step, c.ray_length)
            # square root: more precision near the hero (40 units -> 0.18 instead of 0.03)
            obs[8:8 + c.n_rays] = np.sqrt(ray / c.ray_length)
        # Nearest monsters: position, velocity, ends of the patrol
        base = 8 + c.n_rays
        R = c.monster_obs_radius
        idx = self.patrols.near(self.x, self.y, R)
        if len(idx):
            pos, vel = self.patrols.positions_velocities(self.t, idx)
            rel = pos - (self.x, self.y)
            d = np.hypot(rel[:, 0], rel[:, 1])
            keep = np.nonzero(d < R)[0]
            sel = keep[np.argsort(d[keep])[:c.n_monsters_obs]]
            if len(sel):
                mi = idx[sel]
                p, v = rel[sel], vel[sel]
                reach = self.patrols.reach[mi]
                # Velocity of the hero if it keeps its heading
                speed = self.slide_move / SLIDE_PERIOD if self.sliding else (self.walk_speed if self.walk_angle is not None else 0.0)
                hv = np.array([math.cos(a), math.sin(a)]) * speed
                vr = v - hv
                vr2 = np.maximum((vr * vr).sum(axis=1), 1e-6)
                t_cpa = np.clip(-(p * vr).sum(axis=1) / vr2, 0.0, CPA_HORIZON)
                d_cpa = np.hypot(p[:, 0] + vr[:, 0] * t_cpa, p[:, 1] + vr[:, 1] * t_cpa)
                feats = np.empty((len(sel), MONSTER_FEATURES))
                feats[:, 0:2] = p / R
                feats[:, 2:4] = np.clip(p / NEAR_SCALE, -1.0, 1.0)
                feats[:, 4:6] = v / 400.0
                feats[:, 6:8] = (self.patrols.a[mi] - (self.x, self.y)) / R
                feats[:, 8:10] = (self.patrols.b[mi] - (self.x, self.y)) / R
                feats[:, 10] = np.clip((d[sel] - reach) / NEAR_SCALE, -0.5, 3.0)
                feats[:, 11] = t_cpa / CPA_HORIZON
                feats[:, 12] = np.clip((d_cpa - reach) / NEAR_SCALE, -0.5, 3.0)
                feats[:, 13] = (d_cpa < reach).astype(np.float64)   # collision si rien ne change
                feats[:, 14] = 1.0
                obs[base:base + feats.size] = feats.ravel()
        return obs
