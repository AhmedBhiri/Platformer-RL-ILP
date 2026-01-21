from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import random


class Tile(str, Enum):
    GROUND = "ground"
    GAP = "gap"
    ENEMY = "enemy"


class Action(str, Enum):
    DO_NOTHING = "do_nothing"
    JUMP = "jump"
    ATTACK = "attack"
    BLOCK = "block"   # blocks projectiles


class Event(str, Enum):
    NONE = "none"
    CLEARED_ENEMY = "cleared_enemy"
    CLEARED_GAP = "cleared_gap"
    HIT_ENEMY = "hit_enemy"
    FELL_INTO_GAP = "fell_into_gap"
    WASTED_ATTACK = "wasted_attack"
    CLEARED_PROJECTILE = "cleared_projectile"
    HIT_PROJECTILE = "hit_projectile"
    ENEMY_SHOT = "enemy_shot"


@dataclass(frozen=True)
class Obs:
    enemy_dist: Optional[int]        # 1..lookahead or None
    gap_dist: Optional[int]          # 1..lookahead or None
    projectile_dist: Optional[int]   # 1..lookahead or None
    on_ground: bool
    air_time: int


@dataclass
class StepResult:
    obs: Obs
    reward: float
    done: bool
    event: Event
    info: Dict


class PlatformerEnv:
    """
    1D platformer (no graphics).
    - Player moves forward each step.
    - Enemies may shoot projectiles.
    - Projectiles are stored as absolute track indices, but we shift them left
      each step to simulate traveling toward the player.

    Actions:
      - JUMP: airborne for jump_air_time steps (only if on ground).
      - ATTACK: clears enemy at distance 1.
      - BLOCK: clears projectile at distance 1 OR blocks a projectile at contact this step.
    """

    def __init__(
        self,
        length: int = 200,
        lookahead: int = 3,
        jump_air_time: int = 2,
        p_gap: float = 0.08,
        p_enemy: float = 0.08,
        p_shoot: float = 0.15,
        seed: Optional[int] = None,
    ) -> None:
        if lookahead < 1:
            raise ValueError("lookahead must be >= 1")
        self.length = length
        self.lookahead = lookahead
        self.jump_air_time = jump_air_time
        self.p_gap = p_gap
        self.p_enemy = p_enemy
        self.p_shoot = p_shoot
        self.rng = random.Random(seed)

        self.track: List[Tile] = []
        self.t: int = 0
        self.player_x: int = 0
        self.air_time: int = 0
        self.done: bool = False

        self.projectiles: List[int] = []
        self.last_event: Event = Event.NONE

    def reset(self) -> Obs:
        self.track = self._generate_track(self.length)
        self.t = 0
        self.player_x = 0
        self.air_time = 0
        self.done = False
        self.projectiles = []
        self.last_event = Event.NONE
        return self._make_obs()

    def step(self, action: Action) -> StepResult:
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")

        if not isinstance(action, Action):
            try:
                action = Action(action)
            except Exception as e:
                raise ValueError(f"Invalid action: {action}") from e

        reward = 0.0
        event = Event.NONE

        # (0) tick down airtime at start
        if self.air_time > 0:
            self.air_time -= 1

        on_ground_before = (self.air_time == 0)

        # (1) hazards in view BEFORE shooting
        enemy_dist = self._distance_to_next(Tile.ENEMY)
        gap_dist = self._distance_to_next(Tile.GAP)

        # (1.5) enemy shoots if visible
        # IMPORTANT FIX: spawn projectile at enemy_x+1 so it cannot hit immediately.
        if enemy_dist is not None:
            enemy_x = self.player_x + enemy_dist
            if self.rng.random() < self.p_shoot:
                spawn_x = enemy_x + 1
                if spawn_x < len(self.track):
                    if spawn_x not in self.projectiles:
                        self.projectiles.append(spawn_x)
                        event = Event.ENEMY_SHOT

        # Now compute projectile_dist AFTER possible spawn
        projectile_dist = self._distance_to_next_projectile()

        # -------------------------
        # shaping
        # -------------------------
        if gap_dist is not None and gap_dist <= 2 and on_ground_before and action != Action.JUMP:
            reward -= 2.0

        if enemy_dist is not None and enemy_dist <= 1 and action != Action.ATTACK:
            reward -= 3.0

        # projectile shaping: allow either BLOCK or JUMP as valid
        if projectile_dist is not None and projectile_dist <= 2 and on_ground_before and action not in (Action.BLOCK, Action.JUMP):
            reward -= 2.0

        # -------------------------
        # (2) apply action effects BEFORE scrolling
        # -------------------------
        block_active = False

        if action == Action.JUMP:
            if on_ground_before:
                self.air_time = self.jump_air_time

        elif action == Action.ATTACK:
            cleared_enemy = False
            if enemy_dist == 1 and (self.player_x + 1) < len(self.track):
                self.track[self.player_x + 1] = Tile.GROUND
                event = Event.CLEARED_ENEMY
                reward += 3.0
                cleared_enemy = True
            if not cleared_enemy:
                event = Event.WASTED_ATTACK
                reward -= 0.5

        elif action == Action.BLOCK:
            if on_ground_before:
                block_active = True
                if (self.player_x + 1) in self.projectiles:
                    self.projectiles = [
                        p for p in self.projectiles if p != (self.player_x + 1)]
                    if event == Event.NONE or event == Event.ENEMY_SHOT:
                        event = Event.CLEARED_PROJECTILE
                    reward += 2.0

        # -------------------------
        # (3) move player forward
        # -------------------------
        self.player_x += 1
        self.t += 1

        # projectiles travel toward player (shift left)
        if self.projectiles:
            self.projectiles = [p - 1 for p in self.projectiles]

        on_ground_after = (self.air_time == 0)

        # end of track
        if self.player_x >= len(self.track):
            self.done = True
            reward += 5.0
            self.last_event = event
            return StepResult(
                obs=self._make_obs(),
                reward=reward,
                done=True,
                event=event,
                info={"t": self.t, "x": self.player_x,
                      "reason": "end_of_track"},
            )

        tile_now = self.track[self.player_x]

        # -------------------------
        # (4) collisions / survival
        # -------------------------
        if on_ground_after and (self.player_x in self.projectiles):
            if block_active:
                self.projectiles = [
                    p for p in self.projectiles if p != self.player_x]
                event = Event.CLEARED_PROJECTILE
                reward += 1.0
            else:
                self.done = True
                event = Event.HIT_PROJECTILE
                reward -= 10.0

        if not self.done:
            if on_ground_after and tile_now == Tile.ENEMY:
                self.done = True
                event = Event.HIT_ENEMY
                reward -= 10.0
            elif on_ground_after and tile_now == Tile.GAP:
                self.done = True
                event = Event.FELL_INTO_GAP
                reward -= 10.0
            else:
                reward += 1.0
                if event == Event.NONE:
                    if tile_now == Tile.ENEMY and not on_ground_after:
                        event = Event.CLEARED_ENEMY
                        reward += 2.0
                    elif tile_now == Tile.GAP and not on_ground_after:
                        event = Event.CLEARED_GAP
                        reward += 2.0
                    elif (self.player_x in self.projectiles) and not on_ground_after:
                        self.projectiles = [
                            p for p in self.projectiles if p != self.player_x]
                        event = Event.CLEARED_PROJECTILE
                        reward += 1.0

        self.last_event = event

        return StepResult(
            obs=self._make_obs(),
            reward=reward,
            done=self.done,
            event=event,
            info={
                "t": self.t,
                "x": self.player_x,
                "action": action.value,
                "enemy_dist_before": enemy_dist,
                "gap_dist_before": gap_dist,
                "projectile_dist_before": projectile_dist,
                "on_ground_before": on_ground_before,
                "on_ground_after": on_ground_after,
                "air_time": self.air_time,
                "num_projectiles": len(self.projectiles),
                "block_active": block_active,
            },
        )

    # ---------- helpers ----------

    def _generate_track(self, length: int) -> List[Tile]:
        track: List[Tile] = [Tile.GROUND] * length
        safe_prefix = max(5, self.lookahead + 2)

        i = safe_prefix
        while i < length - 1:
            r = self.rng.random()
            if r < self.p_gap:
                track[i] = Tile.GAP
                i += 2
            elif r < self.p_gap + self.p_enemy:
                track[i] = Tile.ENEMY
                i += 2
            else:
                i += 1

        track[0] = Tile.GROUND
        return track

    def _distance_to_next(self, tile_type: Tile) -> Optional[int]:
        for d in range(1, self.lookahead + 1):
            idx = self.player_x + d
            if idx < len(self.track) and self.track[idx] == tile_type:
                return d
        return None

    def _distance_to_next_projectile(self) -> Optional[int]:
        if not self.projectiles:
            return None
        for d in range(1, self.lookahead + 1):
            if (self.player_x + d) in self.projectiles:
                return d
        return None

    def _make_obs(self) -> Obs:
        return Obs(
            gap_dist=self._distance_to_next(Tile.GAP),
            enemy_dist=self._distance_to_next(Tile.ENEMY),
            projectile_dist=self._distance_to_next_projectile(),
            on_ground=(self.air_time == 0),
            air_time=self.air_time,
        )
