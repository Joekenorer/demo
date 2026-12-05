"""The forage/rest world. No wall-clock time anywhere: only logical ticks.

State transition order for one call to World.step(action), at tick t:
  1. Action effects (move / forage / rest / wait), using state as observed at t.
  2. Basal metabolism (energy -1 every `basal_energy_every` ticks).
  3. Clip energy and fatigue to [0, max].
  4. Depletion check (energy == 0 ends the episode).
  5. Record the event (reward components, collisions, outcomes).
  6. t <- t + 1, then apply exogenous events scheduled for the new t
     (replenishment). The next observation therefore already reflects them.
"""
from collections import deque

from . import config as C
from .rng import stream


# ---------------------------------------------------------------- map / schedule

def generate_map(cfg: C.WorldConfig, seed: int):
    """Return (walls:set, shelter, patch_a, patch_b) from the map stream."""
    rng = stream(seed, "map")
    w, h = cfg.width, cfg.height
    border = {(x, y) for x in range(w) for y in range(h)
              if x in (0, w - 1) or y in (0, h - 1)}
    interior = [(x, y) for x in range(1, w - 1) for y in range(1, h - 1)]
    for _ in range(1000):
        walls = border | set(rng.sample(interior, cfg.interior_walls))
        floor = [c for c in interior if c not in walls]
        if len(bfs_dist(walls, floor[0])) != len(floor):
            continue  # not fully connected
        shelter, pa, pb = rng.sample(floor, 3)
        d_sh = bfs_dist(walls, shelter)
        d_pa = bfs_dist(walls, pa)
        m = cfg.min_landmark_distance
        if d_sh[pa] >= m and d_sh[pb] >= m and d_pa[pb] >= m:
            return walls, shelter, pa, pb
    raise RuntimeError("could not generate a valid map; relax constraints")


def bfs_dist(walls, start):
    dist = {start: 0}
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in C.MOVES.values():
            n = (x + dx, y + dy)
            if n not in walls and n not in dist:
                dist[n] = dist[(x, y)] + 1
                q.append(n)
    return dist


def replenish_schedule(cfg: C.WorldConfig, seed: int, episode: int):
    """{tick: [patch names]} precomputed per episode, independent of actions."""
    rng = stream(seed, f"events:{episode}")
    sched = {}
    for patch in ("A", "B"):
        t = 0
        while True:
            t += cfg.replenish_interval
            if t >= cfg.horizon:
                break
            j = rng.randint(-cfg.replenish_jitter, cfg.replenish_jitter) \
                if cfg.replenish_jitter else 0
            sched.setdefault(t + j, []).append(patch)
    return {k: sorted(v) for k, v in sched.items()}


# ---------------------------------------------------------------- world

class World:
    def __init__(self, cfg: C.WorldConfig, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.walls, self.shelter, pa, pb = generate_map(cfg, seed)
        self.patches = {"A": pa, "B": pb}
        self.episode = -1
        self.new_episode()

    # -- lifecycle
    def new_episode(self):
        """Reset physical state. Learner state is the controller's business."""
        cfg = self.cfg
        self.episode += 1
        self.schedule = replenish_schedule(cfg, self.seed, self.episode)
        self.tick = 0
        self.pos = self.shelter
        self.energy = cfg.energy_start
        self.fatigue = cfg.fatigue_start
        self.stock = {"A": cfg.patch_capacity, "B": cfg.patch_capacity}
        self.rest_streak = 0
        self.last_action = "WAIT"
        self.collided = False
        self.depleted = False

    @property
    def done(self):
        return self.depleted or self.tick >= self.cfg.horizon

    # -- observation (the ONLY thing a fair controller sees)
    def tile_code(self, cell):
        if cell in self.walls or not (0 <= cell[0] < self.cfg.width
                                      and 0 <= cell[1] < self.cfg.height):
            return C.WALL
        if cell == self.shelter:
            return C.SHELTER
        if cell == self.patches["A"]:
            return C.PATCH_A_STOCKED if self.stock["A"] else C.PATCH_A_EMPTY
        if cell == self.patches["B"]:
            return C.PATCH_B_STOCKED if self.stock["B"] else C.PATCH_B_EMPTY
        return C.FLOOR

    def observe(self):
        r = self.cfg.view_radius
        x, y = self.pos
        view = tuple(self.tile_code((x + dx, y + dy))
                     for dy in range(-r, r + 1) for dx in range(-r, r + 1))
        return {
            "view": view,
            "energy_bin": self._bin(self.energy, self.cfg.energy_max),
            "fatigue_bin": self._bin(self.fatigue, self.cfg.fatigue_max),
            "last_action": self.last_action,
            "collided": self.collided,
        }

    def _bin(self, v, vmax):
        return min(self.cfg.n_bins - 1, v * self.cfg.n_bins // (vmax + 1))

    def legal_actions(self):
        acts = ["N", "S", "E", "W"]  # moves into walls are legal; they collide
        if self.pos in self.patches.values():
            acts.append("FORAGE")
        if self.pos == self.shelter:
            acts.append("REST")
        acts.append("WAIT")
        return acts

    # -- dynamics
    def step(self, action):
        assert not self.done, "episode is over; call new_episode()"
        assert action in self.legal_actions(), f"illegal action {action}"
        cfg = self.cfg
        e0, f0 = self.energy, self.fatigue
        events = []
        self.collided = False
        forage_success = False

        # 1. action effects
        if action in C.MOVES:
            self.energy -= cfg.move_energy_cost
            self.fatigue += cfg.move_fatigue_cost
            dx, dy = C.MOVES[action]
            target = (self.pos[0] + dx, self.pos[1] + dy)
            if cfg.exhaustion_blocks_movement and f0 >= cfg.fatigue_max:
                events.append("exhausted")
            elif target in self.walls:
                self.collided = True
                events.append("collision")
            else:
                self.pos = target
        elif action == "FORAGE":
            name = "A" if self.pos == self.patches["A"] else "B"
            if self.stock[name] > 0:
                self.stock[name] -= 1
                self.energy += cfg.forage_gain
                forage_success = True
                events.append(f"forage_{name}")
            else:
                events.append(f"forage_fail_{name}")
        if action == "REST":
            self.rest_streak += 1
            self.fatigue -= cfg.rest_fatigue_relief
            if self.rest_streak % cfg.rest_energy_cost_every == 0:
                self.energy -= cfg.rest_energy_cost
        else:
            self.rest_streak = 0

        # 2. basal metabolism
        if cfg.basal_energy_every and (self.tick + 1) % cfg.basal_energy_every == 0:
            self.energy -= 1

        # 3. clip
        self.energy = max(0, min(cfg.energy_max, self.energy))
        self.fatigue = max(0, min(cfg.fatigue_max, self.fatigue))

        # 4. depletion
        if self.energy == 0:
            self.depleted = True
            events.append("depleted")

        # 5. record. Restorative reward is capped by the realised change.
        reward = {
            "forage": (self.energy - e0) / cfg.energy_max if forage_success else 0.0,
            "recovery": max(0, f0 - self.fatigue) / cfg.fatigue_max,
            "depletion": -1.0 if self.depleted else 0.0,
        }
        record = {
            "ep": self.episode, "t": self.tick, "action": action,
            "pos": list(self.pos), "energy": self.energy, "fatigue": self.fatigue,
            "stock": dict(self.stock), "sleeping": action == "REST",
            "reward": reward, "events": events,
        }
        self.last_action = action

        # 6. advance the clock, apply exogenous events for the new tick
        self.tick += 1
        for name in self.schedule.get(self.tick, []):
            self.stock[name] = self.cfg.patch_capacity
            record["events"].append(f"replenish_{name}@{self.tick}")
        return record

    # -- checkpointing
    def state_dict(self):
        return {
            "episode": self.episode, "tick": self.tick, "pos": list(self.pos),
            "energy": self.energy, "fatigue": self.fatigue,
            "stock": dict(self.stock), "rest_streak": self.rest_streak,
            "last_action": self.last_action, "collided": self.collided,
            "depleted": self.depleted,
        }

    def load_state(self, s):
        self.episode = s["episode"]
        self.schedule = replenish_schedule(self.cfg, self.seed, self.episode)
        self.tick = s["tick"]
        self.pos = tuple(s["pos"])
        self.energy, self.fatigue = s["energy"], s["fatigue"]
        self.stock = dict(s["stock"])
        self.rest_streak = s["rest_streak"]
        self.last_action = s["last_action"]
        self.collided = s["collided"]
        self.depleted = s["depleted"]
