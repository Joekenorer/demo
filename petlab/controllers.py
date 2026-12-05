"""Reference controllers for Phase 1.

RandomController  - sees only the fair observation; picks a legal action.
OracleForager     - PRIVILEGED upper-bound reference. It reads the true map,
                    position and stocks through `bind(world)`. It exists to
                    show the world is survivable, not as a comparison arm.
"""
from collections import deque

from . import config as C


class Controller:
    name = "base"
    privileged = False

    def reset_episode(self):
        pass

    def act(self, obs, legal, rng):
        raise NotImplementedError

    def state_dict(self):
        return {}

    def load_state(self, s):
        pass


class RandomController(Controller):
    name = "random"

    def act(self, obs, legal, rng):
        return rng.choice(legal)


class OracleForager(Controller):
    name = "oracle"
    privileged = True

    def __init__(self, hungry=70, tired=60, rested=10):
        self.hungry, self.tired, self.rested = hungry, tired, rested
        self.world = None

    def bind(self, world):
        self.world = world

    def _step_toward(self, targets):
        w = self.world
        if w.pos in targets:
            return None
        prev = {w.pos: None}
        q = deque([w.pos])
        while q:
            cur = q.popleft()
            if cur in targets:
                while prev[cur] != w.pos:
                    cur = prev[cur]
                dx, dy = cur[0] - w.pos[0], cur[1] - w.pos[1]
                return next(a for a, d in C.MOVES.items() if d == (dx, dy))
            for d in C.MOVES.values():
                n = (cur[0] + d[0], cur[1] + d[1])
                if n not in w.walls and n not in prev:
                    prev[n] = cur
                    q.append(n)
        return "WAIT"

    def act(self, obs, legal, rng):
        w = self.world
        e, f = w.energy, w.fatigue
        gain = w.cfg.forage_gain
        stocked = {p for n, p in w.patches.items() if w.stock[n] > 0}

        # keep sleeping until rested, unless hunger takes over
        if w.pos == w.shelter and w.last_action == "REST" and f > self.rested \
                and not (e < self.hungry and stocked):
            return "REST"
        if "FORAGE" in legal and w.pos in stocked and e <= w.cfg.energy_max - gain:
            return "FORAGE"
        if e < self.hungry and stocked:
            return self._step_toward(stocked)
        if f >= self.tired:
            return self._step_toward({w.shelter}) or "REST"
        if e < self.hungry:  # nothing stocked: wait at the nearest patch
            return self._step_toward(set(w.patches.values())) or "WAIT"
        return self._step_toward({w.shelter}) or ("REST" if f > 0 else "WAIT")


CONTROLLERS = {"random": RandomController, "oracle": OracleForager}


def make_controller(name):
    return CONTROLLERS[name]()
