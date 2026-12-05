"""A run: world + controller + RNG streams + trace, with checkpoint/resume.

The trace hash is a SHA-256 chain over canonical JSON tick records. Two runs
are considered identical iff their hashes match.
"""
import hashlib
import json
import subprocess

from .config import WorldConfig
from .controllers import make_controller
from .rng import stream, rng_state_to_json, rng_state_from_json
from .world import World

SCHEMA = 1


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def code_revision():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


class Session:
    def __init__(self, cfg: WorldConfig, seed: int, controller: str):
        self.cfg, self.seed, self.controller_name = cfg, seed, controller
        self.world = World(cfg, seed)
        self.controller = make_controller(controller)
        if self.controller.privileged:
            self.controller.bind(self.world)
        self.ctrl_rng = stream(seed, "controller")
        self.trace = hashlib.sha256(b"petlab").hexdigest()
        self.episodes = []  # summaries of finished episodes
        self._ep_stats = self._fresh_stats()

    def header(self):
        return {"type": "header", "schema": SCHEMA, "seed": self.seed,
                "controller": self.controller_name, "config": self.cfg.to_dict(),
                "code_revision": code_revision()}

    @staticmethod
    def _fresh_stats():
        return {"ticks": 0, "in_band": 0, "forage": 0, "collisions": 0}

    def step(self, action=None):
        """Advance one tick. Returns the tick record (and an episode_end
        record as rec['episode_end'] when the episode finishes)."""
        w = self.world
        obs = w.observe()
        legal = w.legal_actions()
        if action is None:
            action = self.controller.act(obs, legal, self.ctrl_rng)
        rec = w.step(action)
        rec["obs"] = {**obs, "view": list(obs["view"])}
        rec["type"] = "tick"
        self.trace = hashlib.sha256((self.trace + canonical(rec)).encode()).hexdigest()

        s = self._ep_stats
        s["ticks"] += 1
        s["in_band"] += int(20 <= w.energy <= 100 and w.fatigue <= 80)
        s["forage"] += any(e.startswith("forage_") and "fail" not in e
                           for e in rec["events"])
        s["collisions"] += "collision" in rec["events"]
        if w.done:
            summary = {"type": "episode_end", "ep": w.episode,
                       "depleted": w.depleted, **s,
                       "in_band_frac": s["in_band"] / s["ticks"]}
            self.episodes.append(summary)
            rec["episode_end"] = summary
            w.new_episode()
            self.controller.reset_episode()
            self._ep_stats = self._fresh_stats()
        return rec

    def run(self, n_ticks, log=None, on_tick=None):
        for _ in range(n_ticks):
            rec = self.step()
            if log is not None:
                end = rec.pop("episode_end", None)
                log.write(canonical(rec) + "\n")
                if end:
                    log.write(canonical(end) + "\n")
            if on_tick is not None:
                on_tick(self, rec)
        return self.trace

    # -- checkpointing: environment, controller, RNG and clock written together
    def state_dict(self):
        return {"schema": SCHEMA, "seed": self.seed,
                "controller_name": self.controller_name,
                "config": self.cfg.to_dict(), "world": self.world.state_dict(),
                "controller": self.controller.state_dict(),
                "ctrl_rng": rng_state_to_json(self.ctrl_rng),
                "trace": self.trace, "episodes": self.episodes,
                "ep_stats": self._ep_stats}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.state_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            s = json.load(f)
        sess = cls(WorldConfig(**s["config"]), s["seed"], s["controller_name"])
        sess.world.load_state(s["world"])
        sess.controller.load_state(s["controller"])
        sess.ctrl_rng = rng_state_from_json(s["ctrl_rng"])
        sess.trace, sess.episodes = s["trace"], s["episodes"]
        sess._ep_stats = s["ep_stats"]
        return sess


def replay(log_path):
    """Re-run a JSONL log's actions on a fresh world; True iff every recorded
    tick matches exactly."""
    with open(log_path) as f:
        lines = [json.loads(l) for l in f]
    head = lines[0]
    sess = Session(WorldConfig(**head["config"]), head["seed"], head["controller"])
    for rec in lines[1:]:
        if rec["type"] != "tick":
            continue
        got = sess.step(rec["action"])
        got.pop("episode_end", None)
        if canonical(got) != canonical(rec):
            return False
    return True
