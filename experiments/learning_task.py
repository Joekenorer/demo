"""Can the creature learn what to approach? (README, "Teaching it")

Arena 70 x 70 with 5 objects of kind X and 5 of kind Y. X is seen by the
object-detector group LC11, Y by LC12; both have almost no innate effect on
walking, so at first it wanders past both. A hunger level rises over time and
drives exploration (flybrain.creature explore drive); eating X lowers it.
Touching X: reward +1 and eats. Touching Y: reward -1. The learned layer
(flybrain/learning.py) is the only thing that changes.

Phases (episodes of 60 s, hunger kept as it is):
  before    no learning (gains 0)
  train A   learning on, X rewarded, Y punished
  test A    gains frozen
  train B   learning on, Y rewarded, X punished (reversal)
  test B    gains frozen
Reported per phase: contacts with X and Y, and the preference X / (X + Y).

    python -m experiments.learning_task [--seeds 4] [--eta 0.04] [--tau-e 2] [--train 8] [--test 4]
"""
import argparse
import math
import multiprocessing as mp

import numpy as np

from flybrain.creature import Creature
from flybrain.learning import RewardLearner
from flybrain.setup import build

DT = 50
ARENA = 70.0
N_EACH = 5
RADIUS = 3.0
TOUCH = 3.5
VMAX, WMAX = 10.0, 90.0
FOV = 135.0
SEES = [{"X": "LC11", "Y": "LC12"}, {"X": "LC12", "Y": "LC11"}]   # alternate by seed
BUILT = None
EPS_TEST, EPS_TRAIN = 4, 8
LEARN = dict(eta=0.04, tau_e=2.0)


def place(rng, avoid, min_d=15.0):
    for _ in range(100):
        p = rng.uniform(5, ARENA - 5, 2)
        if np.linalg.norm(p - avoid) > min_d:
            return p
    return p


def eyes(pos, heading, objs, see):
    drive = {}
    for kind, p in objs:
        dx, dy = p[0] - pos[0], p[1] - pos[1]
        d = math.hypot(dx, dy)
        bearing = -(math.degrees(math.atan2(dy, dx)) - heading)
        bearing = (bearing + 180) % 360 - 180
        if abs(bearing) > FOV or d < 1e-6:
            continue
        hz = min(120.0, 4.0 * math.degrees(2 * math.atan(RADIUS / d)))
        for s in (["left", "right"] if abs(bearing) < 10 else ["right"] if bearing > 0 else ["left"]):
            key = (see[kind], s)
            drive[key] = max(drive.get(key, 0.0), hz)
    return drive


def run(seed):
    rng = np.random.default_rng(seed)
    see = SEES[seed % 2]
    cr = Creature(seed=seed, built=BUILT, learn=True)
    learner = RewardLearner(len(cr.pre_keys), **LEARN)
    pos, heading, h, z = np.array([ARENA / 2, ARENA / 2]), 0.0, 0.5, 0.0
    objs = [(k, place(rng, pos)) for k in "XY" for _ in range(N_EACH)]
    phases = [("before", EPS_TEST, None), ("train A (X good)", EPS_TRAIN, "A"), ("test A", EPS_TEST, "frozen"),
              ("train B (Y good)", EPS_TRAIN, "B"), ("test B", EPS_TEST, "frozen")]
    rows = []
    for name, n_ep, mode in phases:
        cX = cY = 0
        for ep in range(n_ep):
            for k in range(int(60000 / DT)):
                h = min(1.0, h + 0.01 * DT / 1000.0)
                z += (-z * DT / 1000.0 / 1.5) + 0.7 * math.sqrt(DT / 1000.0 / 1.5) * rng.standard_normal()
                bias = 10.0 * math.tanh(z)
                fwd = 15.0 + 25.0 * h
                cr.sense(eyes(pos, heading, objs, see),
                         explore={"DNp09_L": fwd, "DNp09_R": fwd, "DNa02_L": 10.0 - bias, "DNa02_R": 10.0 + bias})
                cmd = cr.tick(DT)
                pre, post = cr.group_rates(DT)
                if mode in ("A", "B"):
                    learner.step(pre, post, DT / 1000.0)
                v = min(VMAX * cmd.forward / 60.0, 15.0)
                heading += -WMAX * max(min(cmd.turn, 240), -240) / 60.0 * DT / 1000.0
                pos = pos + v * DT / 1000.0 * np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
                for ax in (0, 1):
                    if pos[ax] < 0 or pos[ax] > ARENA:
                        pos[ax] = min(max(pos[ax], 0), ARENA)
                        heading = (180 - heading) if ax == 0 else -heading
                for i, (kind, p) in enumerate(objs):
                    if np.linalg.norm(p - pos) < TOUCH:
                        if kind == "X":
                            cX += 1
                        else:
                            cY += 1
                        r = 0.0
                        if mode == "A":
                            r = 1.0 if kind == "X" else -1.0
                        elif mode == "B":
                            r = 1.0 if kind == "Y" else -1.0
                        if kind == "X" and mode != "B" or kind == "Y" and mode == "B":
                            h = max(0.0, h - 0.5)
                        if r != 0.0:
                            cr.set_gain(learner.reward(r))
                        objs[i] = (kind, place(rng, pos))
                if k % 20 == 0 and mode in ("A", "B"):
                    cr.set_gain(learner.g)          # forgetting
        pref = cX / max(cX + cY, 1)
        rows.append((name, cX, cY, pref, learner.g.copy()))
    return seed, rows, cr.pre_keys


def main():
    global BUILT
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--eta", type=float, default=0.04)
    ap.add_argument("--tau-e", type=float, default=2.0)
    ap.add_argument("--train", type=int, default=8)
    ap.add_argument("--test", type=int, default=4)
    a = ap.parse_args()
    global EPS_TEST, EPS_TRAIN, LEARN
    EPS_TEST, EPS_TRAIN, LEARN = a.test, a.train, dict(eta=a.eta, tau_e=a.tau_e)
    BUILT = build(verbose=False)
    with mp.get_context("fork").Pool(min(4, a.seeds)) as pool:
        res = pool.map(run, range(1, a.seeds + 1))
    print(f"{'phase':20s} " + " ".join(f"seed{s}: X/Y (pref)" .rjust(18) for s, _, _ in res) + "     mean pref")
    for i in range(len(res[0][1])):
        name = res[0][1][i][0]
        cells = " ".join(f"{r[1][i][1]:3d}/{r[1][i][2]:<3d} ({r[1][i][3]:.2f})".rjust(18) for r in res)
        print(f"{name:20s} {cells}     {np.mean([r[1][i][3] for r in res]):.2f}")
    keys = res[0][2]
    print("\nlearned gains after the last phase (seed 1), pre group -> [DNp09_L, DNp09_R, DNa02_L, DNa02_R]:")
    g = res[0][1][-1][4]
    sx = SEES[res[0][0] % 2]
    for kind in "XY":
        for s in ("left", "right"):
            print(f"  {kind} ({sx[kind]}) {s:5s}", np.round(g[keys.index((sx[kind], s))], 2))
    print("\ngains at end of train A (seed 1):")
    g = res[0][1][1][4]
    for kind in "XY":
        for s in ("left", "right"):
            print(f"  {kind} ({sx[kind]}) {s:5s}", np.round(g[keys.index((sx[kind], s))], 2))


if __name__ == "__main__":
    main()
