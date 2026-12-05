"""A creature in a 2D world, run by the unmodified fly brain.

Body (ours): position, heading, forward speed from DNp09, turning from the
DNa01/DNa02 difference. Eyes (ours): objects in view drive the object-detector
(LC) neurons of the side they are on, in proportion to their angular size.
Mouth (ours): sugar within reach drives the sugar taste neurons.

Scenes (each also run mirrored, left <-> right, which should give the mirrored
result; several seeds each):
  threat    an object approaches from ahead and to one side
  food      a sugar source just ahead and to one side

    python -m experiments.closed_loop [--sec 15] [--seeds 4]
"""
import argparse
import math
import multiprocessing as mp

import numpy as np

from flybrain.creature import Creature
from flybrain.setup import build

DT = 50          # ms per control tick
VMAX = 10.0      # units/s at 60 Hz of DNp09
WMAX = 90.0      # deg/s per 60 Hz of turn signal
FOV = 135.0      # each eye sees bearings within this many degrees of ahead
# what each kind of object drives (our choice; the brain does not know what a
# threat or food is). Threat: steering away + forward. Food: LC10a, whose
# driven side turns toward it (README), plus LC31a for forward walking.
KINDS = {"threat": ("LC6", "LC17", "LC18", "LC9", "LC31a"), "food": ("LC10a", "LC31a")}


def eyes(pos, heading, objects):
    """Per-side LC drive from objects [(x, y, radius, kind)]. Bearing is measured
    clockwise from ahead (positive = right)."""
    drive = {}
    for x, y, r, kind in objects:
        dx, dy = x - pos[0], y - pos[1]
        d = math.hypot(dx, dy)
        bearing = -(math.degrees(math.atan2(dy, dx)) - heading)
        bearing = (bearing + 180) % 360 - 180
        if abs(bearing) > FOV or d < 1e-6:
            continue
        size = math.degrees(2 * math.atan(r / d))           # angular size
        hz = min(120.0, 4.0 * size)
        sides = ["left", "right"] if abs(bearing) < 10 else (["right"] if bearing > 0 else ["left"])
        for s in sides:
            for t in KINDS[kind]:
                drive[(t, s)] = max(drive.get((t, s), 0.0), hz)
    return drive


def run_scene(name, mirror, sec, seed=1):
    sgn = -1.0 if mirror else 1.0              # mirror flips y (left <-> right)
    pos, heading = np.array([0.0, 0.0]), 0.0   # heading in degrees counter-clockwise from +x
    objects, food = [], None
    if name == "threat":
        threat = np.array([22.0, 6.0 * sgn])
    elif name == "food":
        food = np.array([12.0, 4.0 * sgn])
    cr = Creature(seed=seed, built=BUILT)
    speeds, turns, feeds = [], [], []
    min_gap = 1e9
    for k in range(int(sec * 1000 / DT)):
        objs = []
        if name == "threat":
            threat = threat + (pos - threat) / max(np.linalg.norm(pos - threat), 1e-6) * 3.0 * DT / 1000.0
            objs.append((threat[0], threat[1], 3.0, "threat"))
        sugar = False
        if food is not None:
            d = np.linalg.norm(food - pos)
            sugar = d < 3.0
            objs.append((food[0], food[1], 1.0, "food"))
        if name == "threat":
            min_gap = min(min_gap, float(np.linalg.norm(threat - pos)))
        if food is not None:
            min_gap = min(min_gap, float(np.linalg.norm(food - pos)))
        cr.sense(eyes(pos, heading, objs), sugar=sugar)
        cmd = cr.tick(DT)
        v = VMAX * min(cmd.forward, 120) / 60.0
        w = -WMAX * max(min(cmd.turn, 240), -240) / 60.0       # right turn = clockwise = negative
        heading += w * DT / 1000.0
        pos = pos + v * DT / 1000.0 * np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
        speeds.append(v); turns.append(cmd.turn); feeds.append(cmd.feed)
    heading = (heading + 180) % 360 - 180
    out = dict(pos=pos, heading=heading, dist=float(np.linalg.norm(pos)), mean_speed=float(np.mean(speeds)),
               mean_turn=float(np.mean(turns)), feed=float(np.mean(feeds)))
    out["min_gap"] = min_gap
    return out


BUILT = None


def job(args):
    return args, run_scene(*args)


def main():
    global BUILT
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=15.0)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    BUILT = build(verbose=False)
    scenes = [(n, m, a.sec, sd) for n in ("threat", "food") for m in (False, True) for sd in range(1, a.seeds + 1)]
    with mp.get_context("fork").Pool(4) as pool:
        res = dict(pool.imap(job, scenes))
    print(f"{'scene':7s} {'world':9s} seeds: final y (+ = left) | closest approach | mean turn (+ = right) | mean fwd | fed Hz")
    for n in ("threat", "food"):
        for m in (False, True):
            rs = [res[(n, m, a.sec, sd)] for sd in range(1, a.seeds + 1)]
            print(f"{n:7s} {'mirrored' if m else 'normal':9s} "
                  f"y {' '.join(f'{r['pos'][1]:6.1f}' for r in rs)} | gap {' '.join(f'{r['min_gap']:5.1f}' for r in rs)} | "
                  f"turn {' '.join(f'{r['mean_turn']:5.1f}' for r in rs)} | fwd {np.mean([r['mean_speed'] for r in rs]):.2f} | "
                  f"feed {np.mean([r['feed'] for r in rs]):.1f}", flush=True)


if __name__ == "__main__":
    main()
