"""A creature in a 2D world, run by the unmodified fly brain.

Body (ours): position, heading, forward speed from DNp09, turning from the
DNa01/DNa02 difference. Eyes (ours): objects in view drive the object-detector
(LC) neurons of the side they are on, in proportion to their angular size.
Mouth (ours): sugar within reach drives the sugar taste neurons.

Scenes (each also run mirrored, left <-> right, which must give the mirrored
result):
  nothing   empty world
  threat    an object approaches from ahead and to one side
  food      a sugar source just ahead and to one side

    python -m experiments.closed_loop [--sec 15]
"""
import argparse
import math

import numpy as np

from flybrain.creature import Creature

DT = 50          # ms per control tick
VMAX = 10.0      # units/s at 60 Hz of DNp09
WMAX = 90.0      # deg/s per 60 Hz of turn signal
FOV = 135.0      # each eye sees bearings within this many degrees of ahead
AVOID = ("LC6", "LC17", "LC18")
GO = ("LC9", "LC31a")


def eyes(pos, heading, objects):
    """Per-side LC drive from objects [(x, y, radius)]. Bearing is measured
    clockwise from ahead (positive = right)."""
    drive = {}
    for x, y, r in objects:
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
            for t in AVOID + GO:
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
    cr = Creature(seed=seed)
    fed = 0.0
    speeds, turns, feeds = [], [], []
    for k in range(int(sec * 1000 / DT)):
        objs = []
        if name == "threat":
            threat = threat + (pos - threat) / max(np.linalg.norm(pos - threat), 1e-6) * 3.0 * DT / 1000.0
            objs.append((threat[0], threat[1], 3.0))
        sugar = False
        if food is not None:
            d = np.linalg.norm(food - pos)
            sugar = d < 3.0
            objs.append((food[0], food[1], 1.0))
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
    if name == "threat":
        out["gap"] = float(np.linalg.norm(threat - pos))
    if food is not None:
        out["to_food"] = float(np.linalg.norm(food - pos))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=15.0)
    a = ap.parse_args()
    print(f"{'scene':8s} {'side':9s} {'final x,y':>14s} {'heading':>8s} {'mean fwd':>8s} {'mean turn':>9s} {'feed Hz':>7s}  notes")
    for name in ("nothing", "threat", "food"):
        for mirror in (False, True):
            o = run_scene(name, mirror, a.sec)
            side = "mirrored" if mirror else "normal"
            note = (f"gap to threat {o['gap']:.1f}" if "gap" in o else f"distance to food {o['to_food']:.1f}" if "to_food" in o else "")
            print(f"{name:8s} {side:9s} {o['pos'][0]:6.1f},{o['pos'][1]:6.1f} {o['heading']:8.1f} {o['mean_speed']:8.2f} "
                  f"{o['mean_turn']:9.1f} {o['feed']:7.1f}  {note}", flush=True)


if __name__ == "__main__":
    main()
