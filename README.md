# petlab

Early draft of a small simulated world for a learning digital creature.
CPU-only, Python standard library, no dependencies.

**Status: paused draft.** Nothing here is tuned or tested yet.

- `petlab/world.py`: 16x16 tile world with walls, two food patches that refill on
  a fixed tick schedule, and a shelter. The creature sees a 5x5 area around itself
  and binned energy/fatigue readings. Logical ticks only, no wall-clock time.
- `petlab/controllers.py`: a random controller and a privileged "oracle"
  reference that reads the whole map (an upper bound, not a fair comparison).
- `petlab/session.py`: runs, JSONL logs, a chained trace hash, checkpoint/resume
  and replay.

Known issue: with the current pilot values in `petlab/config.py`, even the
oracle runs out of energy in every episode, so the world is too harsh.

Likely next direction: replace the toy controller with a whole-brain fruit fly
connectome model driving a simple 2D body (command-level control: forward,
turn, back up).
