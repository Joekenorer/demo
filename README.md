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

## flybrain: whole fruit fly brain model

`flybrain/` is our own NumPy reimplementation of the leaky integrate-and-fire
whole-brain model from Shiu et al. 2024 (FlyWire v630 connectome: 127,400
neurons, 14.7M signed connections). The connectome data is not included. Clone
https://github.com/philshiu/Drosophila_brain_model and point `data/` (or
`FLYBRAIN_DATA`) at it.

    python -m experiments.sugar_feeding --trials 10

First result (1 s, 10 trials, CPU): stimulating the 21 right-side sugar taste
neurons at 150 Hz activates 427 neurons and drives the feeding motor neuron
MN9 at 108 Hz (published reference: 448 neurons, 93 Hz; 412 of 463 active
neurons shared; rate correlation 0.93). With no stimulus the brain is silent.
Speed: about 3-4 minutes of computing per simulated second per 10 trials on
4 CPU cores, far from real time.
