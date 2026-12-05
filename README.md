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
Speed: the readable NumPy version (`flybrain/lif.py`) takes about 23 s per
simulated second per trial.

`flybrain/fast.py` is an event-driven, Numba-compiled `Brain` with the same
equations. It only updates neurons that are not at rest, and it keeps its
state between calls so it can run in short chunks with changing input:

    python -m experiments.benchmark_fast --trials 30

On this 4-core cloud machine, one simulated second takes about 0.8-1.3 s on a
single core (roughly real time; timings here are noisy). The sugar test gives
the same result as the NumPy version (MN9 108 Hz, 428 active neurons). About
14,000 neurons sit in the active list during the test (they receive input but
mostly do not fire), and updating them is the main cost, far more than spike
delivery (about 2.6M synaptic events per simulated second).

## Senses to walking neurons (FlyWire v783 + cell-type labels)

`flybrain/labels.py` loads FlyWire's cell-type labels (Schlegel et al. 2024;
clone https://github.com/flyconnectome/flywire_annotations into
`data/flywire_annotations`). The brain now defaults to v783, the version the
labels use. MN9 and 20 of the 21 published sugar neurons keep their IDs in
v783.

    python -m experiments.descending_survey --trials 3

This stimulates labelled taste, smell and touch neurons, left or right, and
records walking-related descending neurons: MDN (backward), DNp09 (forward),
DNa01/DNa02 (steering).

**Known problem: runaway activity.** Right-side sugar and both test odors
(vinegar ORN_DM1, geosmin ORN_DA2) push the model into a self-sustaining storm
of about 9,700 neurons at about 870,000 spikes/s, and it continues after the
stimulus stops. Those rows in the survey are the storm, not stimulus-specific
responses. Left-side sugar, bitter, water and grooming touch behave normally.

The storm is centred on the mushroom body: about 3,800 Kenyon cells plus
dopamine neurons. Findings so far:
- FlyWire predicts dopamine for 5,172 of 5,177 Kenyon cells. Their known
  transmitter is acetylcholine. Both count as excitatory in this model, so the
  mislabel is not the cause, but labels need checking before we trust them.
- Kenyon cells make 293,762 connections onto each other. Removing them stops
  the storm for only one of five triggering stimuli, so they are not the
  whole cause.
- The mushroom body's brake is APL: 2 GABAergic neurons that inhibit all
  Kenyon cells. In a real fly it works as a graded, non-spiking signal. Here
  it is a spiking neuron with a ~450 Hz ceiling, so it probably saturates.
  This is the leading suspect, not yet tested.

### Runaway investigation, continued

1. **APL saturates.** During the storm both APL neurons fire at about 420 Hz,
   against a ceiling of about 455 Hz, while 75% of Kenyon cells fire.
2. **Graded APL** (`Brain(..., graded=apl, beta=...)`, see `flybrain/fast.py`)
   models APL as non-spiking, releasing in proportion to depolarisation.
   `python -m experiments.apl_calibration` sweeps its gain. beta=10 Hz/mV
   gives about 14% Kenyon cells per odor and beta=30 about 2% (real flies:
   about 5-10%). Sugar-to-MN9 is unchanged. **The storm still continues** after
   the stimulus stops, now without Kenyon cells.
3. **Sensory neurons input-only** (`Connectome.drop_inputs_to`): brain input
   onto sensory terminals was driving 581 smell receptor neurons with no
   stimulus. Removing those 157,242 connections shrinks the storm but does
   not end it.
4. **Lesion screen** (`experiments/storm_lesion_screen.py`): silencing
   antennal lobe projection neurons (ALPN) cuts the leftover storm from 3,484
   to 823 neurons, and silencing antennal lobe local neurons (ALLN) cuts it
   to 617. No other group matters much. The self-sustaining loop sits in the
   antennal lobe.
5. **Adaptation does not fix it** (`experiments/adaptation_sweep.py`;
   `Brain(..., delta_a=..., tau_a=...)`, off by default). Even at 4 mV per
   spike, with or without the fixes above, about 3,000-6,000 neurons keep
   storming. It also weakens sugar-to-MN9 (110 down to 16-22 Hz).
6. **Modulators as fast excitation was a large part of it**
   (`experiments/modulator_test.py`; `Connectome.drop_outputs_from`). The
   base model counts serotonin, dopamine and octopamine synapses as fast
   excitation. In flies these mostly act slowly. With their 348,143 fast
   connections removed (3,144 neurons; Kenyon cells excluded because their
   dopamine label is wrong), plus fixes 2 and 3:
   - right-side sugar and geosmin (both sides) no longer storm,
   - vinegar and geosmin evoke different responses (correlation -0.005 left,
     -0.07 right; vinegar left vs right 0.94),
   - sugar-to-MN9 is unchanged (110 Hz),
   - **vinegar still storms** (about 2,300 neurons after stimulus off).
   Open question: FlyWire's transmitter predictions are wrong for some cells
   (e.g. 33 antennal lobe local neurons known to be cholinergic are predicted
   serotonin or dopamine). Known transmitters should override predictions.
7. **Known transmitters** (`flybrain/transmitters.py`, `flybrain/setup.py`,
   `experiments/storm_test.py`). Each neuron gets a role: excitatory
   (acetylcholine), inhibitory (GABA, glutamate, histamine) or modulatory (no
   fast effect). FlyWire's known transmitter overrides the prediction
   (80,785 neurons). `flybrain.setup.build()` is now the standard brain: v783,
   sensory input-only, transmitter roles, graded APL (beta=10). Result: every
   test stimulus behaves except vinegar (storm of about 2,500 neurons) and
   geosmin (small leftover, about 120). Sugar-to-MN9 unchanged (108 Hz).
   Vinegar vs geosmin correlation about 0.02; vinegar left vs right 0.94.
8. **The vinegar loop** (`experiments/vinegar_lesion_screen.py`). Silencing
   the 30 lLN1_bc antennal lobe local neurons ends the storm completely
   (2,500 to 0). No other cell type matters. They are known excitatory
   (cholinergic, Shang et al. 2007); FlyWire's prediction for them
   (dopamine/serotonin, low confidence) was wrong, which is why
   predicted-only runs looked better. 36% of their synapses go to each
   other, but removing those connections alone barely helps
   (`experiments/eln_self_connection_test.py`: 2,500 to 2,129). The loop runs
   through them and their antennal lobe partners.
9. **Uniform synaptic depression is not the fix** (`experiments/depression_sweep.py`;
   `Brain(..., U=..., tau_rec=...)`, off by default; U may be per neuron).
   Every setting strong enough to end the vinegar storm (U >= 0.2 with
   tau_rec = 500 ms, or U = 0.4) also kills sugar-to-MN9 (108 Hz down to
   0-8 Hz), silences Kenyon cells, and makes left and right vinegar
   responses unrelated (0.94 down to about 0). Exempting sensory neurons
   (`--spare-sensory`) does not save MN9 (18 / 8 / 6 Hz at U = 0.1 / 0.2 /
   0.4). The feeding pathway depends on sustained high-rate relay through
   interneurons, which brain-wide depression removes.
