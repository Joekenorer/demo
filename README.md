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
10. **Antennal lobe-only depression** (`depression_sweep.py --antennal-lobe-only`)
    keeps sugar-to-MN9 intact (96-112 Hz) and shrinks the storms, but leaves
    a small loop of about 120 neurons in the **lateral horn**. A lesion screen
    shows it is a ring of a few excitatory cell types (LHPV6o1, LHAV3e3a,
    LHPV1c2, LHPV6c1; 2 neurons each). Silencing any one of them ends it. Its
    connections are huge (LHPV1c2 to LHPV6o1: 511 synapses), so one spike
    drives the next neuron about 20x past threshold.
11. **Saturating connection strength** (`Connectome.saturate`,
    `experiments/saturation_sweep.py`) breaks sugar-to-MN9 (44 Hz at cap 100,
    0 at cap 50). The feeding pathway needs linear strength in large
    connections.
12. **Drive strength** (`experiments/stimulus_strength.py`): vinegar storms
    even at 25 Hz. Sugar is clean at every rate, and MN9 scales smoothly
    (0, 44, 82, 100, 108 Hz at 25-150 Hz).
13. **All 53 smell receptor types** (`experiments/odor_channel_survey.py`,
    50 Hz): 17 ignite the storm and 36 barely spread. The antennal lobe is
    bistable: silent or runaway.
14. **Antennal lobe calibration** (`experiments/antennal_lobe_calibration.py`):
    18 settings of receptor output strength, receptor depression and lobe
    depression. **No setting has both zero storms and odors reaching Kenyon
    cells.** Kenyon cells only activate when the lobe runs hot.

### Verdict

- **Smell is not solvable with this model and data.** The antennal lobe,
  lateral horn and mushroom body would need per-pathway parameters fitted
  to physiological recordings, plus the electrical (gap junction) coupling
  that the connectome does not contain. That is a separate modelling project.
  Smell and the senses that enter through the antennal lobe (humidity,
  temperature) are out of scope for now.
- **Everything else is clean.** On the standard brain (`flybrain.setup.build`)
  every non-smell sense (8 taste classes, 7 touch and body classes, ocelli)
  responds and goes quiet when the stimulus stops. Sugar-to-MN9 matches the
  published model.

## Walking command neurons

`experiments/descending_survey.py` (standard brain, 50 Hz, all non-smell
senses): **no sense drives MDN, DNp09, DNa01 or DNa02 above 2 Hz.** Senses do
reach other descending neurons (head bristles reach 100; wind/gravity reaches
DNb06). Two oddities:
- Right-side taste barely spreads, while left-side taste works. That turned
  out to be uneven reconstruction (see Symmetry below), now repaired.
- Ocellar light does nothing visible. Photoreceptors are histaminergic
  (inhibitory), and this brain has no resting activity for inhibition to
  reduce.

`experiments/walking_inputs.py`: the walking neurons **can** be driven. Their
strongest inputs:
- DNp09 (forward): visual projection neurons LC31a (74 Hz) and LC9
- DNa02 (steering): PFL3, the central complex steering output, plus DNa03
  and ascending AN_IPS_GNG_7. (PFL3 first looked one-sided, 14 Hz left and
  0 right with every PFL3 cell driven. On the symmetric brain it is 8/10: the
  one-sidedness was wiring asymmetry, not a turn signal.)
- MDN (backward): lateral accessory lobe neurons LAL160/161 and LAL162

So walking is fed by vision and the central complex (internal heading and
goals), not by taste, touch or temperature. A body for this brain needs
visual input at the level of visual projection neurons, and/or
central-complex drive.

## Symmetry

Goal: a fly whose two sides behave alike, as a real fly's do, before any body
is attached. Code: `flybrain/symmetry.py`; test:
`experiments/taste_symmetry.py`.

**Finding.** The brain as a whole is symmetric (matched cell types differ by
~5-10% in synapse count on average). Many *sensory* classes are not. Labellar
taste is the clearest case: the right taste neurons exist in normal numbers
(141 vs 145) but carry about half the output synapses (sugar median 80 vs
219). Mechanosensory neurons in the same nerve are symmetric, so it is not a
damaged region; the right taste axons are less completely reconstructed.
Other classes are lopsided either way: head bristles (right 0.49x), leg
sense SA_DMT_DMetaN (left 0.13x), hearing (left 0.65x), and more.

Side note: Shiu et al.'s "right" sugar neurons are the ones FlyWire's
annotations call left (opposite side conventions). The published model used
the well-reconstructed side.

**Repair 1, mirror the weaker side** (`mirror_sensory`). For every sensory
class whose sides differ more than 1.5x in output synapses (11 classes, 744
neurons), the weaker side's neurons are replaced by mirror copies of the
stronger side's. Each copy's targets are swapped for their counterparts
across the midline. 99-100% of synapses map (94.5% for one leg class). The
dorsal rim of the eye is left alone: its targets are optic-lobe columns, a
map type labels can't pair.

**Repair 2, pair every cell and average the sides** (`mirror_map`,
`average_sides`). Cell types with one cell per side pair directly (8,936
neurons). Types with 2-10 cells per side are matched one-to-one by wiring
(each cell's connections to already-paired neurons, Hungarian assignment,
two rounds): 26,880 paired neurons in all. Check: matching on outputs alone
and on inputs alone agree on 78% of cells in 2-cell types (chance 50%), 70%
in 3-5 (29%), 54% in 6-10 (14%), 24% in 11-30 (6%), so larger types are
left unpaired. Every connection between two paired neurons is then averaged
with its mirror image (34% of all synapses): a "typical fly" built from both
sides of this one.

Two mistakes along the way, both about how much input a cell gets:
- Mirrored input aimed at a 4-cell type (CB2065) landed on the 2 cells
  labelled on the other side at double strength. That tipped the feeding
  program on one side only (taste pegs drove the feeding motor neuron at 69
  Hz from one side, 16 from the other). Fix: each cell receives what its
  counterpart receives, and input aimed at a cell with no counterpart is
  dropped.
- The first mirror forgot that taste axons also cross the midline (25% of
  synapses were dropped).

**Result** (`taste_symmetry.py`, 50 Hz; "mirror r" = correlation of left- and
right-stimulus responses neuron-for-neuron across the midline, "ratio" =
right/left total response):

| taste class | raw r | raw ratio | repaired r | repaired ratio |
|---|---|---|---|---|
| sugar | 0.61 | 0.04 | 1.00 | 1.00 |
| bitter | - | 0.00 | 1.00 | 1.00 |
| water | - | 0.00 | 1.00 | 1.02 |
| high salt | 0.24 | 0.02 | 1.00 | 0.99 |
| glutamate | 0.84 | 0.83 | 1.00 | 1.00 |
| taste peg | 0.82 | 0.54 | 1.00 | 1.00 |

The feeding motor neuron (MN9) is now crossed symmetrically: left sugar
drives it 30/45 Hz (left/right), right sugar 45/30. Across all senses
(`descending_survey.py`), left and right now match: head bristles 506/508
neurons active (was 528/361), leg sense 253/253 (was 136/251), salt 84/84
(was 110/71). Smaller differences remain where the classes differ by less
than 1.5x (grooming 110/95, mechanical taste pegs 102/134). No new storms;
sugar to MN9 still works.

Both repairs are on by default in `flybrain.setup.build`
(`mirror_sensory=False`, `average_sides=False` turn them off).

## Resting activity ("hum")

Goal: a brain that is never completely silent, as a real fly's is, so that
inhibitory input has activity to reduce. (Photoreceptors release histamine,
which inhibits; with no resting activity, light did nothing visible.) Code:
`Brain(bg_idx=, bg_rate=, bg_kick=)` in `flybrain/fast.py`, `flybrain.setup.hum`.
Each chosen neuron gets Poisson kicks of `bg_kick` mV at `bg_rate` Hz, sampled
as one global event stream (a per-neuron random draw every step would be far
too slow).

**Hum everywhere ignites loops.** At every setting that makes neurons fire at
all (7-32% of neurons, ~0.1-0.5 Hz mean), the same small self-sustaining loop
lights within 1-1.5 s (`experiments/hum_sweep.py --region all`): 16-29 neurons
at 100-200 Hz, including both feeding motor neurons. Only settings firing ~1%
of neurons mostly escape, and not always (1 of 4 seeds ignited at 3 s).
- With the hum on the smell circuits too, their loop (lLN1_bc, item 8)
  ignites from noise alone, no odor needed, and latches the feeding motor
  neuron at 125 Hz. Leaving smell circuits out of the hum is not enough.
- The second loop is a reciprocal excitatory pair, CB0216 (453 synapses each
  way, one spike ~125 mV, 18x threshold), plus lateral horn neurons (LHPV1c2,
  LHPV6o1, LHPV7a2), SLP314, CB0572, CB0807, DNge022, a dopamine neuron and
  the feeding motor neurons. Its members get ~1,500 synapses of outside input,
  so it is a hair trigger, not a closed ring.
- **Clipping huge connections** (`Connectome.clip`, `experiments/clip_sweep.py`)
  does not help until the cap is 60 synapses, where sugar to MN9 is already
  dead (0 Hz): cap 300/200/150/100 leave 16/25-33/30-32/7-24 neurons
  storming. This is general excitability of the lateral horn and feeding
  region, which the model has no inhibition to hold down, not a few
  oversized connections.

**Hum where it is needed.** The hum is restricted to the optic lobes and
central complex (86,092 + 2,875 neurons; 5 Hz x 5 mV, 31% of them fire, 0.4 Hz
mean). Nothing ignites in 8 runs of 10 s (4 seeds x 2 settings), and the
walking command neurons stay at 0 Hz at rest.

**Light now inhibits** (`experiments/hum_checks.py`). Driving the compound-eye
photoreceptors at 50 Hz drops 1,238 of the 1,314 direct targets that were
active at rest from 1.19 to 0.07 Hz (3 rise), recovering to 0.41 Hz after the
light goes off. Without the hum there was nothing to reduce. Light alone does
not drive the walking neurons (MDN, DNp09, DNa01 0 Hz; DNa02 3 Hz). Object
detectors do, as before: LC31a/LC9 at 50 Hz drives DNp09 37 Hz and DNa01
48 Hz with the hum (33/43 without). Sugar to MN9 still works (34 Hz with the
hum, 56 without; same seed, different noise).

**Cost.** The hum keeps ~89,000 neurons permanently in the active list, so
the brain runs about 13x slower than real time (about 60 s per 4.5 s of brain
time on this machine), versus roughly real time without it. Fine for
experiments; too slow for a live creature as is. Options when it matters:
hum a subset, a coarser time step, or a GPU.

**Not solved.** Spontaneous activity in the central brain and feeding region
cannot be added without the loops igniting, so those stay silent at rest.
That is a limit of the model (signs from transmitter labels, point neurons,
no gap junctions, linear synapse sums), the same limit as smell.

## Eyes: can the brain see from photoreceptors?

Goal: render what a body sees into the fly's photoreceptors and let the
connectome do the rest (no shortcut). Code: `flybrain/eye.py` (retina),
`experiments/eye_test.py`. **Verdict: not with this model.**

**Retina.** FlyWire gives about 4,000 R1-6 photoreceptors per eye, each with a
3D position. They form a flat, contiguous sheet (the lamina), so (x, y) is a
usable map of the visual field. R7/R8 positions are scattered (no lattice), so
they get each eye's average brightness. The orientation of the map (which axis
is front-back, which way is up) cannot be checked from the data and is assumed
(see `flybrain/eye.py`); it would decide turn direction, not whether signals
arrive. A bright background (60 Hz) with objects as darker patches, since
photoreceptors release histamine (inhibitory): light suppresses targets,
darkness releases them.

**Result 1, nothing reaches the object detectors** (`eye_test.py`; 9 scenes:
lights off, static dark disks ahead / left / right / above, a looming disk,
disks crossing both ways). LC neurons stay at 0.29 Hz in every scene; MDN and
DNp09 never move; DNa01/DNa02 stay at their resting 0-5 Hz.

**Where the signal dies** (`bright` / `dark` / `bright` again, whole field):
- Lamina responds: L1-L3 go from 0.13 to 0.33 Hz in the dark, back to 0.13-0.15.
- Everything downstream is flat at about 0.35 Hz, which is the hum's own
  firing: Mi1, Mi4, Tm1-4, T4a-d, T5a-d, LC types, within +-0.05 Hz.
- Stronger hum (20-100 Hz x 3-5 mV) raises baselines to 3-13 Hz and L1 still
  doubles in the dark (2.4 to 4.6), but Mi/Tm/T4/LC do not move; it also starts
  loops igniting at rest (38-220 neurons above 100 Hz).

**Result 2, graded lamina and medulla.** Lamina monopolar cells and most
medulla cells are non-spiking in flies. The simulator has a graded-neuron
mode (used for APL); with it:
- graded lamina only (8,663 neurons, beta 10 Hz/mV): stable, L1 1.9 to 5.3 Hz
  equivalent in the dark, Tm3 5.7 to 4.3, but T4, T5 and LC stay flat (0.3 Hz);
- graded lamina plus medulla intrinsic cells (66,641 neurons): **explodes**
  (Hz-equivalents in the millions, thousands of neurons above 100 Hz, ~100x
  slower than real time). Excitatory graded loops have no ceiling; an `rmax`
  cap would only bound the runaway.

**Why.** A spiking point neuron fed by counts of synapses does not turn a ~2 Hz
change in a lamina cell into a change in the next stage; the real pathway
relies on graded, calibrated transmission. This matches the published
connectome-constrained model of the fly optic lobe (Lappalainen et al., Nature
2024): it fixed the real connectivity but had to *train* the unknown neuron
and synapse properties on motion tasks before ON/OFF channels and direction
selectivity appeared (https://github.com/TuragaLab/flyvis). Reproducing that
here is a separate modelling project (training, PyTorch, probably a GPU), and
their model covers the motion pathway, not the lobula columnar (LC) neurons
that feed the walking neurons.

**What to do instead.** Feed the body's vision in at the level of the
visual projection neurons, as the earlier survey suggested: object-detecting LC
types, driven directly by the 2D world's own feature detectors (looming,
object position). The brain behind that is unmodified. See the next section.

## Steering from the object-detecting neurons (LC)

`experiments/lc_steering.py`: standard brain (symmetric sides, vision hum),
one LC type on one side driven at 50 Hz for 500 ms, mean Hz of the walking
command neurons. "Turn" = right minus left. **One-sided LC drive steers, and
left and right are mirror images:**

| driven (left / right) | forward DNp09 | steering DNa01 turn | steering DNa02 turn |
|---|---|---|---|
| LC6 | none | +34 / -38 | +26 / -30 |
| LC17 | none | +30 / -34 | +24 / -38 |
| LC18 | none | +36 / -32 | +24 / -18 |
| LC4 | none | +4 / -6 | +2 / -6 |
| LPLC2 | none | +14 / -16 | +12 / -14 |
| LC9 | same side, 10 / 62 Hz | +36 / -60 | -12 / +26 |
| LC31a | same side, 70 / 72 Hz | +26 / -24 | -8 / +6 |
| LC10a | none | 0 / 0 | -78 / +10 (one DNa02 only) |

- Left-side LC6, LC17 and LC18 fire the right-side steering neurons, and the
  reverse. In flies DNa01 fires on the side toward which the fly turns, so
  these types turn the fly away from the side that sees something.
- LC9 and LC31a drive DNp09 (forward walking) on the same side, at 62-72 Hz,
  with steering on top. MDN (backward) stays at 0-2 Hz for every LC type.
- No storm: 0.2-0.7 s after the drive stops, no neuron is above 100 Hz (the
  ~15,500 still firing are the hum). Tens of neurons exceed 100 Hz *during*
  the drive (10 for LC6, 45 for LC17), all unlabelled central neurons.
- The earlier one-sidedness of PFL3 was wiring asymmetry. Steering now has
  an interface that is symmetric by construction.

**Interface for a body.** A 2D body computes its own feature detectors and
drives LC types per side: an object to the left raises left LC6/LC17/LC18
(turn away) and LC9/LC31a (go forward); reading DNa01/DNa02 right-minus-left
gives the turn command and DNp09 gives forward speed. This is a shortcut: the
mapping from image to LC activity is ours, not the eye's (see the previous
section). The brain behind it is unmodified.

## Speed

The brain ran about 11-15x slower than real time whenever a cascade was
active, even without the hum (4 LC types driven: 78,000 neurons on the active
list). Cause: a neuron stayed on the active list until its residual voltage
decayed below 0.001 mV, about 140 ms after the last input, and each active
neuron costs ~10-14 ns per step.

**Lazy updating** (`Brain(..., lazy=True)`, default; `flybrain/fast.py`).
The per-step update is linear between events, so a neuron that cannot reach
threshold by itself does not need stepping. The rule: if
`max(v - rest, 0) + max(g, 0) * kmax < 0.99 * (v_th - rest)` (kmax = peak of the
synaptic response kernel) the neuron leaves the active list, and its (v, g)
are advanced in closed form (two `exp` calls) the next time it receives input.
Exact, not an approximation. Graded neurons and adaptation use the old rule.
- **Same output, bit for bit.** Spike counts and per-neuron rates are
  identical to the old kernel in three cases (LC6+LC9 with central-complex
  hum, sugar without hum, LC6+LC9 with the vision hum), 26,798 / 10,495 /
  60,150 spikes. `Brain.voltages()` matches the old voltages to within the old
  rule's 0.001 mV tolerance.
- **Speed** (`experiments/speed_check.py`; seconds of wall clock per second of
  brain time; timings on this shared machine vary by ~50%):

| load | before | after |
|---|---|---|
| idle (nothing driven) | ~1 | 0.01 |
| LC6 left, 50 Hz | ~8 | 0.34 |
| LC6+LC9 left, central-complex hum | 8.4 | 0.8-1.1 |
| LC6+LC9 left, vision hum (97,000 neurons kept active before) | 13.6 | 1.3-1.8 |
| 4 LC types both sides, 50 Hz (82,000 spikes/s) | 11 | 1.8-2.2 |
| sugar (heavy relay) | 2.5 | 3.3-4.5 |

Cost is now ~55-90 ns per synaptic event (random memory access), so it scales
with spikes, not with how many neurons were touched: light drive is faster
than real time, a very heavy drive is ~2x slower. The vision hum is no longer
a speed problem, but it is also no longer needed, since vision enters at the LC
neurons. Tried and dropped: a decay lookup table instead of `exp` (no gain,
within timing noise). Further options if needed: renumber neurons for cache
locality, float32 state, a coarser time step.

## A creature in a world (closed loop)

`flybrain/creature.py` is the body interface; `experiments/closed_loop.py`
runs a 2D creature through scenes with the unmodified brain.

**Interface.** The body drives LC (object-detector) neuron groups per side
(`Creature.sense`), and reads four numbers back (`Creature.tick`): `forward`
(DNp09), `turn` (right minus left of DNa01+DNa02, positive = right), `back`
(MDN), `feed` (feeding motor neurons). Everything on the body side is ours.
In the demo: speed = DNp09, turning = the DNa01/DNa02 difference; objects in
view drive the LC types of the side they are on in proportion to angular
size; sugar within reach drives the sugar taste neurons. The brain does not
know what a threat or food is: which neurons an object drives is our choice
(threat: LC6/17/18 steering away plus LC9/31a forward; food: LC10a, whose
driven side turns toward it, plus LC31a forward).

**First run exposed an asymmetry the symmetry repair had missed.** Food on
the left was reached and eaten (feeding neuron 23 Hz); food on the right was
not (0.2 Hz). Cause: types with more than 10 cells per side (LC types, 60-200
cells) were never paired or averaged. LC9 to DNp09 was 385 synapses on the
left and 866 on the right; LC10a drove its left steering neuron at 78 Hz and
its right at 10.

**Fix: population averaging** (`flybrain/symmetry.py`, part of
`average_sides`). For each such type and each paired neuron, the total input
from the left cells onto it is averaged with the right cells' total onto its
mirror twin (ipsilateral and contralateral separately), by scaling the
individual synapse counts; the same for inputs onto the type. LC9 to DNp09 is
now 625 on both sides. Build time rose from ~30 s to ~75 s.

**Result** (4 seeds each, 15 s, mirrored world = left and right swapped):

| scene | normal | mirrored |
|---|---|---|
| threat: final y (+ = left; threat starts on the left) | -22.8 -25.7 -23.4 -25.9 | +23.0 +23.2 +24.5 +23.4 |
| threat: mean turn (+ = right) | +5.7 +4.0 +5.4 +4.2 | -4.9 -5.2 -3.8 -4.6 |
| food: closest approach | 1.1 0.3 0.6 0.1 | 0.1 1.1 0.3 0.3 |
| food: feeding neuron (Hz) | 47.6 | 47.4 |

- It turns away from a threat, in both worlds, in every seed; the threat
  (speed 3) still catches it every time (mean forward speed 1.7-1.8): the
  creature is slow, not lost.
- It approaches food and eats it, in both worlds, in every seed.
- In an empty world it does nothing at all: the walking neurons have no
  resting drive, and the hum is not in them (it ignites loops outside the
  optic lobes and central complex). Anything that makes it move on its own
  (exploring, hunger) has to come from the body or the central complex.

Updated LC steering table after population averaging (`lc_steering.py`;
left / right driven; turn = right minus left): LC6 DNa01 +42 / -42, LC17
+22 / -28, LC18 +34 / -38, LC9 forward 44 / 32 Hz, LC31a forward 72 / 72,
LC10a DNa02 -48 / +30 (turns toward the driven side), LPLC2 +14 / -14.
The earlier table (before averaging) had LC10a at -78 / +10 and LC9 forward
at 10 / 62.

## Teaching it, and where the project stopped

Added a switchable learning layer (plastic LC -> command-neuron connections, reward-gated with an eligibility trace and forgetting) and a hunger-driven explore drive (`experiments/learning_task.py`, `flybrain/learning.py`).

Result: no clear, specific acquisition. Early runs saturated every gain near 1.0 (the creature approached everything). After retuning, saturation was gone, but the preference for the rewarded object kind stayed within noise (for example 0.49 before vs 0.58 after training on X, with only 1-76 contacts per seed). A fourth run with a direct probe was stopped before finishing, so there is no result from it. The explore/hunger behaviour was not verified separately.

Decision: the experiment was ended here. What worked: symmetry repair, resting activity in the optic lobes and central complex, a fast lazy-update simulator, and a mirror-symmetric closed loop (threat avoidance, food approach). What did not: vision from photoreceptors, smell, and learning. The fly connectome is an interesting research object but not an efficient base for a desktop pet, and the return beyond the experiment itself is small.
