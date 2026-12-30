# ProjectArivu

**Development plan · 30 December 2026 · Proposed design**

Can an agent discover how to feed itself using only what it sees, hears and senses about its energy? Build a small Python world where we can watch it try, change the world around it and measure what it learned.

The first release is a reproducible experiment on a 16 GB laptop. This document describes work to implement. All performance figures below are proposed targets. No training result is assumed.

## 1. Define the first experiment

Start with one agent, one fruit tree, one rock and an enclosed room. When the agent bumps into a ready tree, an apple falls nearby. The agent must move to the apple to consume it. Hunger gives the agent a reason to explore. A separate pickup makes it possible to test whether the agent learns a sequence of actions.

**First success** means the agent gathers more food than a random controller in rooms it has never seen during training. Moving the tree, changing its appearance and silencing its sound will help reveal which cues the agent uses.

### Commitments

- **Zero acquired knowledge at birth.** Start each independent run with random weights, empty memory and no demonstrations. Motor wiring, sensory format, learning rules and energy needs are built in. Record these assumptions in every experiment.
- **Language-independent inputs.** Accept raw RGB frames and audio samples, including unfamiliar sounds. Require no words, transcripts, object labels, pretrained models or external AI services.
- **Learn movement.** Expose unnamed motor channels. The agent discovers their effects through action and observation. Keep the mapping stable throughout one lifetime.
- **Continuous learning.** Update while the simulation runs. Save enough state to resume after a restart. Keep real experience separate from imagined outcomes.
- **Scope.** Defer touch, explicit body-position sensors, emotion, self-awareness, reproduction and physical robotics. The simulator handles collisions internally. It sends no contact flag.
- **Hardware.** Use the laptop alone for the first release. Keep the camera-less ESP32-S3 available for later experiments.

## 2. System architecture

The simulator owns physical rules. The brain receives a narrow sensory interface. A separate observer can inspect the full world for debugging and scoring.

```mermaid
flowchart TD
    W[2D world and physics] --> S[Camera, microphone and energy meter]
    S --> O[Timed observation]
    O --> B[Learning agent]
    B --> A[Motor channels]
    A --> W
    W --> E[Evaluation and event log]
    B --> D[Observer dashboard]
    E --> D
    B <--> C[Replay and checkpoints]
```

**Boundary rule.** Only the runner can access both the world and the agent. The agent never imports the world, dashboard or scoring modules. Coordinates, object identities, collision events, distances, cooldowns and map seeds stay on the simulator side. Render the agent's camera before drawing any dashboard overlays.

### Proposed Python stack

| Area | Starting choice | Responsibility |
|---|---|---|
| Runtime | Python 3.11, virtual environment | Reproducible CLI and configuration |
| Simulation | NumPy, simple circle and wall collisions | Fixed steps, seeded layouts and off-screen frames |
| Display | Pygame | Optional live view, controls and audio playback |
| Learning | PyTorch on CPU | Small encoders, action values and prediction |
| Storage | NumPy arrays, JSON, PyTorch checkpoints | Bounded experience, metrics and resume |
| Tests | pytest | World rules, sensory boundary and learning experiments |

Keep the physics simple until the experiment requires forces or joints. Run training without opening a display or audio device. Pin dependency versions after a clean installation and smoke test on the target laptop.

## 3. World and body specification

Start with the following adjustable defaults in `configs/nursery.toml`. Tune on development maps only.

| Parameter | Initial value |
|---|---|
| Room | 320 × 320 world units, solid outer walls |
| Agent, tree, rock, apple radii | 6, 14, 12 and 4 units |
| Simulation | 10 decisions per simulated second, 4 physics substeps per decision |
| Motors | Four anonymous channels, one active at a time, plus rest |
| Motion | One channel moves 4 units per decision in one cardinal direction |
| Vision | 64 × 64 RGB, agent-centred, fixed orientation, 160-unit square view |
| Audio | 16 kHz mono, 1,600 samples per decision |
| Energy | Start at 100, cap at 100, lose 0.05 per decision plus 0.02 when moving |
| Fruit | Restore up to 25 energy, one active apple per tree |
| Tree cooldown | 50 decisions after a successful drop |
| Episode | End at zero energy or truncate at 2,000 decisions |

### Implement the tree interaction precisely

1. Generate non-overlapping objects and a reachable starting position. Reject layouts where the agent cannot reach the tree or the fruit landing area.
2. Detect a new contact when the body moves into a tree from outside. Resolve the collision and emit a short sound. Sustained pressure against the tree produces a single hit. The agent must separate before another hit counts.
3. If ready, show an apple falling for three decisions. Choose a valid landing point 30–40 units from the trunk centre. Check walls, obstacles and separation from the agent. Defer the drop if no point is available. Start cooldown only on a successful spawn.
4. When the agent overlaps a landed apple, remove it and restore energy. Log the actual gain, including any cap. A full agent can waste fruit.
5. Apply costs and pickup before checking for exhaustion. Reset the body and world at episode end. Retain the learned weights and replay across episodes. Only an explicit fresh run clears acquired knowledge.

**Reward** is the change in normalised energy over the transition, measured before reset. A tree hit, sound, approach or fruit drop supplies no bonus. Never include the reset to full energy in the reward. Track wasted fruit because capped energy can make early success hard to detect.

## 4. Sensory and motor contracts

| Signal | Shape and type | Meaning |
|---|---|---|
| `rgb` | `uint8[64,64,3]` | Unlabelled camera pixels |
| `pcm` | `int16[1600]` | Latest 100 ms of mono sound, zeros for silence |
| `energy` | `float32[1]` | Internal energy divided by 100 |
| `action` | Integer 0–4 | Rest or one of four motor outputs |

The runner tracks step IDs and episode boundaries outside the neural input. Each action produces exactly one new observation. Mix simulated sound events into a continuous sample buffer, preserving any tail across decisions. Keep audio generation independent of speaker playback. A muted laptop must still produce identical training inputs.

Use a seeded motor permutation per fresh agent. A resumed agent keeps its wiring. Changing the permutation during testing is a separate adaptation experiment.

### One learning step

```mermaid
sequenceDiagram
    participant B as Brain
    participant R as Runner
    participant W as World
    participant M as Replay
    R->>B: Current pixels, audio and energy
    B->>R: Chosen motor output
    R->>W: Advance one decision
    W->>R: Next observation and end flags
    R->>R: Compute energy change before reset
    R->>M: Store real transition
    M->>B: Sample training batch
    B->>B: Update weights on training steps
```

At true exhaustion, stop estimating future reward. At a time limit, use the last pre-reset observation for the value estimate. Never join frames across episode boundaries. Reset short-term context at both boundaries.

## 5. Learning design

### First controller

Start with a random policy and a rest-only policy. Both provide baselines. Then train a small Double DQN, which learns the expected future return of each motor choice. Compare on the same held-out maps and motor wiring. Use the same energy rules for all controllers.

```mermaid
flowchart TD
    I[Four RGB frames] --> V[Small 2D convolutional encoder]
    S[Recent audio] --> A[Small 1D convolutional encoder]
    V --> F[Combined features]
    A --> F
    H[Energy] --> F
    F --> Q[Five action values]
    Q --> P[Explore or choose highest value]
    F --> M[Later prediction model]
    P --> M
    M --> N[Predicted sensory changes]
```

- Scale RGB to 0–1 and audio to approximately −1 to 1 when sampling a batch. Keep stored observations in their original integer formats.
- Stack the latest four decisions for motion and short sound history. Pad missing history at birth with copies of the first frame and silence for earlier audio.
- Begin with three strided visual convolution layers of 16, 32 and 32 channels. Use two strided audio convolution layers of 8 and 16 channels. Pool into compact vectors, concatenate energy and use a 128-unit hidden layer before five action values.
- Start with discount 0.99, Adam learning rate 0.0003, Huber loss, batch size 32 and gradient norm limit 10. Start training after 2,000 random decisions. Update every four decisions and copy weights to the target network every 1,000 updates.
- Reduce random exploration from 100% to 10% over 50,000 decisions. Disable exploration and gradient updates for scored evaluation. These are trial settings, subject to measurement.

### Reduce difficulty without leaking answers

A stationary agent may conserve energy better than an unsuccessful explorer. Before tuning the network, measure how often random movement produces a pickup. If fewer than 10 of 100 development episodes contain a pickup, simplify the layout.

| Training stage | Environment change | Question |
|---|---|---|
| A | Small room with a loose apple nearby | Can it move toward visible food? |
| B | One tree nearby, clear landing area | Can it trigger a drop and collect food? |
| C | Random starts, tree and rock positions | Can it repeat the behaviour across layouts? |
| D | Larger rooms, different colours and unrelated sounds | Which cues survive changes? |

Advance after the trained policy beats both baselines on development maps twice in succession. Preserve a separate run starting directly at stage C to measure the effect of the curriculum. Record stage changes. Avoid adding direction hints, labels or reward for approaching a tree.

### Common sense, memory and imagination

| Original idea | First implementation | Later experiment |
|---|---|---|
| Recent memory | Four observations and a bounded replay buffer | Recurrent state for longer sequences |
| Common sense | Patterns encoded in learned weights | Measure transfer to novel object combinations |
| Thoughts and pictures | Save before and after frames for inspection | Predict the next frame for several possible actions |
| Surprise | Log prediction errors once a predictor exists | Test exploration driven by improvement in prediction |

For imagination, train a separate model on real transitions to predict the next visual features, sound and energy change conditioned on an action. Decode a small image for the dashboard. Compare with a baseline that repeats the previous frame, especially on moving objects. Show predicted and observed outcomes side by side. Keep simulated predictions out of real replay. Start with one step before trying longer imagined sequences.

## 6. Persistence and laptop budget

Store each observation once in a circular buffer. Reconstruct history by index. Store episode boundaries, action, reward and both end flags. Protect incomplete sequences at the write cursor and after wraparound.

| Resource | Initial budget |
|---|---|
| RGB per observation | 12,288 bytes |
| Audio per observation | 3,200 bytes |
| 10,000 observations | About 148 MiB of raw RGB and audio |
| 50,000 observations | About 739 MiB of raw RGB and audio |
| Total process memory | Aim below 4 GiB on the 16 GB laptop |
| Disk retention | Keep two recent complete snapshots plus a compact best model |

Begin with 10,000 observations. Increase capacity only after profiling. Avoid storing duplicate next frames or full training videos. Record peak memory, decisions per second, updates per second and disk use. Estimate training time from measured throughput with updates enabled. At 25 decisions per second, 100,000 decisions would take about 67 minutes excluding evaluation and saves.

Save every 5,000 decisions and on clean shutdown. Write a new temporary snapshot, verify it, then switch the latest pointer. Preserve the previous snapshot if interrupted.

A complete snapshot includes online and target weights, optimizer, counters, exploration schedule, replay contents and cursor, pending audio, motor mapping, recent history, world state, random generator states, configuration and schema version. A compact inference export cannot resume training.

## 7. Repository and run interface

Proposed structure for a new repository. Keep this plan at its root.

```text
plan.md
pyproject.toml
configs/nursery.toml
src/projectarivu/
    __main__.py
    contracts.py
    runner.py
    world/
        nursery.py
        physics.py
        sensors.py
    brain/
        encoders.py
        policy.py
        replay.py
        learner.py
        predictor.py
    adapters/
        simulated.py
    checkpoint.py
    evaluate.py
    dashboard.py
tests/
    test_world.py
    test_contracts.py
    test_replay.py
    test_resume.py
    test_evaluation.py
runs/                       # Local outputs, excluded from Git
```

### Target CLI after implementation

```bash
python -m venv .venv
# Activate the environment before installing the project.
python -m pip install -e ".[dev]"
python -m pytest -q
python -m projectarivu watch --policy random --seed 7
python -m projectarivu train --config configs/nursery.toml --run runs/a01 --seed 7 --steps 100000 --headless
python -m projectarivu resume --run runs/a01 --steps 50000
python -m projectarivu evaluate --run runs/a01 --split test --episodes 100
```

Make `--steps` mean additional decisions. Reject reuse of an existing training directory unless resuming. Save resolved configuration, dependency versions, seeds and source revision with each run.

## 8. Observer dashboard

Show a large overhead map beside the exact low-resolution image received by the agent. Include the audio waveform, energy, chosen output, action values, episode count, simulated age, pickup count and memory use. Label privileged information as observer-only.

Provide pause, single step, speed control, save and resume. Allow moving a tree, adding an obstacle and injecting arbitrary WAV audio or an image into the room. Log edits with step numbers. Exclude manually edited sessions from benchmark results. Changing display speed must never change the physics timestep.

For a sound experiment, pair an unfamiliar sound with a fruit drop, then play it without fruit. Compare the next few movements against silent trials and an unrelated sound. A reaction alone does not establish word comprehension.

## 9. Verification and release gates

### Automated tests

- [ ] Same seed and motor sequence reproduce the same frames, audio, energy and events on the same runtime.
- [ ] Observations contain exactly the three allowed fields. Changing observer overlays has no effect on them.
- [ ] Contact, cooldown, release and re-entry produce the intended number of drops. Walls and rocks never produce food.
- [ ] Picking up one apple restores energy once. Energy never exceeds the cap. Reset cannot create reward.
- [ ] Audio spans decision boundaries correctly. Displayed and headless runs agree.
- [ ] Replay never crosses resets or overwritten data. Training produces finite losses and changes weights.
- [ ] Save and resume match an uninterrupted deterministic CPU run for the next 100 decisions.
- [ ] Evaluation leaves training weights, replay, schedules and random state untouched.

### Measure learning

Use separate sets of layout seeds for training, tuning and final testing. Reserve 100 test layouts before development. Run five independent training seeds. For each seed evaluate the frozen model, random policy and rest policy on all 100 layouts with matched starting conditions. Report each seed separately and the median across seeds.

| Metric | What it checks |
|---|---|
| Percentage of episodes with a pickup | Ability to complete the sequence |
| Energy actually restored per 1,000 decisions | Useful food collection despite energy caps |
| Decisions to first pickup | Search efficiency, counting failures at the episode limit |
| Drops followed by pickup within 50 decisions | Whether the agent exploits the drop |
| Survival duration and truncation rate | Whether energy management improves |
| Performance with muted or shuffled audio | Whether sound contributes to behaviour |

**Proposed V0.1 gate.** On stage C test layouts, at least four of five trained agents should beat both baselines by 20 percentage points in pickup success and restore more energy per 1,000 decisions. Run the automated tests and a one-hour stability check within the memory budget. Report failures openly. A successful gate shows food-seeking behaviour in this world. It does not establish general intelligence or causal understanding.

After the primary test, move the tree, recolour it, swap its location with the rock and disable fruit production in separate trials. Keep the policy frozen for transfer tests. Use a copy with learning enabled to measure adaptation.

## 10. Implementation backlog

| Order | Deliverable | Done when |
|---|---|---|
| 1 | Contracts, seeded world and scripted test actions | A controlled trajectory hits the tree, collects an apple and verifies the energy trace |
| 2 | Raw vision, audio and random motor control | Both sensory streams replay identically with the same seed |
| 3 | Headless runner, baselines and minimal viewer | A 100-episode baseline report and CPU profile are saved |
| 4 | Replay, neural controller and training loop | Stage A beats the baselines on development layouts |
| 5 | Persistence and continuous operation | Resume test and bounded-memory soak test pass |
| 6 | Full tree task and dashboard | Stage C evaluation is reproducible and the V0.1 gate is scored |
| 7 | Dynamic media and prediction | Controlled sound trials and predicted-versus-actual frames are available |
| 8 | Optional physical interaction | A separate adapter can replace one simulated input or output without changing brain code |

**Start with item 1.** Place the agent near a ready tree. Drive it into the trunk with a scripted motor sequence in a test fixture, wait for the apple to land, then collect it. Assert that the hit costs energy and only pickup restores it. Keep the script outside the training pipeline. This test isolates mistakes in the world before the agent has to learn anything.

## 11. Later hardware experiment

Keep the first release fully virtual. Later, if the ESP32-S3 board has a programmable LED and the laptop has a webcam, route a motor channel over USB to the LED and capture the visual change through the camera. The laptop continues training. Log signal latency and compare with a disconnected control. No robot or board-mounted camera is required for this experiment.

Enable live cameras and microphones only by explicit selection. Keep media local and make raw recording opt-in. Use separate runs for physical inputs because live timing and noise change the experiment. Introduce touch only after measuring the vision-and-audio baseline.
