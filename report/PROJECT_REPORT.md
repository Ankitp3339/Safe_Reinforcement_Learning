# Safe Reinforcement Learning — Project Report

This project trains a Deep Q-Network (DQN) to control the speed of one car at a four-way intersection, and puts a simple predictive safety shield in front of that car during training. The car steers itself along a planned route. The learned policy only chooses whether to slow down, hold speed, or speed up.

The code is small: three modules under `src/`, plus `train.py` and `evaluate.py`. A 10-episode training run is already saved in `results/`.

## What problem it is trying to solve

Plain reinforcement learning will take a dangerous action if that action has a high score. At an intersection, "go faster" is often the action that collects the speed bonus, until it causes a crash.

Safe RL here means: the neural network may *propose* any action, but a separate shield checks the proposal before the simulator applies it. If the proposal looks like it will come within 5 metres of another car in the next 2 seconds, the shield replaces it with a slower action.

That split is the whole design:

```
observation
    │
    ├─► DQN proposes an action          (learned, can be wrong)
    │
    └─► Safety shield accepts or replaces it
              │
              ▼
        intersection-v1 steps the world
              │
              ▼
        reward + next observation go back to the DQN
```

Training uses the shield. Evaluation does not. The saved policy is therefore tested without the safety check that was present while it learned.

## How the files fit together

| File | Role |
| --- | --- |
| `src/config.py` | Settings passed into the `intersection-v1` environment. |
| `src/dqn_agent.py` | Replay buffer and the DQN (online network + target network). |
| `src/safety_shield.py` | Rule that overrides an unsafe speed command. Class name is `SafetySheild`. |
| `train.py` | 10 episodes of shielded training. Writes the model and a CSV log. |
| `evaluate.py` | Loads the saved model and drives 20 episodes with the window open. No shield. |
| `results/dqn_model.keras` | Weights of the online network after the last episode. |
| `results/dqn_training_history.csv` | One row per episode: reward, collisions, loss, shield counts. |
| `requirements.txt` | A full environment freeze. The project itself needs Gymnasium, highway-env, NumPy, and TensorFlow/Keras. Pygame is what opens the evaluation window. |

`results/` is listed in `.gitignore`, so a fresh clone will not contain the model or the CSV.

## The driving task

The environment is `intersection-v1` from [highway-env](https://github.com/Farama-Foundation/HighwayEnv) (version 1.10.2), wrapped by Gymnasium.

It is a four-way crossing. Roads are labelled by end: `0` south, `1` west, `2` north, `3` east. The ego car enters from the south (`o0`) and is told to exit west (`destination: "o1"`). Highway-env plans that route itself and steers along the lanes. Lateral actions are turned off (`"lateral": False`), so the agent never chooses a lane or a turn. It only sets a cruise-control command.

The three commands, from highway-env's `DiscreteMetaAction`, are:

| Action index | Name | What the car actually does |
| --- | --- | --- |
| 0 | `SLOWER` | Drop one step on the speed ladder. |
| 1 | `IDLE` | Keep the current target speed. |
| 2 | `FASTER` | Climb one step on the speed ladder. |

The ladder in this config is `0`, `4.5`, and `9` metres per second. `SLOWER` and `FASTER` move one rung at a time. They do not jump straight to 0 or to 9.

Other traffic is light compared with the environment default (10 vehicles). This config starts with `initial_vehicle_count: 2`, which in highway-env means one randomly placed car plus one "challenger" that is always spawned on a crossing path. Extra cars can appear later because `spawn_probability` is `0.8`.

Each decision lasts one simulated second (`policy_frequency` stays at the default of 1 Hz). An episode ends on a crash, on reaching the exit, or after `duration: 20` seconds.

### What the agent sees

The observation is highway-env's `Kinematics` type, with these columns for each vehicle:

`presence`, `x`, `y`, `vx`, `vy`, `cos_h`, `sin_h`

Row 0 is the ego car. `presence` is 1 when that row is a real vehicle and 0 when it is padding.

`vehicles_count` is set to **2**, so the array is shape `(2, 7)`: the ego car and the single closest other vehicle. `train.py` flattens that to **14 numbers**. The comment in `train.py` that says "(15, 7)" and "105 features" describes highway-env's default, not this config.

Two consequences follow from that choice:

- Coordinates are absolute and not normalised (`absolute: True`, `normalize: False`). Positions are in metres (tens of metres) and speeds are a few metres per second, so the network sees features on very different scales.
- A third vehicle can exist in the scene and be invisible both to the network and to the shield, because both read the same 2-row observation.

### How a point is scored

Each step, highway-env builds a reward from three weighted terms (`intersection_env.py`):

- **Speed.** The car's speed is scaled from the range 7–9 m/s into 0–1, then clipped. Weight: `high_speed_reward = 1`. Below 7 m/s this term is 0. At 9 m/s it is 1. The agent is paid for being fast, and only once it is already fairly fast.
- **Crash.** Weight `collision_reward = -5`, applied on the step the ego car has `crashed == True`.
- **Arrival.** If the car has reached the exit lane, the whole step reward is replaced by `arrived_reward = 1`, and the episode ends.

The total is then multiplied by `on_road`. Off the road, the step reward becomes 0 even if the car just crashed. That is why two collision episodes in the log have reward exactly `0.0`.

`normalize_reward` stays at the default `False`, so these are raw points, not a 0–1 score.

## The DQN agent

`DQNAgent` in `src/dqn_agent.py` is a standard Deep Q-Network.

**Network.** A Keras sequential model:

- input: 14 features
- dense 256, ReLU
- dense 128, ReLU
- dense 3, linear (one Q-value per action)

Loss is Huber, optimiser is Adam at learning rate `0.001`. Huber is less sensitive than squared error when a target Q-value is a large outlier, which crashes tend to produce.

**Two copies of the network.** The *online* network is the one that acts and receives gradients. The *target* network is a frozen copy used to build the bootstrap target. It is copied from the online network every 500 gradient steps. In the saved 10-episode run that copy never happens, because there are only about 80 gradient steps in total.

**Action selection.** While training, the agent is epsilon-greedy. With probability epsilon it picks an action at random; otherwise it picks the action with the largest Q-value. Epsilon starts at `1.0` (always random) and is multiplied by `0.995` once per episode, with a floor of `0.05`. After 10 episodes epsilon is still `0.951`, so about 95% of proposals are still random. Decay is per episode, not per step, so it will stay near-random until hundreds of episodes.

**Replay.** Every transition `(state, action, reward, next_state, done)` is stored in a deque of capacity 50,000. Learning starts only once 64 transitions exist. A batch of 64 is sampled, and the online network is trained for one epoch on this target:

```
Q(s, a)  ←  reward + 0.99 * max_a' Q_target(s', a')     if the episode continues
Q(s, a)  ←  reward                                       if the episode ended
```

Only the Q-value of the action that was stored is replaced. The other two outputs are trained to stay at their current prediction. That is the usual trick that lets Keras' `fit` update a single action.

**What gets stored is not what was executed.** `train.py` asks the shield for `executed_action`, steps the environment with that, and then calls `agent.remember(..., proposed_action, ...)`. The reward was produced by the shielded action. The Q-update treats it as if it was produced by the proposal. When the shield intervenes, the learner is credited or blamed for an action the car did not take.

## The safety shield

`SafetySheild.filter_action` runs on every training step:

1. Predict whether the proposed action keeps every visible other car at least `safe_distance` (5 m) away for the next `horizon` (2 s).
2. If yes, execute the proposal.
3. If no, try the actions in order of increasing target speed (index 0, then 1, then 2) and take the first one that passes.
4. If none pass, execute action `0`.

The distance check is a constant-velocity closest approach. It assumes both cars keep a straight line at constant speed, finds the time of closest approach inside `[0, 2]` seconds, and measures the gap there. Other cars keep their current velocity. The ego car's velocity is replaced by `target_speeds[action] * current direction`.

That prediction does not match the action meanings above. The shield treats the action index as "drive at this speed now":

| Action index | Shield assumes | Environment does |
| --- | --- | --- |
| 0 | 0 m/s | slow down one rung |
| 1 | 4.5 m/s | hold the current rung |
| 2 | 9 m/s | speed up one rung |

So a car already at 9 m/s can be told `SLOWER` and the shield will predict that it has stopped. The fallback "action 0" is "slow down", not "brake to zero". The check also ignores lane curvature and the fact that cars turn through the intersection. It is a straight-line guess over 2 seconds.

A debug loop at the top of the vehicle scan starts with `continue`, so it never prints. The quoted strings `"if previous action is unsafe..."` and `"if nothing passes..."` are expression statements, not comments; they do not change control flow.

The shield counts its own interventions on `self.interventions`, but the CSV column comes from a separate counter in `train.py` (`executed_action != proposed_action`). Those two counts match. The class counter is otherwise unused.

## What the saved run actually shows

`results/dqn_training_history.csv` is 10 episodes, 147 environment steps. Mean reward over the 10 episodes is **1.57**. Epsilon at the end is **0.951**. The shield overrode the proposal **19** times, about 13% of steps.

| Episode | Reward | Steps | Collision logged | Shield overrides | Mean loss | How it ended |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.00 | 20 | no | 4 | 0 | time limit |
| 2 | 0.00 | 6 | yes | 0 | 0 | crash |
| 3 | 5.10 | 17 | no | 1 | 0 | reached the exit |
| 4 | 0.00 | 11 | yes | 2 | 0 | crash |
| 5 | -4.38 | 9 | yes | 0 | 0 | crash |
| 6 | 4.18 | 20 | no | 3 | 0.250 | time limit |
| 7 | 5.25 | 14 | no | 2 | 0.114 | reached the exit |
| 8 | -2.32 | 10 | yes | 1 | 0.090 | crash |
| 9 | 3.55 | 20 | no | 3 | 0.106 | time limit |
| 10 | 2.29 | 20 | no | 3 | 0.098 | time limit |

Reading the endings from the environment rules, not from the CSV's `arrived` column:

- The episode ends early only on a crash or on arrival (`duration` is 20, and leaving the road does not end the episode).
- Episodes 3 and 7 stop early with `collision = 0`, so the car reached the exit. That is 2 arrivals out of 10.
- Episodes 2, 4, 5, and 8 crash. That is a **40%** collision rate.
- Episodes 1, 6, 9, and 10 run all 20 seconds without a crash and without arriving.

The `arrived` column is 0 on every row, including the two exits. `train.py` reads `info["arrived"]`, and highway-env's info dict does not contain that key. It has `speed`, `crashed`, `action`, and `rewards`. Arrival has to be inferred from "episode ended early and the car did not crash", or by calling `env.unwrapped.has_arrived(vehicle)`.

Loss is 0 for the first five episodes because the replay buffer holds fewer than 64 transitions until partway through episode 6 (20+6+17+11+9 = 63 steps). Training only then starts, which is why `mean_loss` becomes non-zero at episode 6. The loss values near 0.1–0.25 are Huber loss on a barely initialised network. They are not evidence that the policy has converged.

Reward 0 on crash episodes 2 and 4 is consistent with the off-road multiplier. A crash that stays on the road should contribute about `-5` plus a small speed term, which is what episode 5 looks like (`-4.38`).

This run is a smoke test, not a trained driver. Ten episodes, a one-second `time.sleep` on every step, and epsilon still at 0.95 mean the network has seen a handful of gradient updates on mostly random behaviour. The weights in `dqn_model.keras` should not be expected to cross the intersection reliably.

`train.py` also sleeps 1 second of wall clock per simulated step, on top of the 1 Hz decision rate. Those 147 steps cost at least two and a half minutes of sleep alone. That sleep is for watching training, and it is the main reason a longer run would be slow.

## Evaluation

`evaluate.py` loads `results/dqn_model.keras` into a new agent, turns exploration off, and runs 20 episodes in a Pygame window (`render_mode="human"`), sleeping 30 ms between frames.

It does not construct a `SafetySheild`. The actions sent to the environment are the raw `argmax` of the Q-network. Because evaluation and training disagree on whether the shield is present, a low collision rate in evaluation would be the network's own behaviour, and a high one would not say that the shield failed.

It has the same `info["arrived"]` lookup, so its printed arrival rate will stay at 0% even when cars exit.

## How to run it

From the project root, with the existing virtualenv:

```bash
source .venv/bin/activate
python train.py
python evaluate.py
```

`train.py` overwrites `results/dqn_training_history.csv` and `results/dqn_model.keras`. It saves the model every 2 episodes and again at the end, including after Ctrl-C.

Expect a window only from `evaluate.py`. Training is headless, but the `time.sleep(1)` makes it run in roughly real time.

## Gaps that change how to read the results

These are the points that most affect interpretation. They are properties of the current code, not a wish list.

1. **The shield's speed model does not match the action.** Index `i` is not "drive at `target_speeds[i]`". It is slower / hold / faster. Any intervention count is real (the action did change), but the distance test that triggered it is using the wrong future speed.

2. **The learner is updated on the proposed action and rewarded for the executed one.** Shield overrides make those different. The Q-values are then learning a different policy from the one that produced the reward.

3. **Only one other vehicle is visible.** `vehicles_count: 2` drops every car except the closest. The shield cannot block a threat it is not shown.

4. **Arrival is not logged.** The column exists and is always 0, because that key is absent from `info`. Early termination without a crash is the arrival signal in this environment.

5. **The run is too short to learn.** Epsilon is still 0.95, the target network is never refreshed (period is 500 steps), and the first five episodes contribute no gradient. The CSV is a record of random driving plus a few updates.

6. **Evaluation removes the shield.** Comparing the CSV (shield on) with `evaluate.py` (shield off) mixes two different controllers.

Smaller code notes, so they are not surprising later: the class is spelled `SafetySheild`; `train.py` imports `render` from `rich` and never uses it; `print("\\n...")` in both scripts prints a literal `\n` rather than a blank line, because the backslash is escaped.

## A compact picture of one training step

```
obs (2 vehicles × 7 features)
        │
        ▼
flatten to 14 floats ──────────────────────────────┐
        │                                           │
        ▼                                           │
DQN.act(explore=True)                              │
  95% random, else argmax Q                        │
        │                                           │
        ▼                                           │
SafetySheild.filter_action(obs, proposal)          │
  straight-line gap over 2 s, threshold 5 m        │
        │                                           │
        ▼                                           │
env.step(executed action)                          │
  1 simulated second, then time.sleep(1)           │
        │                                           │
        ▼                                           │
remember(state, PROPOSED action, reward, next) ◄───┘
learn() once the buffer has 64 transitions
```

## What would make a later run meaningful

If the goal of the next change is "a policy that crosses, and a log that shows whether the shield helped", the measurements have to match the controller:

- Log arrival with `env.unwrapped.has_arrived(ego)` (or `info["rewards"]["arrived_reward"]`), and log crashes from `info["crashed"]`, which is already provided.
- Remove the per-step `time.sleep(1)` for any run longer than a demo. Keep a short sleep only in `evaluate.py`, where the window is meant to be watched.
- Train for long enough that epsilon actually falls and the target network copies at least once. With decay `0.995` once per episode, epsilon is still about 0.37 after 200 episodes and near the 0.05 floor only after roughly 600.
- Decide explicitly which action is written into the replay buffer. Storing the executed action trains the policy that was actually followed. Storing the proposed action only makes sense if the reward is also recomputed for that proposal, which this environment cannot do after the fact.
- Give the shield the same action semantics as `MDPVehicle`: `SLOWER` and `FASTER` change `speed_index` by one, and the predicted speed is `target_speeds[new_index]`, not `target_speeds[action]`.
- Raise `vehicles_count` if the shield is supposed to see every car that can enter the crossing. The network input size changes with that number, so a saved `dqn_model.keras` would not load into the new shape.

Until those are aligned, the honest summary of the current artifact is: a DQN scaffold and a closest-approach shield, wired into a speed-only intersection task, exercised for 10 mostly random episodes, with 4 logged crashes, 2 likely arrivals, and 19 shield overrides.
