import os
import csv
import json
import numpy as np
import gymnasium as gym
import highway_env

from src.config import CONFIG, UNNECESSARY_STOP_CONFIG
from src.dqn_agent import DQNAgent
from src.experiments import EXPERIMENTS, get_experiment
from src.observation import four_direction_state
from src.safety_shield import SafetySheild, ego_speed, ego_target_speed
from src.relative_speed_action import apply_relative_speed_action

# Exploration falls from EPSILON_START to EPSILON_MIN across this many episodes.
# After that the policy is nearly greedy, which is when the success rate can flatten.
EPISODES = 5000
EXPLORE_EPISODES = 160
MAX_STEPS = 300
GAMMA = 0.95
LEARNING_RATE = 1e-3
# Applied once exploration has finished, so later updates do not overwrite the policy.
LATE_LEARNING_RATE = 1e-4
EPSILON_START = 1.0
EPSILON_MIN = 0.05
BATCH_SIZE = 64
SEED = 42
EPSILON_DECAY = (EPSILON_MIN / EPSILON_START) ** (1 / EXPLORE_EPISODES)

INTERVENTION_LEARNING_RATE = 0.1
INTERVENTION_WEIGHT = 3.0


# Success rate is the fraction of the last WINDOW training episodes that
# reached the exit without a crash. The graph is rewritten every PLOT_EVERY
# episodes and the run always continues through EPISODES.
WINDOW = 100
PLOT_EVERY = 10

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

COLUMNS = [
    "episode",
    "reward",
    "avg_reward_100",
    "success",
    "success_rate_100",
    "epsilon",
    "steps",
    "collision",
    "arrived",
    "mean_loss",
    "shield_interventions",
    "unnecessary_stop_steps",
    "unnecessary_stop_penalty",
]


def exploration_rate(episode):
    """Linear decay, then a constant floor so later episodes stop exploring."""
    if episode >= EXPLORE_EPISODES:
        return EPSILON_MIN
    progress = (episode - 1) / max(EXPLORE_EPISODES - 1, 1)
    return EPSILON_START + progress * (EPSILON_MIN - EPSILON_START)


def episode_outcome(env):
    ego = env.unwrapped.vehicle
    if ego is None:
        return 0, 0
    collision = int(bool(ego.crashed))
    arrived = int(bool(env.unwrapped.has_arrived(ego)))
    return collision, arrived


def actual_min_center_distance(env):
    """Return the smallest ego-to-other center distance after a step."""
    road = getattr(env.unwrapped, "road", None)
    ego = getattr(env.unwrapped, "vehicle", None)
    if road is None or ego is None:
        return None
    distances = []
    for vehicle in getattr(road, "vehicles", []):
        if vehicle is ego:
            continue
        try:
            distance = float(np.linalg.norm(
                np.asarray(vehicle.position, dtype=float)
                - np.asarray(ego.position, dtype=float)
            ))
            distances.append(distance)
        except (AttributeError, TypeError, ValueError):
            continue
    return min(distances) if distances else None


def road_ahead_is_clear(obs, predictor, env, current_speed):
    """True if at least one forward-moving target speed is predicted safe."""
    ego = getattr(env.unwrapped, "vehicle", None)
    if ego is None or bool(getattr(ego, "crashed", False)):
        return False
    try:
        if bool(env.unwrapped.has_arrived(ego)):
            return False
    except (AttributeError, TypeError):
        pass

    moving_targets = [
        float(speed) for speed in CONFIG["action"]["target_speeds"]
        if float(speed) > UNNECESSARY_STOP_CONFIG["speed_threshold"]
    ]
    for target_speed in moving_targets:
        clearance, _, _, _, _ = predictor._evaluate_candidate(
            obs=obs, target_speed=target_speed,
            current_speed=current_speed, env=env,
        )
        if clearance >= 0.0:
            return True
    return False


def append_collision_diagnostic(path, record):
    """Append one collision event as a valid JSON Lines record."""
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, allow_nan=False) + "\n")


def run_episode(env, agent, shield, stop_predictor, episode_number, collision_log_path, seed=None):
    if seed is None:
        obs, _ = env.reset()
    else:
        obs, _info = env.reset(seed=seed + (episode_number-1))
    state = four_direction_state(obs)
    episode_reward = 0.0
    losses = []
    episode_interventions = 0
    stationary_clear_time = 0.0
    unnecessary_stop_steps = 0
    unnecessary_stop_penalty_total = 0.0
    policy_frequency = float(env.unwrapped.config.get("policy_frequency", 1.0))
    simulation_step_seconds = 1.0 / max(policy_frequency, 1e-9)
    step = 0

    for step in range(MAX_STEPS):
        proposed_action = agent.act(
        state,
        explore = True
        )
        current_speed = ego_speed(env)
        held_speed = ego_target_speed(env, obs)
        #print(current_speed, held_speed)
        if shield is None:
            executed_action = proposed_action
        else:
            executed_action = shield.filter_action(
                obs=obs,
                proposed_action=proposed_action,
                current_speed=current_speed,
                held_target_speed=held_speed,
                env=env,
            )

        apply_relative_speed_action(env, executed_action)
        next_obs, reward, terminated, truncated, _info = env.step(1)  # IDLE: target speed was set above
        ego_after_step = env.unwrapped.vehicle

        # Penalise only sustained stopping when a forward action is predicted
        # to have a clear path. Necessary safety stops receive no penalty.
        stop_penalty = 0.0
        
        if shield is not None and UNNECESSARY_STOP_CONFIG["enabled"] and ego_after_step is not None:
            speed_after_step = float(getattr(ego_after_step, "speed", 0.0))
            stationary = speed_after_step < UNNECESSARY_STOP_CONFIG["speed_threshold"]
            clear_ahead = road_ahead_is_clear(
                obs=next_obs, predictor=stop_predictor, env=env,
                current_speed=speed_after_step,
            ) if stationary else False
            if stationary and clear_ahead:
                stationary_clear_time += simulation_step_seconds

                if stationary_clear_time > UNNECESSARY_STOP_CONFIG["minimum_stationary_time"]:
                    stop_penalty = float(
                        UNNECESSARY_STOP_CONFIG["penalty_per_step"]
                    )
                    unnecessary_stop_steps += 1
                    unnecessary_stop_penalty_total += stop_penalty
            else:
                stationary_clear_time = 0.0
                
        reward = float(reward) + stop_penalty
        if ego_after_step is not None and bool(getattr(ego_after_step, "crashed", False)):
            #print("crashed")
            record = {
                "episode": int(episode_number),
                "episode_step": int(step),
                "proposed_action": int(proposed_action),
                "executed_action": int(executed_action),
                "shield_enabled": shield is not None,
                "shield_intervened": bool(executed_action != proposed_action),
                "current_speed_before_action": float(current_speed),
                "held_target_speed_before_action": float(held_speed),
                "actual_min_center_distance_after_step": actual_min_center_distance(env),
                "observation_before_action": np.asarray(obs, dtype=float).tolist(),
                "observation_after_action": np.asarray(next_obs, dtype=float).tolist(),
            }
            if shield is None:
                record.update({
                    "predicted_min_distance_for_proposal": None,
                    "predicted_min_clearance_for_proposal": None,
                    "estimated_braking_distance_for_proposal": None,
                    "selected_action_min_clearance": None,
                    "all_candidate_actions_predicted_unsafe": None,
                    "predicted_closest_vehicle_id": None,
                    "prediction_mode": None,
                    "safety_distance": None,
                    "geometry_margin": None,
                    "prediction_horizon": None,
                    "prediction_dt": None,
                })
            else:
                proposed_distance = shield.last_proposed_min_distance
                proposed_closest_vehicle = shield.last_proposed_closest_vehicle
                record.update({
                    "predicted_min_distance_for_proposal": (
                        float(proposed_distance) if np.isfinite(proposed_distance) else None
                    ),
                    "predicted_min_clearance_for_proposal": (
                        float(shield.last_proposed_min_clearance)
                        if np.isfinite(shield.last_proposed_min_clearance) else None
                    ),
                    "estimated_braking_distance_for_proposal": float(shield.last_proposed_braking_distance),
                    "selected_action_min_clearance": (
                        float(shield.last_executed_min_clearance)
                        if np.isfinite(shield.last_executed_min_clearance) else None
                    ),
                    "all_candidate_actions_predicted_unsafe": bool(shield.last_all_actions_unsafe),
                    "predicted_closest_vehicle_id": (
                        int(proposed_closest_vehicle) if proposed_closest_vehicle is not None else None
                    ),
                    "prediction_mode": str(shield.last_proposed_prediction_mode),
                    "safety_distance": float(shield.safety_distance),
                    "geometry_margin": float(shield.geometry_margin),
                    "prediction_horizon": float(shield.horizon),
                    "prediction_dt": float(shield.prediction_dt),
                })
            append_collision_diagnostic(collision_log_path, record)
        next_state = four_direction_state(next_obs)
        done = terminated or truncated

        intervention_learner = callable(
            getattr(agent, "remember_intervention", None)
        )

        
        if shield is not None and intervention_learner:
            proposed_was_unsafe = shield.last_proposed_min_clearance < 0.0
            agent.remember_intervention(
                state, proposed_action, proposed_was_unsafe
            )

        agent.remember(state, executed_action, reward, next_state, done)

        loss = agent.learn()
        if loss is not None:
            losses.append(loss)

        if shield is not None and executed_action != proposed_action:
            episode_interventions += 1

        episode_reward += float(reward)
        obs = next_obs
        state = next_state
        if done:
            break

    collision, arrived = episode_outcome(env)
    return {
        "reward": round(episode_reward, 2),
        "steps": step + 1,
        "collision": collision,
        "arrived": arrived,
        "success": int(arrived == 1 and collision == 0),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "shield_interventions": episode_interventions,
        "unnecessary_stop_steps": unnecessary_stop_steps,
        "unnecessary_stop_penalty": unnecessary_stop_penalty_total,
    }


def write_history(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_training_plots(results_dir, rows):
    """Save separate success-rate and epsilon plots from the training history."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = [int(row["episode"]) for row in rows]
    successes = [int(row["success"]) for row in rows]
    epsilons = [float(row["epsilon"]) for row in rows]

    # Success rate in non-overlapping blocks of 50 episodes.
    block_size = 50
    block_labels = []
    block_rates = []
    for start_index in range(0, len(successes), block_size):
        block = successes[start_index:start_index + block_size]
        first_episode = start_index + 1
        last_episode = start_index + len(block)
        block_labels.append(f"{first_episode}–{last_episode}")
        block_rates.append(float(np.mean(block)))

    success_path = os.path.join(results_dir, "training_success_rate.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(block_labels, block_rates)
    ax.set_title("Success rate across training")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, rate in zip(bars, block_rates):
        ax.annotate(
            f"{rate:.0%}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            xytext=(0, 4),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(success_path, dpi=160)
    plt.close(fig)

    # Safety-shield interventions per training episode.
    interventions = [int(row["shield_interventions"]) for row in rows]
    intervention_path = os.path.join(results_dir, "training_shield_interventions.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, interventions, linewidth=1.5, alpha=0.75, label="Interventions per episode")
    if len(interventions) >= 5:
        rolling_interventions = [
            float(np.mean(interventions[max(0, i - 4):i + 1]))
            for i in range(len(interventions))
        ]
        ax.plot(episodes, rolling_interventions, linewidth=2.2, label="5-episode moving average")
    ax.set_title("Safety-shield interventions during training")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Number of overridden actions")
    ax.set_xlim(1, max(EPISODES, episodes[-1]))
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(intervention_path, dpi=160)
    plt.close(fig)

    # Epsilon across every completed training episode.
    epsilon_path = os.path.join(results_dir, "training_epsilon.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(episodes, epsilons, linewidth=2, label="Epsilon")
    ax.set_title("Epsilon during training")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Epsilon")
    ax.set_xlim(1, max(EPISODES, episodes[-1]))
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(epsilon_path, dpi=160)
    plt.close(fig)

    return success_path, epsilon_path, intervention_path


def main(
    agent_cls=None,
    prefix="dqn",
    results_dir=None,
    use_shield=True,
    label=None,
    learning_rate=None,
    late_learning_rate=None,
    episodes=EPISODES,
):
    if agent_cls is None:
        agent_cls = DQNAgent
    if learning_rate is None:
        learning_rate = LEARNING_RATE
    if late_learning_rate is None:
        late_learning_rate = LATE_LEARNING_RATE
    global EXPLORE_EPISODES, EPSILON_DECAY
    EXPLORE_EPISODES = int(episodes * 0.20)
    EPSILON_DECAY = (EPSILON_MIN / EPSILON_START) ** (1 / EXPLORE_EPISODES)
    results_dir = RESULTS if results_dir is None else results_dir
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "experiment_config.txt"), "w", encoding="utf-8") as file:
        file.write(f"label: {label or prefix}\n")
        file.write(f"agent: {agent_cls.__name__}\n")
        file.write(f"shield: {'on' if use_shield else 'off'}\n")
        file.write(f"episodes: {episodes}\n")
        file.write(f"max_steps: {MAX_STEPS}\n")
        file.write("state_representation: shared_four_direction\n")
        file.write("continuous_agent_input_features: 13\n")
        file.write("q_learning_discrete_state_components: 12\n")
        file.write(f"seed: {SEED}\n")
        file.write(f"gamma: {GAMMA}\n")
        file.write(f"learning_rate: {learning_rate}\n")
        file.write(f"late_learning_rate: {late_learning_rate}\n")
        file.write(f"explore_episodes: {EXPLORE_EPISODES}\n")
        file.write(f"epsilon_start: {EPSILON_START}\n")
        file.write(f"epsilon_min: {EPSILON_MIN}\n")
        file.write(f"batch_size: {BATCH_SIZE}\n")
        file.write(f"unnecessary_stop_config: {UNNECESSARY_STOP_CONFIG}\n")
        file.write(f"intervention_learning_rate: {INTERVENTION_LEARNING_RATE}\n")
        file.write(f"intervention_weight: {INTERVENTION_WEIGHT}\n")

    collision_log_path = os.path.join(results_dir, "collision_diagnostics.jsonl")
    # Start a fresh log for every run so old collision records cannot be mistaken
    # for records generated by this experiment.
    #with open(collision_log_path, "w", encoding="utf-8"):
    #    pass

    env = gym.make("intersection-v1", config=CONFIG)
    obs, _info = env.reset(seed=SEED)
    state = four_direction_state(obs)
    agent_kwargs = {
        "state_dim": state.size,
        "n_actions": env.action_space.n,
        "learning_rate": learning_rate,
        "late_learning_rate": late_learning_rate,
        "gamma": GAMMA,
        "epsilon_start": EPSILON_START,
        "epsilon_min": EPSILON_MIN,
        "epsilon_decay": EPSILON_DECAY,
        "batch_size": BATCH_SIZE,
        "target_update_every": 250,
        "seed": SEED,
        "intervention_learning_rate": INTERVENTION_LEARNING_RATE,
        "intervention_weight": INTERVENTION_WEIGHT,
    }
    
    agent = agent_cls(**agent_kwargs)

    
    if use_shield:
        shield = SafetySheild(
            target_speeds=CONFIG["action"]["target_speeds"],
            horizon=3.0,
            safe_distance=5.0,
            prediction_dt=0.1,
            max_deceleration=4.0,
            max_acceleration=3.0,
            reaction_time=0.2,
        )
        # Always create a predictor for stop-penalty checks
        # without the safety shield. This keeps the reward rule consistent.
        stop_predictor = SafetySheild(
            target_speeds=CONFIG["action"]["target_speeds"],
            horizon=UNNECESSARY_STOP_CONFIG["prediction_horizon"],
            safe_distance=UNNECESSARY_STOP_CONFIG["safe_distance"],
            prediction_dt=UNNECESSARY_STOP_CONFIG["prediction_dt"],
            max_deceleration=4.0,
            max_acceleration=3.0,
            reaction_time=0.2,
        )
    else:
        shield = None
        stop_predictor =None

    history_path = os.path.join(results_dir, f"{prefix}_training_history.csv")
    extension = getattr(agent, "checkpoint_extension", ".keras")
    model_path = os.path.join(results_dir, f"{prefix}_model{extension}")
    best_model_path = os.path.join(results_dir, f"{prefix}_model_best{extension}")
    rows = []
    rewards = []
    successes = []
    best_rate = -1.0
    slowed_learning = False
    stopped = "finished the episode budget"

    try:
        for episode in range(1, episodes + 1):
            #print("episode==", episode)
            #agent.epsilon = exploration_rate(episode) ### unncessary
            if not slowed_learning and episode >= EXPLORE_EPISODES:
                agent.set_learning_rate(late_learning_rate)
                slowed_learning = True
            stats = run_episode(
                env, agent, shield, stop_predictor,
                episode_number=episode,
                collision_log_path=collision_log_path,
                seed=SEED
            )

            agent.end_episode() 

            rewards.append(stats["reward"])
            successes.append(stats["success"])
            avg_reward = float(np.mean(rewards[-WINDOW:]))
            success_rate = float(np.mean(successes[-WINDOW:]))

            rows.append({
                "episode": episode,
                "reward": stats["reward"],
                "avg_reward_100": avg_reward,
                "success": stats["success"],
                "success_rate_100": success_rate,
                "epsilon": agent.epsilon,
                "steps": stats["steps"],
                "collision": stats["collision"],
                "arrived": stats["arrived"],
                "mean_loss": stats["mean_loss"],
                "shield_interventions": stats["shield_interventions"],
                "unnecessary_stop_steps": stats["unnecessary_stop_steps"],
                "unnecessary_stop_penalty": stats["unnecessary_stop_penalty"],
            })

            if episode >= EXPLORE_EPISODES + WINDOW and success_rate > best_rate:
                best_rate = success_rate
                agent.save(best_model_path)

            best_text = f"{best_rate:6.1%}" if episode >= EXPLORE_EPISODES + WINDOW else "   n/a"
            print(
                f"Episode {episode:4d} | Steps {stats['steps']:4d} | Reward {stats['reward']:7.2f} | "
                f"Success rate {success_rate:6.1%} | Best {best_text} | "
                f"Epsilon {agent.epsilon:.3f} | Loss {stats['mean_loss']:.4f} | "
                f"Shield {stats['shield_interventions']}"
            )

            if episode % PLOT_EVERY == 0:
                agent.save(model_path)
                write_history(history_path, rows)
                success_plot_path, epsilon_plot_path, intervention_plot_path = save_training_plots(results_dir, rows)
                #print(f"Updated success-rate graph:       {success_plot_path}")
                #print(f"Updated epsilon graph:             {epsilon_plot_path}")
                #print(f"Updated shield-intervention graph: {intervention_plot_path}")

    except KeyboardInterrupt:
        stopped = "interrupted"
        print("\nTraining interrupted; saving current progress...")
    finally:
        if rows:
            write_history(history_path, rows)
            success_plot_path, epsilon_plot_path, intervention_plot_path = save_training_plots(results_dir, rows)
            agent.save(model_path)
        env.close()

    print(f"\nStopped because training {stopped}.")
    print(f"Training history: {history_path}")
    print(f"Collision log:    {collision_log_path}")
    print(f"Success-rate graph: {os.path.join(results_dir, 'training_success_rate.png')}")
    print(f"Epsilon graph:      {os.path.join(results_dir, 'training_epsilon.png')}")
    print(f"Shield interventions graph: {os.path.join(results_dir, 'training_shield_interventions.png')}")
    print(f"Saved model:      {model_path}")
    print(f"Best model:       {best_model_path}")


def run_experiment(name, episodes=EPISODES):
    spec = get_experiment(name, mode="training")
    #print(f"Training {spec['label']}.")
    #print(f"Shield: {'on' if spec['use_shield'] else 'off'}")
    #print(f"Saving training data to: {spec['training_dir']}")
    main(
        agent_cls=spec["agent_cls"],
        prefix=spec["prefix"],
        results_dir=spec["training_dir"],
        use_shield=spec["use_shield"],
        label=spec["label"],
        learning_rate=spec.get("learning_rate"),
        late_learning_rate=spec.get("late_learning_rate"),
        episodes=episodes,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train one intersection agent. Each name writes to its own results folder.",
    )

    parser.add_argument(
        "experiment",
        choices=list(EXPERIMENTS),
        help="q_learning, dqn, or double_dqn, each with an optional _shield suffix",
    )

    parser.add_argument(
    "--episodes",
    type=int,
    default=EPISODES,
    help="Number of training episodes",
        )
    
    args = parser.parse_args()
    run_experiment(args.experiment, episodes=args.episodes)
