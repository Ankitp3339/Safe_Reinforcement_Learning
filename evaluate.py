import os
import csv
import time
import numpy as np
import gymnasium as gym
import highway_env

from src.config import CONFIG
from src.dqn_agent import DQNAgent
from src.experiments import EXPERIMENTS, get_experiment
from src.observation import observation_to_state
from src.safety_shield import SafetySheild, ego_speed, ego_target_speed

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "results")
MODEL_PREFIX = "dqn"
EVALUATION_RESULTS = os.path.join(ROOT, "evaluate_results")
MAX_STEPS = 200
ROLLING_WINDOW = 10
# Graphs are rewritten into the experiment folder on this cadence, and again
# when the run finishes or is interrupted.
PLOT_EVERY = 10


def save_evaluation_outputs(results_dir, rows, model_path, shield_horizon, use_shield=True, label=None):
    """Save per-episode CSV, summary text, and evaluation plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "evaluation_history.csv")
    columns = ["episode", "reward", "collision", "arrived", "success", "steps", "shield_interventions"]
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    episode_numbers = [row["episode"] for row in rows]
    rewards = [row["reward"] for row in rows]
    collisions = [row["collision"] for row in rows]
    arrivals = [row["arrived"] for row in rows]
    successes = [row["success"] for row in rows]
    interventions = [row["shield_interventions"] for row in rows]
    total_interventions = int(sum(interventions))
    count = len(interventions)

    mean_interventions = (
    float(np.mean(interventions)) if count else 0.0
        )
    safe_incomplete = [
        int(row["collision"] == 0 and row["arrived"] == 0) for row in rows
    ]
    count = len(rows)
    mean_reward = float(np.mean(rewards)) if count else 0.0
    collision_rate = float(np.mean(collisions)) if count else 0.0
    arrival_rate = float(np.mean(arrivals)) if count else 0.0
    success_rate = float(np.mean(successes)) if count else 0.0
    incomplete_rate = float(np.mean(safe_incomplete)) if count else 0.0

    summary_path = os.path.join(results_dir, "evaluation_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Evaluation summary\n")
        file.write("==================\n")
        if label:
            file.write(f"Experiment: {label}\n")
        file.write(f"Model: {model_path}\n")
        file.write(f"Episodes: {count}\n")
        if use_shield:
            file.write("Safety shield: on\n")
            file.write(f"Safety-shield prediction horizon: {shield_horizon:.2f} seconds\n")
        else:
            file.write("Safety shield: off\n")
        file.write(f"Mean reward: {mean_reward:.2f}\n")
        file.write(f"Successful safe-arrival rate: {success_rate:.1%}\n")
        file.write(f"Arrival rate (including any collision): {arrival_rate:.1%}\n")
        file.write(f"Collision rate: {collision_rate:.1%}\n")
        file.write(f"Safe but incomplete rate: {incomplete_rate:.1%}\n")

    # 1. Outcome distribution: mutually exclusive episode outcomes.
    outcome_labels = ["Arrived safely", "Collision", "Safe, not arrived"]
    outcome_values = [success_rate, collision_rate, incomplete_rate]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(outcome_labels, outcome_values)
    ax.set_title("Evaluation episode outcomes")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Percentage of episodes")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, outcome_values):
        ax.annotate(
            f"{value:.1%}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", xytext=(0, 4), textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "evaluation_outcomes.png"), dpi=160)
    plt.close(fig)

    # 2. Rolling success and collision rates across evaluation episodes.
    rolling_success = [
        float(np.mean(successes[max(0, i - ROLLING_WINDOW + 1):i + 1]))
        for i in range(count)
    ]
    rolling_collision = [
        float(np.mean(collisions[max(0, i - ROLLING_WINDOW + 1):i + 1]))
        for i in range(count)
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(episode_numbers, rolling_success, linewidth=2, label=f"Success rate (last {ROLLING_WINDOW})")
    ax.plot(episode_numbers, rolling_collision, linewidth=2, label=f"Collision rate (last {ROLLING_WINDOW})")
    ax.set_title("Evaluation performance across episodes")
    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "evaluation_rates.png"), dpi=160)
    plt.close(fig)

    # 3. Reward earned in each evaluation episode.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episode_numbers, rewards, marker="o", linewidth=1.5, label="Episode reward")
    if count:
        ax.axhline(mean_reward, linestyle="--", linewidth=1.5, label=f"Mean reward ({mean_reward:.2f})")
    ax.set_title("Reward per evaluation episode")
    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Total reward")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "evaluation_rewards.png"), dpi=160)
    plt.close(fig)

    # 4. Number of proposed actions overridden by the shield in each episode.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(episode_numbers, interventions, alpha=0.8, label="Interventions per episode")
    if count >= 5:
        rolling_interventions = [
            float(np.mean(interventions[max(0, i - 4):i + 1]))
            for i in range(count)
        ]
        ax.plot(episode_numbers, rolling_interventions, linewidth=2.2,
                label="5-episode moving average")
    ax.set_title("Safety-shield interventions per evaluation episode")
    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Number of overridden actions")
    ax.set_xlim(0.5, count + 0.5 if count else 1)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    
    fig.savefig(os.path.join(results_dir, "evaluation_shield_interventions.png"), dpi=160)
    plt.close(fig)

    return {
        "csv": csv_path,
        "summary": summary_path,
        "outcomes_plot": os.path.join(results_dir, "evaluation_outcomes.png"),
        "rates_plot": os.path.join(results_dir, "evaluation_rates.png"),
        "rewards_plot": os.path.join(results_dir, "evaluation_rewards.png"),
        "shield_interventions_plot": os.path.join(results_dir, "evaluation_shield_interventions.png"),
        "total_shield_interventions": total_interventions,
        "mean_shield_interventions": mean_interventions,
        "mean_reward": mean_reward,
        "success_rate": success_rate,
        "collision_rate": collision_rate,
        "arrival_rate": arrival_rate,
        "safe_incomplete_rate": incomplete_rate,
    }


def main(
    episodes=100,
    agent_cls=None,
    model_dir=None,
    prefix=None,
    results_dir=None,
    use_shield=True,
    label=None,
):
    if agent_cls is None:
        agent_cls = DQNAgent
    model_dir = MODEL_DIR if model_dir is None else model_dir
    prefix = MODEL_PREFIX if prefix is None else prefix
    results_dir = EVALUATION_RESULTS if results_dir is None else results_dir
    os.makedirs(results_dir, exist_ok=True)

    extension = getattr(agent_cls, "checkpoint_extension", ".keras")
    best_model_path = os.path.join(model_dir, f"{prefix}_model_best{extension}")
    latest_model_path = os.path.join(model_dir, f"{prefix}_model{extension}")
    if os.path.exists(best_model_path):
        model_path = best_model_path
    elif os.path.exists(latest_model_path):
        model_path = latest_model_path
    else:
        raise FileNotFoundError(
            f"No trained {prefix} model found in {model_dir}. Train that agent first."
        )

    env = gym.make("intersection-v1", render_mode="human", config=CONFIG)
    obs, _ = env.reset()
    agent = agent_cls(state_dim=np.asarray(obs).size, n_actions=env.action_space.n)
    agent.load(model_path)

    shield_horizon = 3.0
    if use_shield:
        shield = SafetySheild(
            target_speeds=CONFIG["action"]["target_speeds"],
            horizon=shield_horizon,
            safe_distance=5.0,
            prediction_dt=0.1,
            max_deceleration=4.0,
            max_acceleration=3.0,
            reaction_time=0.2,
        )
    else:
        shield = None

    rows = []
    stopped = "finished the episode budget"
    try:
        for ep in range(1, episodes + 1):
            obs, _ = env.reset()
            state = observation_to_state(obs)
            total_reward = 0.0
            crashed = False
            arrived = False
            steps_taken = 0
            episode_interventions = 0

            for step in range(MAX_STEPS):
                proposed = agent.act(state, explore=False)
                if shield is None:
                    action = proposed
                else:
                    action = shield.filter_action(
                        obs=obs,
                        proposed_action=proposed,
                        current_speed=ego_speed(env),
                        held_target_speed=ego_target_speed(env, obs),
                    )
                    if action != proposed:
                        episode_interventions += 1

                next_obs, reward, terminated, truncated, _info = env.step(action)
                state = observation_to_state(next_obs)
                obs = next_obs
                total_reward += float(reward)
                steps_taken = step + 1
                ego = env.unwrapped.vehicle
                crashed = crashed or bool(ego is not None and ego.crashed)
                arrived = arrived or bool(ego is not None and env.unwrapped.has_arrived(ego))
                if terminated or truncated:
                    break
                time.sleep(0.03)

            success = int(arrived and not crashed)
            row = {
                "episode": ep,
                "reward": round(total_reward, 6),
                "collision": int(crashed),
                "arrived": int(arrived),
                "success": success,
                "steps": steps_taken,
                "shield_interventions": episode_interventions,
            }
            rows.append(row)
            print(
                f"Episode {ep}: reward={total_reward:.2f}, "
                f"collision={bool(crashed)}, arrived={bool(arrived)}, "
                f"shield_interventions={episode_interventions}"
            )
            if ep % PLOT_EVERY == 0:
                save_evaluation_outputs(
                    results_dir, rows, model_path, shield_horizon,
                    use_shield=use_shield, label=label,
                )
                print(f"Updated evaluation graphs: {results_dir}")

    except KeyboardInterrupt:
        stopped = "interrupted"
        print("\nEvaluation interrupted; saving current graphs...")
    finally:
        env.close()

    if not rows:
        print("No evaluation episodes completed, so no graphs were saved.")
        return

    outputs = save_evaluation_outputs(
        results_dir, rows, model_path, shield_horizon, use_shield=use_shield, label=label,
    )
    print(f"\nStopped because evaluation {stopped}.")
    print("Evaluation summary")
    if label:
        print(f"Experiment:            {label}")
    print(f"Safety shield:         {'on' if use_shield else 'off'}")
    print(f"Model:                 {model_path}")
    print(f"Mean reward:           {outputs['mean_reward']:.2f}")
    print(f"Successful safe-arrival rate: {outputs['success_rate']:.1%}")
    print(f"Arrival rate (any):          {outputs['arrival_rate']:.1%}")
    print(f"Collision rate:        {outputs['collision_rate']:.1%}")
    print(f"Total shield interventions: {outputs['total_shield_interventions']}")
    print(f"Mean interventions/episode: {outputs['mean_shield_interventions']:.2f}")
    print(f"Safe but incomplete:   {outputs['safe_incomplete_rate']:.1%}")
    print(f"Evaluation outputs:    {results_dir}")
    print("Saved graphs:")
    print(f"  {outputs['outcomes_plot']}")
    print(f"  {outputs['rates_plot']}")
    print(f"  {outputs['rewards_plot']}")
    print(f"  {outputs['shield_interventions_plot']}")
    print(f"Saved episode data:    {outputs['csv']}")
    print(f"Saved summary:         {outputs['summary']}")


def run_experiment(name, episodes=100):
    spec = get_experiment(name)
    print(f"Evaluating {spec['label']}.")
    print(f"Shield: {'on' if spec['use_shield'] else 'off'}")
    print(f"Loading model from: {spec['training_dir']}")
    print(f"Saving evaluation to: {spec['evaluation_dir']}")
    main(
        episodes=episodes,
        agent_cls=spec["agent_cls"],
        model_dir=spec["training_dir"],
        prefix=spec["prefix"],
        results_dir=spec["evaluation_dir"],
        use_shield=spec["use_shield"],
        label=spec["label"],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate one trained intersection agent. Each name writes to its own folder.",
    )
    parser.add_argument(
        "experiment",
        choices=list(EXPERIMENTS),
        help="q_learning, dqn, or double_dqn, each with an optional _shield suffix",
    )
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    run_experiment(args.experiment, episodes=args.episodes)
