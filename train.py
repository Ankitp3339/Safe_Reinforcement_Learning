import os
import csv
import numpy as np
import gymnasium as gym
import highway_env

from src.config import CONFIG
from src.dqn_agent import DQNAgent
from src.observation import observation_to_state
from src.safety_shield import SafetySheild, ego_speed, ego_target_speed

# Exploration falls from EPSILON_START to EPSILON_MIN across this many episodes.
# After that the policy is nearly greedy, which is when the success rate can flatten.
EPISODES = 1000
EXPLORE_EPISODES = 800
MAX_STEPS = 200
GAMMA = 0.99
LEARNING_RATE = 1e-4
# Applied once exploration has finished, so later updates do not overwrite the policy.
LATE_LEARNING_RATE = 1e-5
# Stored on the proposed action when the shield replaces it. Marked terminal so
# the penalty is not diluted by a bootstrap from a state the proposal never produced.
SHIELD_PENALTY = -1.0
EPSILON_START = 1.0
EPSILON_MIN = 0.05
BATCH_SIZE = 64
SEED = 42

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


def run_episode(env, agent, shield, explore, train, seed=None):
    if seed is None:
        obs, _ = env.reset()
    else:
        obs, _ = env.reset(seed=seed)
    state = observation_to_state(obs)
    episode_reward = 0.0
    losses = []
    episode_interventions = 0
    step = 0

    for step in range(MAX_STEPS):
        proposed_action = agent.act(state, explore=explore)
        executed_action = shield.filter_action(
            obs=obs,
            proposed_action=proposed_action,
            current_speed=ego_speed(env),
            held_target_speed=ego_target_speed(env, obs),
        )
        next_obs, reward, terminated, truncated, _info = env.step(executed_action)
        next_state = observation_to_state(next_obs)
        done = terminated or truncated

        if train:
            if executed_action != proposed_action:
                agent.remember(state, proposed_action, SHIELD_PENALTY, next_state, True)
            agent.remember(state, executed_action, reward, next_state, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

        if executed_action != proposed_action:
            episode_interventions += 1

        episode_reward += float(reward)
        obs = next_obs
        state = next_state
        if done:
            break

    collision, arrived = episode_outcome(env)
    return {
        "reward": episode_reward,
        "steps": step + 1,
        "collision": collision,
        "arrived": arrived,
        "success": int(arrived == 1 and collision == 0),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "shield_interventions": episode_interventions,
    }


def write_history(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = [int(row["episode"]) for row in rows]
    rates = [float(row["success_rate_100"]) for row in rows]
    best_index = int(np.argmax(rates))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, rates, label=f"success rate (last {WINDOW} episodes)")
    ax.axvline(
        episodes[best_index],
        color="0.45",
        linestyle="--",
        label=f"best, episode {episodes[best_index]}",
    )
    ax.scatter([episodes[best_index]], [rates[best_index]], zorder=3)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("training episode")
    ax.set_ylabel("success rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(agent_cls=None, prefix="dqn", results_dir=None):
    if agent_cls is None:
        agent_cls = DQNAgent
    results_dir = RESULTS if results_dir is None else results_dir
    os.makedirs(results_dir, exist_ok=True)

    env = gym.make("intersection-v1", config=CONFIG)
    obs, _ = env.reset(seed=SEED)
    state = observation_to_state(obs)
    agent = agent_cls(
        state_dim=state.size,
        n_actions=env.action_space.n,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        epsilon_start=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        batch_size=BATCH_SIZE,
        target_update_every=250,
        seed=SEED,
    )
    shield = SafetySheild(
        target_speeds=CONFIG["action"]["target_speeds"],
        horizon=2.0,
        safe_distance=5.0,
    )

    history_path = os.path.join(results_dir, f"{prefix}_training_history.csv")
    model_path = os.path.join(results_dir, f"{prefix}_model.keras")
    best_model_path = os.path.join(results_dir, f"{prefix}_model_best.keras")
    plot_name = "training_curve.png" if prefix == "dqn" else f"{prefix}_training_curve.png"
    plot_path = os.path.join(results_dir, plot_name)
    rows = []
    rewards = []
    successes = []
    best_rate = -1.0
    slowed_learning = False
    stopped = "finished the episode budget"

    try:
        for episode in range(1, EPISODES + 1):
            agent.epsilon = exploration_rate(episode)
            if not slowed_learning and episode >= EXPLORE_EPISODES:
                agent.set_learning_rate(LATE_LEARNING_RATE)
                slowed_learning = True
            stats = run_episode(env, agent, shield, explore=True, train=True)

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
            })

            if episode >= WINDOW and success_rate > best_rate:
                best_rate = success_rate
                agent.save(best_model_path)

            best_text = f"{best_rate:6.1%}" if episode >= WINDOW else "   n/a"
            print(
                f"Episode {episode:4d} | Reward {stats['reward']:7.2f} | "
                f"Success rate {success_rate:6.1%} | Best {best_text} | "
                f"Epsilon {agent.epsilon:.3f} | Loss {stats['mean_loss']:.4f} | "
                f"Shield {stats['shield_interventions']}"
            )

            if episode % PLOT_EVERY == 0:
                agent.save(model_path)
                write_history(history_path, rows)
                save_plot(plot_path, rows)
                print(f"Updated success-rate graph: {plot_path}")

    except KeyboardInterrupt:
        stopped = "interrupted"
        print("\nTraining interrupted; saving current progress...")
    finally:
        if rows:
            write_history(history_path, rows)
            save_plot(plot_path, rows)
            agent.save(model_path)
        env.close()

    print(f"\nStopped because training {stopped}.")
    print(f"Training history: {history_path}")
    print(f"Training curve:   {plot_path}")
    print(f"Saved model:      {model_path}")
    print(f"Best model:       {best_model_path}")


if __name__ == "__main__":
    main()
