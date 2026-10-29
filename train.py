import os, time
import csv
import numpy as np
import gymnasium as gym
import highway_env
from rich.markup import render

from src.config import CONFIG
from src.dqn_agent import DQNAgent

from src.safety_shield import SafetySheild

EPISODES = 10
MAX_STEPS = 200
GAMMA = 0.99
LEARNING_RATE = 1e-3
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
BATCH_SIZE = 64
SEED = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def observation_to_state(obs):
    """Flatten the full (15, 7) Kinematics observation to 105 input features."""
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def main():
    env = gym.make("intersection-v1", config=CONFIG)
    obs, _ = env.reset(seed=SEED)
    state = observation_to_state(obs)
    agent = DQNAgent(
        state_dim=state.size,
        n_actions=env.action_space.n,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        epsilon_start=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        batch_size=BATCH_SIZE,
        seed=SEED,
    )


    shield = SafetySheild(
        target_speeds = CONFIG["action"]["target_speeds"],
        horizon=2.0,
        safe_distance=5.0
    )

    history_path = os.path.join(RESULTS, "dqn_training_history.csv")
    model_path = os.path.join(RESULTS, "dqn_model.keras")
    rows = []
    rolling_rewards = []

    try:
        for episode in range(1, EPISODES + 1):
            print(episode)
            obs, _ = env.reset()
            state = observation_to_state(obs)
            episode_reward = 0.0
            losses = []
            collision = 0
            arrived = False
            episode_interventions = 0

            for step in range(MAX_STEPS):
                
                proposed_action = agent.act(state, explore=True)

                executed_action = shield.filter_action(
                    obs=obs,
                    proposed_action=proposed_action
                )

                next_obs, reward, terminated, truncated, info = env.step(executed_action)

                time.sleep(1)

                next_state = observation_to_state(next_obs)
                done = terminated or truncated

                agent.remember(state, proposed_action, reward, next_state, done)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)

                if executed_action != proposed_action:
                    episode_interventions += 1

                episode_reward += float(reward)
                ego = env.unwrapped.vehicle
                if ego is not None and getattr(ego, "crashed", False):
                    collision = 1

                obs = next_obs
                state = next_state

                if done:
                    arrived = bool(info.get("arrived", False))
                    break

            agent.end_episode()
            rolling_rewards.append(episode_reward)
            avg100 = float(np.mean(rolling_rewards[-100:]))
            mean_loss = float(np.mean(losses)) if losses else 0.0
            rows.append({
                "episode": episode,
                "reward": episode_reward,
                "avg_reward_100": avg100,
                "epsilon": agent.epsilon,
                "steps": step + 1,
                "collision": collision,
                "arrived": int(arrived),
                "mean_loss": mean_loss,
                "shield_interventions": episode_interventions,
                
            })

            #if episode == 1 or episode % 10 == 0:
            print(
                    f"Episode {episode:4d} | Reward {episode_reward:7.2f} | "
                    f"Avg100 {avg100:7.2f} | Epsilon {agent.epsilon:.3f} | "
                    f"Loss {mean_loss:.4f} | "
                    f"Shield interventions: {episode_interventions}"
                )

            if episode % 2 == 0:
                agent.save(model_path)
                with open(history_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)

    except KeyboardInterrupt:
        print("\\nTraining interrupted; saving current progress...")
    finally:
        if rows:
            with open(history_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            agent.save(model_path)
        env.close()

    print(f"\\nTraining history: {history_path}")
    print(f"Saved model:      {model_path}")


if __name__ == "__main__":
    main()
