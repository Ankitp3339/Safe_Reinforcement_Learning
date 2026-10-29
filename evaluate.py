import os
import time
import numpy as np
import gymnasium as gym
import highway_env

from src.config import CONFIG
from src.dqn_agent import DQNAgent

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "results", "dqn_model.keras")


def observation_to_state(obs):
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def main(episodes=20):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found. Run python3 train.py first.")

    env = gym.make("intersection-v1", render_mode="human", config=CONFIG)
    obs, _ = env.reset()
    agent = DQNAgent(state_dim=np.asarray(obs).size, n_actions=env.action_space.n)
    agent.load(MODEL_PATH)

    rewards = []
    collisions = 0
    arrivals = 0

    try:
        for ep in range(1, episodes + 1):
            obs, _ = env.reset()
            state = observation_to_state(obs)
            total_reward = 0.0
            crashed = False
            arrived = False

            for _ in range(200):
                action = agent.act(state, explore=False)
                next_obs, reward, terminated, truncated, info = env.step(action)
                state = observation_to_state(next_obs)
                total_reward += float(reward)
                ego = env.unwrapped.vehicle
                crashed = crashed or bool(ego is not None and getattr(ego, "crashed", False))
                arrived = arrived or bool(info.get("arrived", False))
                if terminated or truncated:
                    break
                time.sleep(0.03)

            rewards.append(total_reward)
            collisions += int(crashed)
            arrivals += int(arrived)
            print(f"Episode {ep}: reward={total_reward:.2f}, collision={crashed}, arrived={arrived}")

    finally:
        env.close()

    print("\\nEvaluation summary")
    print(f"Mean reward:    {np.mean(rewards):.2f}")
    print(f"Collision rate: {collisions / episodes:.1%}")
    print(f"Arrival rate:   {arrivals / episodes:.1%}")


if __name__ == "__main__":
    main()
