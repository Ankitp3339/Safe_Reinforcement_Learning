import os
import time
import numpy as np
import gymnasium as gym
import highway_env

from src.config import CONFIG
from src.dqn_agent import DQNAgent
from src.observation import observation_to_state
from src.safety_shield import SafetySheild, ego_speed, ego_target_speed

ROOT = os.path.dirname(os.path.abspath(__file__))
BEST_MODEL_PATH = os.path.join(ROOT, "results", "dqn_model_best.keras")
LATEST_MODEL_PATH = os.path.join(ROOT, "results", "dqn_model.keras")


def main(episodes=20):
    if os.path.exists(BEST_MODEL_PATH):
        model_path = BEST_MODEL_PATH
    elif os.path.exists(LATEST_MODEL_PATH):
        model_path = LATEST_MODEL_PATH
    else:
        raise FileNotFoundError("No trained model found. Run python3 train.py first.")

    env = gym.make("intersection-v1", render_mode="human", config=CONFIG)
    obs, _ = env.reset()
    agent = DQNAgent(state_dim=np.asarray(obs).size, n_actions=env.action_space.n)
    agent.load(model_path)
    shield = SafetySheild(
        target_speeds=CONFIG["action"]["target_speeds"],
        horizon=2.0,
        safe_distance=5.0,
    )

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
                proposed = agent.act(state, explore=False)
                action = shield.filter_action(
                    obs=obs,
                    proposed_action=proposed,
                    current_speed=ego_speed(env),
                    held_target_speed=ego_target_speed(env, obs),
                )
                next_obs, reward, terminated, truncated, _info = env.step(action)
                state = observation_to_state(next_obs)
                obs = next_obs
                total_reward += float(reward)
                ego = env.unwrapped.vehicle
                crashed = crashed or bool(ego is not None and ego.crashed)
                arrived = arrived or bool(ego is not None and env.unwrapped.has_arrived(ego))
                if terminated or truncated:
                    break
                time.sleep(0.03)

            rewards.append(total_reward)
            collisions += int(crashed)
            arrivals += int(arrived)
            print(f"Episode {ep}: reward={total_reward:.2f}, collision={crashed}, arrived={arrived}")

    finally:
        env.close()

    print("\nEvaluation summary")
    print(f"Model:          {model_path}")
    print(f"Mean reward:    {np.mean(rewards):.2f}")
    print(f"Collision rate: {collisions / episodes:.1%}")
    print(f"Arrival rate:   {arrivals / episodes:.1%}")


if __name__ == "__main__":
    main()
