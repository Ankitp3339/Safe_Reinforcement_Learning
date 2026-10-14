import gymnasium as gym
import highway_env

config = {
    "initial_vehicle_count": 15,
    "spawn_probability": 0.8,
    "duration": 20,
    "destination": "o1",
    "controlled_vehicles": 2,

    "observation": {
        "type": "Kinematics",
        "vehicles_count": 15,
        "features": [
            "presence",
            "x",
            "y",
            "vx",
            "vy",
            "cos_h",
            "sin_h"
        ],
        "absolute": True,
        "flatten": False,
    },

    "action": {
        "type": "DiscreteMetaAction",
        "longitudinal": True,
        "lateral": False,
        "target_speeds": [0, 4.5, 9],
    },

    "collision_reward": -5,
    "high_speed_reward": 1,
    "arrived_reward": 1,
}

env = gym.make("intersection-v1",render_mode="human", config = config)

obs, info = env.reset()
for i, row in enumerate(obs):
    print(f"Vehicle/slot {i}: {row}")
agent = env.unwrapped.controlled_vehicles[0]


print("=== OUR AGENT ===")
print("Object:", agent)
print("Type:", type(agent))

print("\n=== PROPERTIES ===")
print("Position:", agent.position)
print("Speed:", agent.speed)
print("Heading:", agent.heading)
print("Target speed:", agent.target_speed)

print("\n=== OBSERVATION ===")
print(obs)

print("\n=== OBSERVATION SHAPE ===")
print(obs.shape)

print("\n=== ACTION SPACE ===")
print(env.action_space)

print("\n=== ACTION INDEXES ===")
print(env.unwrapped.action_type.actions_indexes)

print("\n=== ACTIONS ===")
print(env.unwrapped.action_type.actions)

print("\n=== TARGET SPEEDS ===")
print(env.unwrapped.action_type.target_speeds)

config = env.unwrapped.config
      
print("=== REWARD ===")
print("collision_reward:", config["collision_reward"])
print("high_speed_reward:", config["high_speed_reward"])
print("arrived_reward:", config["arrived_reward"])
print("reward_speed_range:", config["reward_speed_range"])
print("normalize_reward:", config["normalize_reward"])

print("\n=== TERMINATION ===")
print("duration:", config["duration"])
print("offroad_terminal:", config["offroad_terminal"])


for step in range(100):
   action = env.action_space.sample()

   obs, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
       obs, info = env.reset()


print("Simulation frequency:",
      env.unwrapped.config["simulation_frequency"])

print("Policy frequency:",
      env.unwrapped.config["policy_frequency"])

print("Duration:",
      env.unwrapped.config["duration"])

print("Observation shape:", obs.shape)
for i, row in enumerate(obs):
    print(f"Vehicle/slot {i}: {row}")
env.close()
