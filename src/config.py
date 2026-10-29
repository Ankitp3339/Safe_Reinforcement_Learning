CONFIG = {
    "initial_vehicle_count": 2,
    "spawn_probability": 0.8,
    "duration": 20,
    "destination": "o1",
    "controlled_vehicles": 1,
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 2,
        "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
        "absolute": True,
        "normalize": False,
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
