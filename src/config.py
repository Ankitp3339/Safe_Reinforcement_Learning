SPEED_CHANGES = (-4.5, 0.0, 4.5)  # SLOWER, IDLE, FASTER target-speed increments (m/s)

CONFIG = {
    "initial_vehicle_count": 2,
    "spawn_probability": 0.8,
    "duration": 40,
    "destination": "o1",
    "controlled_vehicles": 1,
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 15,
        "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
        "absolute": True,
        "normalize": False,
        "flatten": False,
    },
    "action": {
        # Agent actions are SLOWER / IDLE / FASTER; relative target-speed
        # increments are defined by SPEED_CHANGES above.
        "type": "DiscreteMetaAction",
        "longitudinal": True,
        "lateral": False,
        "target_speeds": [0, 4.5, 9],
    },
    "collision_reward": -15,
    "high_speed_reward": 0.2,
    "arrived_reward": 10,
}


UNNECESSARY_STOP_CONFIG = {
    "enabled": True,
    "speed_threshold": 0.5,          # m/s
    "minimum_stationary_time": 1.0,  # seconds before penalty starts
    "penalty_per_step": -0.1,
    "prediction_horizon": 3.0,       # seconds
    "safe_distance": 5.0,            # metres
    "prediction_dt": 0.1,             # seconds
}

