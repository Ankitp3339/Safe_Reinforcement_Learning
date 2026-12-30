"""Apply relative target-speed actions consistently with the project policy."""

import numpy as np

from src.config import SPEED_CHANGES


def apply_relative_speed_action(env, action):
    """Apply action 0/1/2 as -4.5/0/+4.5 m/s to the current target speed.

    Highway-Env's built-in MDPVehicle applies FASTER/SLOWER relative to the
    vehicle's actual speed. This helper instead applies the change relative to
    its current target speed, then the environment receives IDLE to preserve
    that target while its normal controller updates the actual speed.
    """
    action = int(action)
    if action < 0 or action >= len(SPEED_CHANGES):
        raise ValueError(
            f"Invalid action {action}; expected an integer from 0 to {len(SPEED_CHANGES) - 1}."
        )

    ego = env.unwrapped.vehicle
    if ego is None:
        raise RuntimeError("Cannot apply a relative speed action before the ego vehicle is initialized.")

    target_speeds = np.asarray(ego.target_speeds, dtype=float)
    if target_speeds.size == 0:
        raise ValueError("The ego vehicle has no configured target speeds.")

    current_target = float(ego.target_speed)
    requested_target = current_target + float(SPEED_CHANGES[action])
    requested_target = float(np.clip(
        requested_target, np.min(target_speeds), np.max(target_speeds)
    ))

    # Snap to one of the environment's supported discrete target speeds.
    speed_index = int(np.argmin(np.abs(target_speeds - requested_target)))
    ego.speed_index = speed_index
    ego.target_speed = float(target_speeds[speed_index])
