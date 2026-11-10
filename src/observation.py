import numpy as np

# Same ranges as intersection-v1's default kinematics features.
# The shield still reads the raw observation, in metres.
_POSITION_SCALE = 100.0
_SPEED_SCALE = 20.0


def observation_to_state(obs):
    """Flatten kinematics and scale position and velocity to about [-1, 1]."""
    values = np.asarray(obs, dtype=np.float32).reshape(-1, 7).copy()
    values[:, 1:3] /= _POSITION_SCALE
    values[:, 3:5] /= _SPEED_SCALE
    return values.reshape(-1)
