import numpy as np

_POSITION_SCALE = 100.0
_SPEED_SCALE = 20.0
_DIRECTIONS = ("front", "back", "right", "left")


def observation_to_state(obs):
    """Flatten kinematics and scale position and velocity to about [-1, 1]"""
    values = np.asarray(obs, dtype=np.float32).reshape(-1, 7).copy()
    values[:, 1:3] /= _POSITION_SCALE
    values[:, 3:5] /= _SPEED_SCALE
    return values.reshape(-1)


def four_direction_state(obs):
    """Return 13 continuous features shared by tabular and deep RL agents.

    Layout: ego speed, ego x, ego y, ego heading cosine and sine, followed by
    (distance, speed) for the nearest vehicle in front, back, right, left.
    Positions/distances are scaled by 100 and speeds by 20. An absent
    directional vehicle is represented by (0, 0). The 13 continuous features
    encode the same information as the 12 discrete Q-learning components.
    """
    vehicles = np.asarray(obs, dtype=np.float32).reshape(-1, 7)
    if vehicles.shape[0] == 0:
        raise ValueError("The kinematics observation contains no ego vehicle.")

    ego = vehicles[0]
    ego_x = float(ego[1])
    ego_y = float(ego[2])
    ego_speed = float(np.hypot(ego[3], ego[4]))
    heading = float(np.arctan2(ego[6], ego[5]))
    ego_cos = float(ego[5])
    ego_sin = float(ego[6])

    nearest = {direction: None for direction in _DIRECTIONS}
    nearest_distance = {direction: float("inf") for direction in _DIRECTIONS}

    for vehicle in vehicles[1:]:
        if vehicle[0] < 0.5:
            continue

        dx = float(vehicle[1]) - ego_x
        dy = float(vehicle[2]) - ego_y
        distance = float(np.hypot(dx, dy))

        # Relative coordinates in the ego vehicle's heading frame.
        forward = ego_cos * dx + ego_sin * dy
        right = ego_sin * dx - ego_cos * dy

        if abs(forward) >= abs(right):
            direction = "front" if forward >= 0.0 else "back"
        else:
            direction = "right" if right >= 0.0 else "left"

        if distance < nearest_distance[direction]:
            nearest_distance[direction] = distance
            nearest[direction] = vehicle

    features = [
        ego_speed / _SPEED_SCALE,
        ego_x / _POSITION_SCALE,
        ego_y / _POSITION_SCALE,
        ego_cos,
        ego_sin,
    ]

    for direction in _DIRECTIONS:
        vehicle = nearest[direction]
        if vehicle is None:
            features.extend((0.0, 0.0))
        else:
            other_speed = float(np.hypot(vehicle[3], vehicle[4]))
            features.extend((
                min(nearest_distance[direction] / _POSITION_SCALE, 1.0),
                other_speed / _SPEED_SCALE,
            ))

    return np.asarray(features, dtype=np.float32)


def discretize_four_direction_state(state):
    """Convert the shared 13 continuous features into 12 tabular bins."""
    values = np.asarray(state, dtype=np.float32).reshape(-1)
    if values.size != 13:
        raise ValueError(
            f"Expected 13 continuous four-direction features, received {values.size}."
        )

    def speed_bin(speed):
        if speed < 1.5:
            return 0
        if speed < 6.0:
            return 1
        if speed < 10.5:
            return 2
        return 3

    def position_bin(position):
        return int(np.clip(np.floor((position + 65.0) / 10.0), 0, 12))

    def distance_bin(distance):
        if distance < 8.0:
            return 1
        if distance < 15.0:
            return 2
        if distance < 25.0:
            return 3
        if distance < 40.0:
            return 4
        if distance < 70.0:
            return 5
        return 6

    heading = float(np.arctan2(values[4], values[3]))
    heading_bin = int(np.floor((heading + np.pi) / (np.pi / 2.0))) % 4

    components = [
        speed_bin(float(values[0]) * _SPEED_SCALE),
        position_bin(float(values[1]) * _POSITION_SCALE),
        position_bin(float(values[2]) * _POSITION_SCALE),
        heading_bin,
    ]

    for index in range(5, 13, 2):
        distance = float(values[index]) * _POSITION_SCALE
        other_speed = float(values[index + 1]) * _SPEED_SCALE
        # Zero distance is the explicit no-vehicle sentinel.
        components.extend((
            0 if distance <= 0.0 else distance_bin(distance),
            speed_bin(other_speed),
        ))

    return tuple(components)
