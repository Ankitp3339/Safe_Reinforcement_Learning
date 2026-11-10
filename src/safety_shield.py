import numpy as np


def ego_speed(env):
    ego = env.unwrapped.vehicle
    if ego is None:
        return 0.0
    return float(ego.speed)


def ego_target_speed(env, obs):
    ego = env.unwrapped.vehicle
    if ego is None:
        return float(np.linalg.norm(np.asarray(obs[0][3:5], dtype=float)))
    return float(ego.target_speed)


class SafetySheild:
    """Predictive shield for intersection-v1 longitudinal actions.

    Actions are SLOWER (0), IDLE (1), and FASTER (2). Each one moves the
    cruise-control rung by at most one step. The predicted speed is that new
    rung, not target_speeds[action].
    """

    def __init__(self, target_speeds=(0.0, 4.5, 9.0), horizon=2.0, safe_distance=5.0):
        self.target_speeds = np.asarray(target_speeds, dtype=float)
        self.horizon = horizon
        self.safety_distance = safe_distance
        self.interventions = 0
        self.total_checks = 0

    def speed_to_index(self, speed):
        """Closest rung, using the same rounding as highway-env's MDPVehicle."""
        span = self.target_speeds[-1] - self.target_speeds[0]
        if span <= 1e-6:
            return 0
        scaled = (float(speed) - self.target_speeds[0]) / span
        index = int(np.round(scaled * (self.target_speeds.size - 1)))
        return int(np.clip(index, 0, self.target_speeds.size - 1))

    def predicted_target_speed(self, current_speed, action, held_target_speed):
        action = int(action)
        if action == 1:
            return float(held_target_speed)
        index = self.speed_to_index(current_speed)
        index += 1 if action == 2 else -1
        index = int(np.clip(index, 0, self.target_speeds.size - 1))
        return float(self.target_speeds[index])

    def _predicted_min_distance(self, obs, target_speed):
        ego = obs[0]
        if ego[0] < 0.5:
            return float("inf")

        ego_pos = ego[1:3]
        ego_vel = ego[3:5]
        heading = ego[5:7]
        speed = np.linalg.norm(ego_vel)

        if speed > 1e-6:
            direction = ego_vel / speed
        else:
            heading_norm = np.linalg.norm(heading)
            direction = heading / heading_norm if heading_norm > 1e-6 else np.array([1.0, 0.0])

        predicted_ego_vel = float(target_speed) * direction
        min_distance = float("inf")

        for vehicle in obs[1:]:
            if vehicle[0] < 0.5:
                continue
            relative_pos = vehicle[1:3] - ego_pos
            relative_vel = vehicle[3:5] - predicted_ego_vel
            vv = np.dot(relative_vel, relative_vel)
            if vv < 1e-8:
                t_closest = 0.0
            else:
                t_closest = np.clip(
                    -np.dot(relative_pos, relative_vel) / vv,
                    0.0,
                    self.horizon,
                )
            future_relative_pos = relative_pos + relative_vel * t_closest
            distance = np.linalg.norm(future_relative_pos)
            min_distance = min(min_distance, distance)

        return min_distance

    def is_safe(self, obs, target_speed):
        return self._predicted_min_distance(obs, target_speed) >= self.safety_distance

    def filter_action(self, obs, proposed_action, current_speed, held_target_speed):
        self.total_checks += 1
        proposed_action = int(proposed_action)
        predicted = {
            action: self.predicted_target_speed(current_speed, action, held_target_speed)
            for action in range(len(self.target_speeds))
        }

        if self.is_safe(obs, predicted[proposed_action]):
            return proposed_action

        # Slowest safe rung first. Ties keep the lower action index (SLOWER).
        for action in sorted(predicted, key=lambda a: (predicted[a], a)):
            if self.is_safe(obs, predicted[action]):
                self.interventions += 1
                return action

        self.interventions += 1
        return min(predicted, key=lambda a: (predicted[a], a))
