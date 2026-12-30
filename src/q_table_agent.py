"""Tabular Q-learning using a discretized four-direction traffic state.

The shared continuous state contains ego speed, position and heading, plus
distance and speed for the nearest vehicle in each relative direction.
Unvisited state-action pairs are treated as Q = 0.
"""

import random
import numpy as np

from src.observation import discretize_four_direction_state


class QTableAgent:
    """One-step Q-learning with an epsilon-greedy policy and a Q-table."""

    checkpoint_extension = ".npz"

    def __init__(
        self,
        state_dim,
        n_actions,
        learning_rate=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.0,
        seed=42,
        intervention_learning_rate=0.1,
        intervention_weight=2.0,

        **_unused,
    ):
        random.seed(seed)
        np.random.seed(seed)
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.alpha = float(learning_rate)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.q = {}
        self._td_errors = [] 
        self.intervention_learning_rate = float(intervention_learning_rate)
        self.intervention_weight = float(intervention_weight)

        # Separate intervention-risk estimates; these are not environment returns.
        self.intervention = {}

    # def _discretize(self, state):
    #     """Turn the scaled kinematics vector into one hashable state."""
    #     vehicles = np.asarray(state, dtype=np.float32).reshape(-1, 7).copy()
    #     vehicles[:, 1:3] *= 100.0
        # vehicles[:, 3:5] *= 20.0
        # ego = vehicles[0]
        # ego_speed = float(np.hypot(ego[3], ego[4]))
        # heading = float(np.arctan2(ego[6], ego[5]))
        # heading_bin = int(np.floor((heading + np.pi) / (np.pi / 2.0))) % 4

        # nearest_distance = None
        # nearest = None
        # for vehicle in vehicles[1:]:
        #     if vehicle[0] < 0.5:
        #         continue
        #     offset = vehicle[1:3] - ego[1:3]
        #     distance = float(np.hypot(offset[0], offset[1]))
        #     if nearest_distance is None or distance < nearest_distance:
        #         nearest_distance = distance
        #         nearest = vehicle

        # if nearest is None:
        #     distance_bin = 0
        #     direction_bin = 0
        #     other_speed_bin = 0
        # else:
        #     distance_bin = _distance_bin(nearest_distance)
        #     direction_bin = _direction_bin(ego, nearest)
        #     other_speed_bin = _speed_bin(float(np.hypot(nearest[3], nearest[4])))

        # return (
        #     _speed_bin(ego_speed),
        #     _position_bin(float(ego[1])),
        #     _position_bin(float(ego[2])),
        #     heading_bin,
        #     distance_bin,
        #     direction_bin,
        #     other_speed_bin,
        # )

    def _discretize(self, state):
        """Bin the shared four-direction continuous state for the Q-table."""
        return discretize_four_direction_state(state)

    def act(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        key = self._discretize(state)
        adjusted_values = [
            self.q.get((key, action), 0.0)
             - self.intervention_weight * self.intervention.get((key, action), 0.0)
               for action in range(self.n_actions)]
        best = float(np.max(adjusted_values))
        choices = [action for action, value in enumerate(adjusted_values) 
                   if value == best]
        return int(random.choice(choices))

    def remember(self, state, action, reward, next_state, done):
        """Apply the Q-learning update for this transition immediately."""
        state_key = self._discretize(state)
        next_key = self._discretize(next_state)
        current = self.q.get((state_key, int(action)), 0.0)
        if done:
            target = float(reward)
        else:
            next_values = [
                self.q.get((next_key, action), 0.0) for action in range(self.n_actions)
            ]
            target = float(reward) + self.gamma * max(next_values)
        updated = current + self.alpha * (target - current)
        self.q[(state_key, int(action))] = round(updated, 2)
        self._td_errors.append(abs(target - current))

    def remember_intervention(self, state, proposed_action, was_unsafe):
        state_key = self._discretize(state)
        key = (state_key, int(proposed_action))

        previous = self.intervention.get(key, 0.0)
        label = 1.0 if was_unsafe else 0

        updated = previous + self.intervention_learning_rate * (
            label - previous
        )

        self.intervention[key] = float(updated)

    def learn(self):
        if not self._td_errors:
            return None
        loss = float(np.mean(self._td_errors))
        self._td_errors.clear()
        return loss

    def end_episode(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def set_learning_rate(self, learning_rate):
        self.alpha = float(learning_rate)

    def save(self, path):
        items = list(self.q.items())
        if items:
            keys = np.asarray(
                [[*state_key, action] for (state_key, action), _value in items],
                dtype=np.int16,
            )
            values = np.asarray([value for _key, value in items], dtype=np.float32)
        else:
            keys = np.zeros((0, 13), dtype=np.int16)
            values = np.zeros((0,), dtype=np.float32)

        intervention_items = list(self.intervention.items())
        if intervention_items:
            intervention_keys = np.asarray(
                [[*state_key, action]
                    for (state_key, action), _value in intervention_items],
                dtype=np.int16,
            )
            intervention_values = np.asarray(
                [value for _key, value in intervention_items], dtype=np.float32
            )
        else:
            intervention_keys = np.zeros((0, 13), dtype=np.int16)
            intervention_values = np.zeros((0,), dtype=np.float32)

        np.savez_compressed(
            path,
            keys=keys,
            values=values,
            intervention_keys=intervention_keys,
            intervention_values=intervention_values,
            intervention_learning_rate=np.asarray(self.intervention_learning_rate),
            intervention_weight=np.asarray(self.intervention_weight),
        )

    def load(self, path):
        with np.load(path) as data:
            keys = data["keys"]
            values = data["values"]
            if keys.ndim != 2 or (keys.shape[0] > 0 and keys.shape[1] != 13):
                raise ValueError(
                    "This Q-table checkpoint uses an older state representation. "
                    "Retrain with the 12-feature four-direction representation."
                )
            self.q = {
                (tuple(int(part) for part in row[:-1]), int(row[-1])): float(value)
                for row, value in zip(keys, values)
            }

            # Older checkpoints may contain only the normal Q-table.
            if "intervention_keys" in data.files:
                intervention_keys = data["intervention_keys"]
                intervention_values = data["intervention_values"]
                if intervention_keys.ndim != 2 or (
                    intervention_keys.shape[0] > 0 and intervention_keys.shape[1] != 13
                ):
                    raise ValueError(
                        "This intervention table uses an older state representation. "
                        "Retrain with the four-direction state."
                    )
                self.intervention = {
                    (tuple(int(part) for part in row[:-1]), int(row[-1])): float(value)
                    for row, value in zip(intervention_keys, intervention_values)
                }
            else:
                self.intervention = {}

            if "intervention_learning_rate" in data.files:
                self.intervention_learning_rate = float(data["intervention_learning_rate"])
            if "intervention_weight" in data.files:
                self.intervention_weight = float(data["intervention_weight"])


# def _position_bin(value):
#     return int(np.clip(np.floor((value + 65.0) / 10.0), 0, 12))


# def _speed_bin(speed):
#     if speed < 1.5:
#         return 0
#     if speed < 6.0:
#         return 1
#     if speed < 10.5:
#         return 2
#     return 3


# def _distance_bin(distance):
#     if distance < 8.0:
#         return 1
#     if distance < 15.0:
#         return 2
#     if distance < 25.0:
#         return 3
#     if distance < 40.0:
#         return 4
#     if distance < 70.0:
#         return 5
#     return 6


# def _direction_bin(ego, other):
#     """0 front, 1 back, 2 right, 3 left, in the ego heading frame."""
#     dx = float(other[1] - ego[1])
#     dy = float(other[2] - ego[2])
#     forward = float(ego[5]) * dx + float(ego[6]) * dy
#     right = float(ego[6]) * dx - float(ego[5]) * dy
#     if abs(forward) >= abs(right):
#         return 0 if forward >= 0.0 else 1
#     return 2 if right >= 0.0 else 3
