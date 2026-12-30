import os
from collections import deque
import random
from keras import losses
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.observation import discretize_four_direction_state


class ReplayBuffer:
    """Stores past transitions for experience replay."""

    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int32),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim,
        n_actions,
        learning_rate=1e-3,
        late_learning_rate=1e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        replay_capacity=50_000,
        target_update_every=500,
        seed=42,
        intervention_learning_rate=0.1,
        intervention_weight=2.0,
    ):
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)
        self.late_learning_rate = float(late_learning_rate)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.target_update_every = int(target_update_every)
        self.gradient_steps = 0
        self.intervention_learning_rate = float(intervention_learning_rate)
        self.intervention_weight = float(intervention_weight)

        # Separate intervention-risk estimates; these are not environment returns.
        self.intervention = {}

        # Online network: learns Q-values.
        self.online = self._build_model(learning_rate)
        self.online.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=learning_rate
            ),
            loss=keras.losses.Huber()
        )

        # Target network: provides more stable Q-value targets.
        self.target = self._build_model(learning_rate)
        self.target.set_weights(self.online.get_weights())

        self.memory = ReplayBuffer(replay_capacity)

    def _build_model(self, learning_rate):
        model = keras.Sequential([
            keras.Input(shape=(self.state_dim,)),
            layers.Dense(256, activation="relu"),
            layers.Dense(128, activation="relu"),
            layers.Dense(self.n_actions, activation="linear"),
            ])
        return model

    def _discretize(self, state):
        """Use the same binned four-direction key as tabular Q-learning."""
        return discretize_four_direction_state(state)

    def act(self, state, explore=True):
        # Epsilon-greedy: sometimes explore, otherwise choose the best Q-value.
        if explore and random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        state_batch = np.asarray(state, dtype=np.float32).reshape(1, -1)
        q_values = self.online(state_batch, training=False).numpy()[0]

        # Get the discretized state for intervention memory.
        state_key = self._discretize(state)

        # Adjust Q-values using learned intervention risk.
        adjusted_values = [
            q_values[action]
            - self.intervention_weight
            * self.intervention.get((state_key, action), 0.0)
            for action in range(self.n_actions)
        ]
        return int(np.argmax(adjusted_values))

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)

    def remember_intervention(self, state, proposed_action, was_unsafe):
        state_key = self._discretize(state)
        key = (state_key, int(proposed_action))

        previous = self.intervention.get(key, 0.0)
        label = 1.0 if was_unsafe else 0

        updated = previous + self.intervention_learning_rate * (
            label - previous
        )

        self.intervention[key] = float(updated)

    def _bellman_target(self, rewards, next_states, dones):
        """DQN target: the target network both selects and evaluates the next action."""
        next_q_values = self.target(next_states, training=False).numpy()
        max_next_q = np.max(next_q_values, axis=1)
        return rewards + self.gamma * (1.0 - dones) * max_next_q #y = r + γ(1 − d) maxₐ′ Q(s′, a′; θ⁻)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Current Q(s,a) predictions from the online network.
        all_current_q = self.online(states, training=False).numpy()
        target_q = self._bellman_target(rewards, next_states, dones)

        # Only the chosen action's target is changed; other action targets remain
        # at their current predictions. Keras performs the gradient update.
        all_current_q[np.arange(self.batch_size), actions] = target_q

        history = self.online.fit(
            states,
            all_current_q,
            epochs=1,
            batch_size=self.batch_size,
            verbose=0,
        )

        self.gradient_steps += 1
        if self.gradient_steps % self.target_update_every == 0:
            self.target.set_weights(self.online.get_weights())

        return float(history.history["loss"][-1])

    def end_episode(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def set_learning_rate(self, learning_rate):
        self.online.optimizer.learning_rate = float(learning_rate)

    def save(self, path):
        # Save the online neural network.
        self.online.save(path)

        # Save intervention memory separately.
        intervention_items = list(self.intervention.items())

        if intervention_items:
            intervention_keys = np.asarray(
                [
                    [*state_key, action]
                    for (state_key, action), value in intervention_items
                ],
                dtype=np.int16,
            )

            intervention_values = np.asarray(
                [value for key, value in intervention_items],
                dtype=np.float32,
            )
        else:
            intervention_keys = np.zeros((0, 13), dtype=np.int16)
            intervention_values = np.zeros((0,), dtype=np.float32)

        # Store intervention memory and its parameters.
        np.savez_compressed(
            f"{path}.intervention.npz",
            intervention_keys=intervention_keys,
            intervention_values=intervention_values,
            intervention_learning_rate=np.asarray(
                self.intervention_learning_rate
            ),
            intervention_weight=np.asarray(
                self.intervention_weight
            ),
        )

    def load(self, path):
        # Load the online neural network.
        self.online = keras.models.load_model(path)
        loaded_dim = int(self.online.input_shape[-1])
        if loaded_dim != self.state_dim:
            raise ValueError(
                f"Checkpoint expects {loaded_dim} input features, but this run "
                f"uses {self.state_dim}. Retrain using the shared four-direction state."
            )

        # Recreate the target network and synchronize its weights.
        self.target = keras.models.clone_model(self.online)
        self.target.set_weights(self.online.get_weights())

        # Load intervention memory if it exists.
        intervention_path = f"{path}.intervention.npz"

        if os.path.exists(intervention_path):

            with np.load(intervention_path) as data:

                intervention_keys = data["intervention_keys"]
                intervention_values = data["intervention_values"]
                if intervention_keys.ndim != 2 or (
                    intervention_keys.shape[0] > 0 and intervention_keys.shape[1] != 13
                ):
                    raise ValueError(
                        "This intervention sidecar uses an older state representation. "
                        "Retrain the agent with the four-direction continuous state."
                    )

                self.intervention = {
                    (
                        tuple(int(part) for part in row[:-1]),
                        int(row[-1])
                    ): float(value)
                    for row, value in zip(
                        intervention_keys,
                        intervention_values
                    )
                }

                self.intervention_learning_rate = float(
                    data["intervention_learning_rate"]
                )

                self.intervention_weight = float(
                    data["intervention_weight"]
                )

        else:
            # Older checkpoints may not contain intervention memory.
            self.intervention = {}


def _position_bin(value):
    return int(np.clip(np.floor((value + 65.0) / 10.0), 0, 12))


def _speed_bin(speed):
    if speed < 1.5:
        return 0
    if speed < 6.0:
        return 1
    if speed < 10.5:
        return 2
    return 3


def _distance_bin(distance):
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


def _direction_bin(ego, other):
    """0 front, 1 back, 2 right, 3 left, in the ego heading frame."""
    dx = float(other[1] - ego[1])
    dy = float(other[2] - ego[2])
    forward = float(ego[5]) * dx + float(ego[6]) * dy
    right = float(ego[6]) * dx - float(ego[5]) * dy
    if abs(forward) >= abs(right):
        return 0 if forward >= 0.0 else 1
    return 2 if right >= 0.0 else 3