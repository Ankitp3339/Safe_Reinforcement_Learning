from collections import deque
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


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
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        replay_capacity=50_000,
        target_update_every=500,
        seed=42,
    ):
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.target_update_every = int(target_update_every)
        self.gradient_steps = 0

        # Online network: learns Q-values.
        self.online = self._build_model(learning_rate)

        # Target network: provides more stable Q-learning targets.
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
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss=keras.losses.Huber(),
        )
        return model

    def act(self, state, explore=True):
        # Epsilon-greedy: sometimes explore, otherwise choose the best Q-value.
        if explore and random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        state_batch = np.asarray(state, dtype=np.float32).reshape(1, -1)
        q_values = self.online(state_batch, training=False).numpy()[0]
        return int(np.argmax(q_values))

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)

    def _bellman_target(self, rewards, next_states, dones):
        """DQN target: the target network both selects and evaluates the next action."""
        next_q_values = self.target(next_states, training=False).numpy()
        max_next_q = np.max(next_q_values, axis=1)
        return rewards + self.gamma * (1.0 - dones) * max_next_q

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
        # .keras is TensorFlow/Keras' native model format.
        self.online.save(path)

    def load(self, path):
        self.online = keras.models.load_model(path)
        self.target = keras.models.clone_model(self.online)
        self.target.set_weights(self.online.get_weights())
