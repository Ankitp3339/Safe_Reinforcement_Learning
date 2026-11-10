import numpy as np

from src.dqn_agent import DQNAgent


class DoubleDQNAgent(DQNAgent):
    """Double DQN from van Hasselt, Guez, and Silver (2016), arXiv:1509.06461.

    The DQN target uses the target network twice:

        Y = R + gamma * max_a Q_target(s', a)

    Double DQN splits that max. The online network selects the action
    and the target network evaluates it (equation 5 of the paper):

        Y = R + gamma * Q_target(s', argmax_a Q_online(s', a))

    The target network is still a periodic copy of the online network.
    """

    def _bellman_target(self, rewards, next_states, dones):
        next_online_q = self.online(next_states, training=False).numpy()
        next_actions = np.argmax(next_online_q, axis=1)
        next_target_q = self.target(next_states, training=False).numpy()
        chosen_next_q = next_target_q[np.arange(next_target_q.shape[0]), next_actions]
        return rewards + self.gamma * (1.0 - dones) * chosen_next_q
