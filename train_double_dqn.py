"""Train the intersection agent with Double DQN.

Run from the project root:

    python train_double_dqn.py

This follows van Hasselt, Guez, and Silver, "Deep Reinforcement
Learning with Double Q-learning" (arXiv:1509.06461). The only change
from train.py is the Bellman target: the online network chooses the
next action, and the target network scores it. Results are written
next to the DQN files and do not overwrite them.
"""

from src.double_dqn_agent import DoubleDQNAgent
import train


def main():
    print("Training Double DQN (van Hasselt et al., 2016, arXiv:1509.06461).")
    train.main(agent_cls=DoubleDQNAgent, prefix="double_dqn")


if __name__ == "__main__":
    main()
