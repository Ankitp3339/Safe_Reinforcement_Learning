"""Evaluate Double Q-network with shielding.

Same run as:

    python evaluate.py double_dqn_shield

Reads results/double_dqn_shield/ and writes
evaluate_results/double_dqn_shield/.
"""

import evaluate


def main(episodes=100):
    evaluate.run_experiment("double_dqn_shield", episodes=episodes)


if __name__ == "__main__":
    main()
