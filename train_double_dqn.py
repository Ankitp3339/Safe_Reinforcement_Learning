"""Train Double Q-network with shielding.

Same run as:

    python train.py double_dqn_shield

Training data is written to results/double_dqn_shield/.
"""

import train


def main():
    train.run_experiment("double_dqn_shield")


if __name__ == "__main__":
    main()
