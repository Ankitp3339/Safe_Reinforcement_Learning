import os

from src.dqn_agent import DQNAgent
from src.double_dqn_agent import DoubleDQNAgent
from src.q_table_agent import QTableAgent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPERIMENTS = {
    "q_learning": {
        "label": "Q-learning",
        "agent_cls": QTableAgent,
        "prefix": "q_learning",
        "learning_rate": 0.1,
        "late_learning_rate": 0.05,
    },
    "q_learning_shield": {
        "label": "Q-learning with shielding",
        "agent_cls": QTableAgent,
        "prefix": "q_learning_shield",
        "learning_rate": 0.1,
        "late_learning_rate": 0.05,
    },
    "dqn": {
        "label": "DQN",
        "agent_cls": DQNAgent,
        "prefix": "dqn",
    },
    "dqn_shield": {
        "label": "DQN with shielding",
        "agent_cls": DQNAgent,
        "prefix": "dqn_shield",
    },
    "double_dqn": {
        "label": "Double DQN",
        "agent_cls": DoubleDQNAgent,
        "prefix": "double_dqn",
    },
    "double_dqn_shield": {
        "label": "Double DQN with shielding",
        "agent_cls": DoubleDQNAgent,
        "prefix": "double_dqn_shield",
    },
}


def training_dir(name):
    return os.path.join(ROOT, "results", name)


def evaluation_dir(name):
    return os.path.join(ROOT, "evaluate_results", name)


def get_experiment(name, mode="training"):
    if name not in EXPERIMENTS:
        known = ", ".join(EXPERIMENTS)
        raise SystemExit(f"Unknown experiment '{name}'. Choose one of: {known}")

    if mode not in ("training", "evaluation"):
        raise ValueError("mode must be 'training' or 'evaluation'")

    spec = dict(EXPERIMENTS[name])
    spec["name"] = name

    # Shield is enabled during training only for shield experiments.
    # Shield is disabled during evaluation for every experiment.
    spec["use_shield"] = (
        name.endswith("_shield") and mode == "training"
    )

    spec["training_dir"] = training_dir(name)
    spec["evaluation_dir"] = evaluation_dir(name)

    return spec
