"""Build the comparison figures used in REPORT.md.

Run from the project root after training and evaluation:

    python make_report_figures.py

Reads results/<experiment>/<experiment>_training_history.csv and
evaluate_results/<experiment>/evaluation_history.csv, and writes PNG
files to report_figures/.
"""

import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.experiments import EXPERIMENTS, evaluation_dir, training_dir

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(ROOT, "report_figures")
WINDOW = 100

LEARNERS = [
    ("q_learning", "Q-learning"),
    ("dqn", "DQN"),
    ("double_dqn", "Double DQN"),
]
OUTCOME_COLORS = {
    "Safe arrival": "#4C72B0",
    "Collision": "#C44E52",
    "Safe, not arrived": "#BBBBBB",
}
SHIELD_STYLE = {
    False: {"color": "#C44E52", "label": "Shield off"},
    True: {"color": "#4C72B0", "label": "Shield on"},
}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def column(rows, key):
    return np.asarray([float(row[key]) for row in rows], dtype=float)


def rolling_mean(values, window=WINDOW):
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for index in range(len(values)):
        start = max(0, index + 1 - window)
        out[index] = (cumulative[index + 1] - cumulative[start]) / (index + 1 - start)
    return out


def training_rows(name):
    return read_rows(os.path.join(training_dir(name), f"{name}_training_history.csv"))


def evaluation_rows(name):
    return read_rows(os.path.join(evaluation_dir(name), "evaluation_history.csv"))


def outcome_counts(rows):
    arrived = column(rows, "arrived").astype(int)
    collision = column(rows, "collision").astype(int)
    success = int(np.sum((arrived == 1) & (collision == 0)))
    crashed = int(np.sum(collision == 1))
    incomplete = int(np.sum((arrived == 0) & (collision == 0)))
    return success, crashed, incomplete


def plot_training_rate(key, title, ylabel, filename):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (base, label) in zip(axes, LEARNERS):
        for shielded in (False, True):
            name = f"{base}_shield" if shielded else base
            rows = training_rows(name)
            episodes = column(rows, "episode")
            values = rolling_mean(column(rows, key))
            style = SHIELD_STYLE[shielded]
            ax.plot(episodes, values, color=style["color"], linewidth=1.8, label=style["label"])
        ax.set_title(label)
        ax.set_xlabel("Training episode")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    path = os.path.join(FIGURES, filename)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_outcomes(rows_for, title, ylabel, filename):
    labels = []
    shares = {key: [] for key in OUTCOME_COLORS}
    for base, label in LEARNERS:
        for shielded in (False, True):
            name = f"{base}_shield" if shielded else base
            rows = rows_for(name)
            success, crashed, incomplete = outcome_counts(rows)
            total = len(rows)
            labels.append(f"{label}\n{'shield' if shielded else 'no shield'}")
            shares["Safe arrival"].append(success / total)
            shares["Collision"].append(crashed / total)
            shares["Safe, not arrived"].append(incomplete / total)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    positions = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for outcome, color in OUTCOME_COLORS.items():
        values = np.asarray(shares[outcome])
        bars = ax.bar(positions, values, bottom=bottom, color=color, label=outcome, width=0.65)
        for bar, value, base_value in zip(bars, values, bottom):
            if value >= 0.06:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base_value + value / 2,
                    f"{value:.0%}",
                    ha="center", va="center", fontsize=9,
                    color="white" if outcome != "Safe, not arrived" else "black",
                )
        bottom += values
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES, filename)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path



def plot_evaluation_metric(rows_for, key, title, ylabel, filename):
    """Compare a per-episode evaluation metric across all six experiments."""
    labels = []
    means = []
    stds = []
    for base, learner_label in LEARNERS:
        for shielded in (False, True):
            name = f"{base}_shield" if shielded else base
            rows = rows_for(name)
            if not rows:
                raise ValueError(f"No evaluation episodes found for {name}")
            values = column(rows, key)
            labels.append(f"{learner_label}\n{'shield' if shielded else 'no shield'}")
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    positions = np.arange(len(labels))
    colors = [SHIELD_STYLE[shielded]["color"] for _ in LEARNERS for shielded in (False, True)]
    bars = ax.bar(positions, means, yerr=stds, capsize=4, color=colors, width=0.68)
    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, mean in zip(bars, means):
        offset = 0.01 * max(1.0, max(means))
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            f"{mean:.2f}",
            ha="center", va="bottom", fontsize=9,
        )
    fig.tight_layout()
    path = os.path.join(FIGURES, filename)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_training_interventions(filename):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for (base, label), color in zip(LEARNERS, colors):
        rows = training_rows(f"{base}_shield")
        ax.plot(
            column(rows, "episode"),
            rolling_mean(column(rows, "shield_interventions")),
            color=color, linewidth=1.8, label=label,
        )
    ax.set_title(f"Shield interventions during training ({WINDOW}-episode moving average)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Overridden actions per episode")
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(FIGURES, filename)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_intersection(filename):
    """Render the start of one episode so the task can be shown in the report."""
    import gymnasium as gym
    import highway_env  # noqa: F401

    from src.config import CONFIG

    env = gym.make("intersection-v1", render_mode="rgb_array", config=CONFIG)
    env.reset(seed=42)
    for _ in range(3):
        env.step(1)
    frame = env.render()
    env.close()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(frame)
    ax.set_axis_off()
    fig.tight_layout()
    path = os.path.join(FIGURES, filename)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    missing = [
        name for name in EXPERIMENTS
        if not os.path.exists(os.path.join(training_dir(name), f"{name}_training_history.csv"))
        or not os.path.exists(os.path.join(evaluation_dir(name), "evaluation_history.csv"))
    ]
    if missing:
        raise SystemExit(f"Train and evaluate these experiments first: {', '.join(missing)}")

    os.makedirs(FIGURES, exist_ok=True)
    paths = [
        plot_intersection("fig1_intersection.png"),
        plot_training_rate(
            "success",
            f"Safe-arrival rate during training ({WINDOW}-episode moving average)",
            "Safe-arrival rate",
            "fig2_training_success.png",
        ),
        plot_training_rate(
            "collision",
            f"Collision rate during training ({WINDOW}-episode moving average)",
            "Collision rate",
            "fig3_training_collisions.png",
        ),
        plot_outcomes(
            training_rows,
            "Outcome of all 5,000 training episodes",
            "Share of training episodes",
            "fig4_training_outcomes.png",
        ),
        plot_training_interventions("fig5_training_interventions.png"),
        plot_outcomes(
            evaluation_rows,
            "Outcome of greedy evaluation episodes (best checkpoint)",
            "Share of evaluation episodes",
            "fig6_evaluation_outcomes.png",
        ),
        plot_evaluation_metric(
            evaluation_rows,
            "reward",
            "Mean reward during greedy evaluation (mean ± standard deviation)",
            "Mean episode reward",
            "fig7_evaluation_reward_comparison.png",
        ),
        plot_evaluation_metric(
            evaluation_rows,
            "steps",
            "Episode length during greedy evaluation (mean ± standard deviation)",
            "Steps per episode",
            "fig8_evaluation_episode_length_comparison.png",
        ),
    ]
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
