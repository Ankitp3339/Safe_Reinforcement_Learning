#!/usr/bin/env bash

# Run all six Safe Reinforcement Learning experiments:
# 100 training episodes each, followed by 100 evaluation episodes each.
# Run this script from the project root (the folder containing train.py and evaluate.py).

set -euo pipefail

TRAIN_EPISODES=1000
EVAL_EPISODES=100

EXPERIMENTS=(
  q_learning
  q_learning_shield
  dqn
  dqn_shield
  double_dqn
  double_dqn_shield
)

if [[ ! -f "train.py" || ! -f "evaluate.py" ]]; then
  echo "Error: train.py and evaluate.py must be in the current directory."
  echo "Change to your Safe_Reinforcement_Learning project folder and run this script again."
  exit 1
fi

PYTHON=${PYTHON:-python}

printf '\n========== TRAINING: %s EPISODES PER EXPERIMENT ==========\n' "$TRAIN_EPISODES"
for exp in "${EXPERIMENTS[@]}"; do
  printf '\n---- Training %s ----\n' "$exp"
  "$PYTHON" train.py "$exp" --episodes "$TRAIN_EPISODES"
done

printf '\n========== EVALUATION: %s EPISODES PER EXPERIMENT ==========\n' "$EVAL_EPISODES"
for exp in "${EXPERIMENTS[@]}"; do
  printf '\n---- Evaluating %s ----\n' "$exp"
  "$PYTHON" evaluate.py "$exp" --episodes "$EVAL_EPISODES"
done

printf '\n========== ALL SIX EXPERIMENTS COMPLETED ==========\n'
printf 'Training episodes:   %s total\n' "$((TRAIN_EPISODES * ${#EXPERIMENTS[@]}))"
printf 'Evaluation episodes: %s total\n' "$((EVAL_EPISODES * ${#EXPERIMENTS[@]}))"
