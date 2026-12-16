\#!/bin/bash

set -e

cd "$(dirname "$0")"

algorithms=(
    q_learning
    q_learning_shield
    dqn
    dqn_shield
    double_dqn
    double_dqn_shield
)

for algorithm in "${algorithms[@]}"; do
    echo "=============Training $algorithm==================="
    echo "Starting: $algorithm"
    echo "Time: $(date)"

    time .venv/bin/python train.py "$algorithm"

    echo "Completed Training: $algorithm"
    
    echo "=============Evaluating $algorithm==================="
    echo "================================"
    echo "Starting: $algorithm"
    echo "Time: $(date)"

    time .venv/bin/python evaluate.py "$algorithm" --episodes=100

    echo "Completed Evaluating: $algorithm"
    echo "================================"
done

echo "All evaluations completed successfully!"
