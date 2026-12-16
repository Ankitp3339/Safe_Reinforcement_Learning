#!/bin/bash

set -e

algorithms=(
    q_learning
    q_learning_shield
    dqn
    dqn_shield
    double_dqn
    double_dqn_shield
)

for algorithm in "${algorithms[@]}"; do
    echo "================================"
    echo "Starting: $algorithm"
    echo "Time: $(date)"

    time python evaluate.py "$algorithm"

    echo "Completed: $algorithm"
    echo "================================"
done

echo "All evaluations completed successfully!"