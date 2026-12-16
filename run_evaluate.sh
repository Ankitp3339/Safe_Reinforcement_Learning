<<<<<<< Updated upstream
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
=======
#!/usr/bin/env bash
# Run evaluation for every agent, one after another.
set -e
cd "$(dirname "$0")"

python evaluate.py q_learning
python evaluate.py q_learning_shield
python evaluate.py dqn
python evaluate.py dqn_shield
python evaluate.py double_dqn
python evaluate.py double_dqn_shield
>>>>>>> Stashed changes
