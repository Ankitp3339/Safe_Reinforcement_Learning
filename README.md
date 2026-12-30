
## Installation

```bash
pip install -r requirements.txt
```

## Usage

# Training
python train.py q_learning
python train.py q_learning_shield
python train.py dqn
python train.py dqn_shield
python train.py double_dqn
python train.py double_dqn_shield

# Evaluation
python evaluate.py q_learning
python evaluate.py q_learning_shield
python evaluate.py dqn
python evaluate.py dqn_shield
python evaluate.py double_dqn
python evaluate.py double_dqn_shield
## Relative target-speed actions

The agent uses three relative actions:

- `0`: decrease the current target speed by 4.5 m/s
- `1`: keep the current target speed unchanged
- `2`: increase the current target speed by 4.5 m/s

The target speed is clipped to the configured range `[0, 9]` m/s. The vehicle's
actual speed changes gradually through Highway-Env's normal speed controller.
Training and evaluation both apply the same relative-action helper, and the
Safety Shield predicts the same target-speed changes.
