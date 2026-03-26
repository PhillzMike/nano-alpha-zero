#!/bin/bash
# Move to the root of the project
cd "$(dirname "$0")/.."

# Ensure virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    if [ -f ".venv/bin/activate" ]; then
        source .venv/bin/activate
    else
        echo "Error: Virtual environment not found. Please set it up using uv."
        exit 1
    fi
fi

cd rust_mcts_core

maturin develop --release

cd ..

# Run the training script via the training_manager module
# Pass through all arguments from the bash script (e.g. --run my_exp)
python -m nano_alpha_zero.training_manager \
    --duration 1000 \
    --num-actors 8 \
    --num-filters 64 \
    --batch-size 1024 \
    --save-every 200
    