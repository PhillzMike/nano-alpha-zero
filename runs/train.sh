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

# Run the training script via the training_manager module
# Pass through all arguments from the bash script (e.g. --run my_exp)
python -m nano_alpha_zero.training_manager "$@"
