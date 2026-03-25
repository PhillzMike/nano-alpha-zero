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

# Run the training script
python -m scripts.train
