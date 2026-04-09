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

# Ensure Rust MCTS core is compiled and installed in the venv
# This is crucial for performance and correctness
echo "Building Rust MCTS core..."
cd rust_mcts_core
maturin develop --release -- -A warnings
cd ..

# Run the interactive play script
# Using -m allows it to correctly resolve the package structure
echo "Launching AlphaZero Play..."
python -m nano_alpha_zero.play "$@"
