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
# export RAYON_NUM_THREADS=1
# python -m nano_alpha_zero.training_manager \
#     --duration 60 \
#     --num-actors 6 \
#     --num-filters 64 \
#     --num-res-blocks 6 \
#     --games-per-actor 512 \
#     --save-every 200 \
#     --min-batch-size 5000000 \
#     --no-save-replay \
#     --no-wandb

# python -m nano_alpha_zero.training_manager \
#     --duration 60 \
#     --num-actors 8 \
#     --num-filters 64 \
#     --num-res-blocks 6 \
#     --games-per-actor 512 \
#     --save-every 200 \
#     --min-batch-size 5000000 \
#     --no-save-replay \
#     --no-wandb

# python -m nano_alpha_zero.training_manager \
#     --duration 60 \
#     --num-actors 8 \
#     --num-filters 64 \
#     --num-res-blocks 6 \
#     --games-per-actor 256 \
#     --save-every 200 \
#     --min-batch-size 5000000 \
#     --no-save-replay \
#     --no-wandb

python -m nano_alpha_zero.training_manager \
    --duration 300 \
    --num-actors 12 \
    --num-filters 64 \
    --num-res-blocks 6 \
    --games-per-actor 512 \
    --batch-size 512 \
    --save-every 200 \
    --min-batch-size 100000 \
    --no-save-replay \
    --draw-keep-prob 0.5 \
    # --no-wandb
    