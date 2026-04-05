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
#     --games-per-actor 1024 \
#     --save-every 200 \
#     --min-batch-size 5000000 \
#     --no-save-replay \
#     --no-wandb

# Training Loop Parameters
TOTAL_HOURS=${1:-12}
HOUR_SECONDS=3600
COOLDOWN_SECONDS=60

echo "Starting ${TOTAL_HOURS}-Hour Production Training Loop..."
echo "Each iteration will run for 1 hour followed by a ${COOLDOWN_SECONDS}s cooldown."

for ((i=1; i<=TOTAL_HOURS; i++)); do
    echo "----------------------------------------------------------------"
    echo "🚀 Starting Iteration $i of $TOTAL_HOURS"
    echo "----------------------------------------------------------------"

    # Run the training manager for 1 hour
    # Note: --duration is in seconds
    python -m nano_alpha_zero.training_manager \
        --duration $HOUR_SECONDS \
        --num-actors 8 \
        --num-filters 64 \
        --num-res-blocks 6 \
        --games-per-actor 512 \
        --batch-size 512 \
        --save-every 200 \
        --min-batch-size 20000 \
        --draw-keep-prob 0.5 \
        --no-save-replay \
        --run prod-d6f64-v1

    echo "----------------------------------------------------------------"
    echo "✅ Iteration $i complete."
    if [ $i -lt $TOTAL_HOURS ]; then
        echo "💤 Cooling down for ${COOLDOWN_SECONDS}s before next run..."
        sleep $COOLDOWN_SECONDS
    fi
done

echo "🎉 All $TOTAL_HOURS iterations finished!"