import time

try:
    from nano_alpha_zero.training_manager import run_parallel_training
    print("Successfully imported training manager.")
except ImportError as e:
    print(f"Error importing modules: {e}")

if __name__ == "__main__": 
    # --- Configuration ---
    TRAINING_DURATION_SECONDS = 300 # 12 hours
    PROFILING_ENABLED = True # Set to True to enable cProfile

    print("Python main script is running...")
    if PROFILING_ENABLED:
        print("PROFILING IS ENABLED. Performance data will be saved to the 'profiles/' directory.")
    
    print(f"Starting parallel training for {TRAINING_DURATION_SECONDS} seconds...")
    
    run_parallel_training(duration_seconds=TRAINING_DURATION_SECONDS, profile=PROFILING_ENABLED)

    print(f"\nTraining finished after {TRAINING_DURATION_SECONDS} seconds.")