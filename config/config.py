"""
Configuration file for Traffic Control System
Based on experiments/ql_single-intersection.py default parameters
"""

# =====================================
# MODE SELECTION
# =====================================
# Choose 'train' or 'test'
# MODE = 'train'  # Training mode: single long episode
MODE = 'test'  # Test mode: GUI visualization at human-readable speed

# =====================================
# TRAINING PARAMETERS
# =====================================
TRAIN_CONFIG = {
    # Simulation parameters
    'runs': 1,                     # Single long episode for continuous learning
    'num_seconds': 500000,         # Simulation duration (extended for full training)
    'delta_time': 5,               # Decision interval in seconds (steps = num_seconds/delta_time)
    'single_agent': False,          # Multi-agent by default
    'use_gui': False,              # No GUI for training (faster)
    
    # Q-Learning parameters (from original defaults)
    'alpha': 0.1,                  # Learning rate
    'gamma': 0.99,                 # Discount factor
    'epsilon': 0.05,               # Initial exploration rate (original default)
    'min_epsilon': 0.005,          # Minimum exploration rate (original default)
    'decay': 1.0,                  # Epsilon decay (1.0 = no decay within episode)
    
    # Traffic signal parameters
    'min_green': 10,               # Minimum green time (original default)
    'max_green': 50,               # Maximum green time (original default)
    'yellow_time': 2,              # Yellow time
}

# =====================================
# TESTING PARAMETERS
# =====================================
TEST_CONFIG = {
    'model_path': None,            # None = use latest model, or specify path
    'num_seconds': 10000,          # Test for shorter time with GUI (2000 steps with delta_time=5)
    'delta_time': 5,               # Should match training
    'sumo_seed': 42,               # Fixed seed for reproducible testing
    'gui_delay': 1000,             # Milliseconds delay between steps:
                                   # 1000ms = real-time (1 second per simulation second)  
                                   # 500ms = 2x speed
                                   # 100ms = 10x speed
                                   # 50ms = 20x speed
    
    # Should match training parameters
    'single_agent': False,
    'min_green': 10,
    'max_green': 50,
    'yellow_time': 2,
}

# =====================================
# NETWORK CONFIGURATION
# =====================================
NETWORK = {
    'net_file': 'sumo_rl/nets/single-intersection/single-intersection.net.xml',
    'route_file': 'sumo_rl/nets/single-intersection/single-intersection-extended.rou.xml',  # Extended to match training duration
}

# =====================================
# SYSTEM SETTINGS
# =====================================
SYSTEM = {
    'suppress_warnings': True,      # Suppress font and other warnings
}