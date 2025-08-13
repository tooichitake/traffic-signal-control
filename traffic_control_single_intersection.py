#!/usr/bin/env python
"""
Traffic Signal Control with Q-Learning
Single long episode training - matching original paper implementation
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import warnings

# Import configuration
from config.config import MODE, TRAIN_CONFIG, TEST_CONFIG, NETWORK, SYSTEM

# Suppress warnings if configured
if SYSTEM['suppress_warnings']:
    warnings.filterwarnings('ignore')

# Set SUMO_HOME
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    if os.path.exists("/usr/share/sumo"):
        os.environ["SUMO_HOME"] = "/usr/share/sumo"
        tools = os.path.join(os.environ["SUMO_HOME"], "tools")
        sys.path.append(tools)

from sumo_rl import SumoEnvironment
from sumo_rl.agents import QLAgent
from sumo_rl.exploration import EpsilonGreedy


class ExperimentManager:
    """Manage experiment folders and plots"""
    
    def __init__(self):
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)
        self.exp_dir = self._get_next_exp_dir()
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_next_exp_dir(self):
        """Get the next experiment directory number"""
        existing_exps = [d for d in self.results_dir.iterdir() if d.is_dir() and d.name.startswith("exp")]
        if not existing_exps:
            return self.results_dir / "exp1"
        
        exp_nums = []
        for exp in existing_exps:
            try:
                num = int(exp.name[3:])
                exp_nums.append(num)
            except:
                pass
        
        next_num = max(exp_nums) + 1 if exp_nums else 1
        return self.results_dir / f"exp{next_num}"
    
    def plot_single_episode_results(self, csv_file):
        """Generate plots for single episode training (like original paper)"""
        
        if not csv_file.exists():
            print(f"CSV file not found: {csv_file}")
            return
        
        df = pd.read_csv(csv_file)
        
        # Create plots similar to original paper
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Total Waiting Time (original paper style)
        ax = axes[0, 0]
        ax.plot(df['step'], df['system_total_waiting_time'], 
                linewidth=0.5, alpha=0.8, color='blue')
        ax.set_xlabel('Time Step (s)')
        ax.set_ylabel('Total Waiting Time of Vehicles (s)')
        ax.set_title('System Total Waiting Time')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, len(df) * 5)  # Convert to seconds
        
        # Plot 2: Mean Waiting Time
        ax = axes[0, 1]
        ax.plot(df['step'], df['system_mean_waiting_time'], 
                linewidth=0.5, alpha=0.8, color='orange')
        ax.set_xlabel('Time Step (s)')
        ax.set_ylabel('Mean Waiting Time (s)')
        ax.set_title('System Mean Waiting Time')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Smoothed Total Waiting Time
        ax = axes[1, 0]
        window_size = min(1000, len(df) // 10)
        if window_size > 1:
            smoothed = df['system_total_waiting_time'].rolling(
                window=window_size, min_periods=1).mean()
            ax.plot(df['step'], df['system_total_waiting_time'], 
                   linewidth=0.2, alpha=0.3, color='blue', label='Raw')
            ax.plot(df['step'], smoothed, 
                   linewidth=2, alpha=0.9, color='darkblue', 
                   label=f'Moving Average (window={window_size})')
            ax.set_xlabel('Time Step (s)')
            ax.set_ylabel('Total Waiting Time (s)')
            ax.set_title('Smoothed Total Waiting Time')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Plot 4: Total Stopped Vehicles
        ax = axes[1, 1]
        if 'agents_total_stopped' in df.columns:
            ax.plot(df['step'], df['agents_total_stopped'], 
                   linewidth=0.5, alpha=0.8, color='red')
        elif 'system_total_stopped' in df.columns:
            ax.plot(df['step'], df['system_total_stopped'], 
                   linewidth=0.5, alpha=0.8, color='red')
        ax.set_xlabel('Time Step (s)')
        ax.set_ylabel('Number of Stopped Vehicles')
        ax.set_title('Total Stopped Vehicles')
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('Single Episode Q-Learning Training Results')
        plt.tight_layout()
        
        # Save to exp folder
        plot_file = self.exp_dir / 'training_results.png'
        plt.savefig(plot_file, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Training results plot saved: {plot_file}")
        
        # Analyze learning trend
        self._analyze_learning_trend(df)
    
    def _analyze_learning_trend(self, df):
        """Analyze learning trend"""
        print("\n" + "="*70)
        print(" LEARNING TREND ANALYSIS")
        print("="*70)
        
        # Split data into segments
        num_segments = min(10, len(df) // 100)
        if num_segments > 1:
            segment_size = len(df) // num_segments
            
            segments_data = []
            for i in range(num_segments):
                start_idx = i * segment_size
                end_idx = min((i + 1) * segment_size, len(df))
                segment_data = df.iloc[start_idx:end_idx]
                avg_wait = segment_data['system_total_waiting_time'].mean()
                segments_data.append({
                    'segment': i + 1,
                    'start_step': start_idx * 5,  # Convert to seconds
                    'end_step': end_idx * 5,
                    'avg_waiting_time': avg_wait
                })
                print(f"Segment {i+1}/{num_segments} (steps {start_idx*5}-{end_idx*5}s): "
                      f"Avg waiting time = {avg_wait:.1f}s")
            
            # Calculate improvement
            if len(segments_data) > 1:
                initial_avg = segments_data[0]['avg_waiting_time']
                final_avg = segments_data[-1]['avg_waiting_time']
                improvement = ((initial_avg - final_avg) / initial_avg) * 100
                print(f"\nOverall improvement: {improvement:.1f}% "
                      f"(Initial: {initial_avg:.1f}s → Final: {final_avg:.1f}s)")
                
                if improvement > 20:
                    print("✓ Good learning performance! Waiting time significantly reduced")
                elif improvement > 0:
                    print("✓ Some improvement, may need longer training")
                else:
                    print("⚠ No clear improvement, check parameters")


class SafeQLAgent(QLAgent):
    """Modified QLAgent that handles unseen states gracefully"""
    
    def act(self):
        """Choose action, initializing Q-values for new states"""
        # Initialize Q-values for new state if not seen before
        if self.state not in self.q_table:
            self.q_table[self.state] = [0 for _ in range(self.action_space.n)]
        
        # Now safe to call parent's act method
        return super().act()


def train_single_episode():
    """Single long episode training"""
    
    print("\n" + "="*70)
    print(" SINGLE EPISODE Q-LEARNING TRAINING")
    print("="*70)
    
    # Create experiment manager
    exp_manager = ExperimentManager()
    
    # Enable libsumo for acceleration
    if not TRAIN_CONFIG.get('use_gui', False):
        os.environ['LIBSUMO_AS_TRACI'] = '1'
        print("✓ Using libsumo for fast training")
    
    cfg = TRAIN_CONFIG
    
    # Experiment info
    experiment_time = str(datetime.now()).split(".")[0]
    out_csv = exp_manager.exp_dir / f"ql_single_{experiment_time.replace(' ', '_').replace(':', '-')}"
    
    print(f"\nExperiment directory: {exp_manager.exp_dir}")
    print(f"Configuration:")
    print(f"  Simulation duration: {cfg['num_seconds']} seconds")
    print(f"  Decision interval: {cfg.get('delta_time', 5)} seconds")
    print(f"  Total decision steps: {cfg['num_seconds'] // cfg.get('delta_time', 5)}")
    print(f"  Learning rate (alpha): {cfg['alpha']}")
    print(f"  Discount factor (gamma): {cfg['gamma']}")
    print(f"  Exploration rate (epsilon): {cfg['epsilon']} -> {cfg['min_epsilon']}")
    print("-"*70)
    
    # Save configuration
    config_file = exp_manager.exp_dir / "config.txt"
    with open(config_file, 'w') as f:
        f.write(f"Experiment Time: {experiment_time}\n")
        f.write(f"Mode: single_episode_training\n")
        f.write("="*50 + "\n")
        f.write("Training Configuration:\n")
        for key, value in cfg.items():
            f.write(f"  {key}: {value}\n")
    
    # Create environment
    env = SumoEnvironment(
        net_file=NETWORK['net_file'],
        route_file=NETWORK['route_file'],
        out_csv_name=str(out_csv),
        use_gui=cfg.get('use_gui', False),
        num_seconds=cfg['num_seconds'],
        delta_time=cfg.get('delta_time', 5),
        min_green=cfg['min_green'],
        max_green=cfg['max_green'],
        yellow_time=cfg.get('yellow_time', 2),
        single_agent=cfg.get('single_agent', False)
    )
    
    print("\nStarting training...")
    print("Progress updates every 1000 steps")
    print("-"*70)
    
    # Initialize environment
    initial_states = env.reset()
    
    # Create Q-learning agents
    ql_agents = {
        ts: QLAgent(
            starting_state=env.encode(initial_states[ts], ts),
            state_space=env.observation_space,
            action_space=env.action_space,
            alpha=cfg['alpha'],
            gamma=cfg['gamma'],
            exploration_strategy=EpsilonGreedy(
                initial_epsilon=cfg['epsilon'],
                min_epsilon=cfg['min_epsilon'],
                decay=cfg['decay']
            ),
        )
        for ts in env.ts_ids
    }
    
    # Run single long episode
    done = {"__all__": False}
    total_reward = 0
    step_count = 0
    rewards_history = []
    
    while not done["__all__"]:
        # Get actions
        actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
        
        # Execute actions
        s, r, done, info = env.step(action=actions)
        
        # Learn
        step_reward = 0
        for agent_id in ql_agents.keys():
            ql_agents[agent_id].learn(
                next_state=env.encode(s[agent_id], agent_id),
                reward=r[agent_id]
            )
            step_reward += r[agent_id]
        
        total_reward += step_reward
        rewards_history.append(step_reward)
        step_count += 1
        
        # Progress update
        if step_count % 1000 == 0:
            current_epsilon = ql_agents[list(ql_agents.keys())[0]].exploration.epsilon
            avg_recent_reward = np.mean(rewards_history[-1000:]) if len(rewards_history) >= 1000 else np.mean(rewards_history)
            simulation_time = step_count * cfg.get('delta_time', 5)
            print(f"Step {step_count:6d} ({simulation_time:6d}s): "
                  f"Total reward = {total_reward:8.1f}, "
                  f"Recent avg = {avg_recent_reward:6.2f}, "
                  f"epsilon = {current_epsilon:.4f}")
    
    # Save CSV
    env.save_csv(str(out_csv), 1)
    csv_file = Path(str(out_csv) + "_conn0_ep1.csv")
    
    # Close environment
    env.close()
    
    # Save model
    model_data = {
        'q_tables': {ts: agent.q_table for ts, agent in ql_agents.items()},
        'state_space': env.observation_space,
        'action_space': env.action_space,
        'ts_ids': env.ts_ids,
        'total_reward': total_reward,
        'total_steps': step_count,
        'config': cfg
    }
    
    model_path = exp_manager.exp_dir / "model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\n✓ Model saved: {model_path}")
    
    # Save reward history
    rewards_df = pd.DataFrame({
        'step': range(1, len(rewards_history) + 1),
        'reward': rewards_history,
        'cumulative_reward': np.cumsum(rewards_history)
    })
    rewards_file = exp_manager.exp_dir / "rewards_history.csv"
    rewards_df.to_csv(rewards_file, index=False)
    
    # Generate plots
    if csv_file.exists():
        exp_manager.plot_single_episode_results(csv_file)
    
    # Print Q-table statistics
    print("\nQ-table statistics:")
    for ts, agent in ql_agents.items():
        num_states = len(agent.q_table)
        print(f"  {ts}: {num_states} states explored")
    
    # Final summary
    print("\n" + "="*70)
    print(" TRAINING COMPLETE!")
    print("="*70)
    print(f"✓ Experiment directory: {exp_manager.exp_dir}")
    print(f"✓ Total steps: {step_count}")
    print(f"✓ Total reward: {total_reward:.1f}")
    print(f"✓ Average reward per step: {total_reward/step_count:.3f}")
    print("="*70)


def test_with_gui():
    """Test trained model with GUI"""
    
    print("\n" + "="*70)
    print(" TEST MODE (With GUI Visualization)")
    print("="*70)
    
    # Disable libsumo for GUI
    os.environ['LIBSUMO_AS_TRACI'] = '0'
    print("✓ Using TraCI for GUI visualization")
    
    cfg = TEST_CONFIG
    
    # Find model
    model_path = None
    if 'model_path' in cfg and cfg['model_path']:
        model_path = Path(cfg['model_path'])
    else:
        # Find latest model
        results_dir = Path("results")
        if results_dir.exists():
            exp_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir() and d.name.startswith("exp")])
            for exp_dir in reversed(exp_dirs):
                model_file = exp_dir / "model.pkl"
                if model_file.exists():
                    model_path = model_file
                    break
    
    if not model_path or not model_path.exists():
        print("ERROR: No trained model found!")
        print("Please train a model first by setting MODE='train' in config.py")
        return
    
    # Load model
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    print(f"Loaded model: {model_path}")
    print(f"Test duration: {cfg['num_seconds']} seconds")
    print("-"*70)
    
    # Create test experiment directory
    exp_manager = ExperimentManager()
    experiment_time = str(datetime.now()).split(".")[0]
    out_csv = exp_manager.exp_dir / f"test_{experiment_time.replace(' ', '_').replace(':', '-')}"
    
    # Save test configuration
    config_file = exp_manager.exp_dir / "config.txt"
    with open(config_file, 'w') as f:
        f.write(f"Experiment Time: {experiment_time}\n")
        f.write(f"Mode: test\n")
        f.write(f"Model: {model_path}\n")
        f.write("="*50 + "\n")
        f.write("Test Configuration:\n")
        for key, value in cfg.items():
            f.write(f"  {key}: {value}\n")
    
    # Prepare GUI speed control
    gui_delay = cfg.get('gui_delay', 100)
    additional_cmd = f'--delay {gui_delay}'
    
    # Create environment with GUI
    env = SumoEnvironment(
        net_file=NETWORK['net_file'],
        route_file=NETWORK['route_file'],
        out_csv_name=str(out_csv),
        use_gui=True,  # Force GUI
        num_seconds=cfg['num_seconds'],
        delta_time=cfg.get('delta_time', 5),
        min_green=cfg.get('min_green', 10),
        max_green=cfg.get('max_green', 50),
        yellow_time=cfg.get('yellow_time', 2),
        single_agent=cfg.get('single_agent', False),
        sumo_seed=cfg.get('sumo_seed', 42),
        additional_sumo_cmd=additional_cmd  # Control simulation speed
    )
    
    print("\n🚦 SUMO GUI window opened!")
    print(f"   Simulation speed: {gui_delay}ms delay between steps")
    print(f"   (100ms = 10x speed, 1000ms = real-time)")
    print("   Watch the AI control traffic signals")
    print("   Press Ctrl+C to stop early\n")
    
    # Initialize
    initial_states = env.reset()
    
    # Create agents with loaded Q-tables (no exploration)
    ql_agents = {}
    for ts in env.ts_ids:
        ql_agents[ts] = SafeQLAgent(  # Use SafeQLAgent to handle unseen states
            starting_state=env.encode(initial_states[ts], ts),
            state_space=model_data['state_space'],
            action_space=model_data['action_space'],
            alpha=0.0,  # No learning during test
            gamma=model_data['config']['gamma'],
            exploration_strategy=EpsilonGreedy(
                initial_epsilon=0.0,  # No exploration
                min_epsilon=0.0,
                decay=1.0
            ),
        )
        
        # Load Q-table
        if ts in model_data['q_tables']:
            ql_agents[ts].q_table = model_data['q_tables'][ts]
    
    # Run test
    done = {"__all__": False}
    total_reward = 0
    step_count = 0
    
    try:
        while not done["__all__"]:
            # Get actions (greedy policy)
            actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
            
            # Execute
            s, r, done, _ = env.step(action=actions)
            
            # Update states (no learning)
            for agent_id in ql_agents.keys():
                ql_agents[agent_id].state = env.encode(s[agent_id], agent_id)
                total_reward += r[agent_id]
            
            step_count += 1
            
            # Progress update
            if step_count % 200 == 0:
                simulation_time = step_count * cfg.get('delta_time', 5)
                print(f"  Progress: {simulation_time/60:.1f} minutes, Reward = {total_reward:.1f}")
    
    except KeyboardInterrupt:
        print("\n⚠ Test interrupted by user")
    
    # Save CSV
    env.save_csv(str(out_csv), 1)
    
    # Close environment
    env.close()
    
    # Results
    print("\n" + "="*70)
    print(" TEST COMPLETE!")
    print("="*70)
    print(f"✓ Total reward: {total_reward:.1f}")
    print(f"✓ Results saved to: {exp_manager.exp_dir}")
    print("="*70)


def main():
    """Main function"""
    
    print("\n🚦 TRAFFIC SIGNAL Q-LEARNING CONTROL SYSTEM")
    print(f"   Mode: {MODE}")
    
    if MODE == 'train':
        train_single_episode()
    elif MODE == 'test':
        test_with_gui()
    else:
        print(f"ERROR: Unknown mode: {MODE}")
        print("   Please set MODE='train' or MODE='test' in config/config.py")


if __name__ == "__main__":
    main()