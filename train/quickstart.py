"""
Quick start script for training and testing your RL agent.

Usage:
    # Quick training (reduced timesteps for testing)
    python quickstart.py --mode train --env hit --quick
    
    # Full training
    python quickstart.py --mode train --env hit
    
    # Test trained model
    python quickstart.py --mode test --env hit --model_path trained_models_sac/hit/final
    
    # Train all environments
    python quickstart.py --mode train_all --algorithm SAC
"""

import os
import sys
from pathlib import Path
from argparse import ArgumentParser
import subprocess


def setup_environment():
    """Check if all dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = {
        'torch': 'PyTorch',
        'stable_baselines3': 'Stable Baselines3',
        'mujoco': 'MuJoCo',
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name} found")
        except ImportError:
            missing.append(name)
            print(f"✗ {name} missing")
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All dependencies installed!\n")
    return True


def quick_train(env: str, algorithm: str = "SAC"):
    """Quick training with reduced timesteps for testing."""
    print(f"\n{'='*60}")
    print(f"Quick Training on {env} environment with {algorithm}")
    print(f"{'='*60}\n")
    
    if algorithm.upper() == "SAC":
        cmd = [
            sys.executable, "train_sac_mujoco.py",
            "--env", env,
            "--total_timesteps", "50000",  # Reduced for quick testing
            "--save_freq", "10000",
        ]
    else:  # PPO
        cmd = [
            sys.executable, "train_ppo_mjx.py",
            "--env", env,
            "--total_timesteps", "100000",  # Reduced for quick testing
            "--n_envs", "512",
        ]
    
    print(f"Running: {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)
    
    print(f"\n✓ Quick training completed!")
    print(f"Model saved to: trained_models_{algorithm.lower()}/{env}/final/")


def full_train(env: str, algorithm: str = "SAC"):
    """Full training with recommended timesteps."""
    print(f"\n{'='*60}")
    print(f"Full Training on {env} environment with {algorithm}")
    print(f"{'='*60}\n")
    
    if algorithm.upper() == "SAC":
        cmd = [
            sys.executable, "train_sac_mujoco.py",
            "--env", env,
            "--total_timesteps", "1000000",
        ]
    else:  # PPO
        cmd = [
            sys.executable, "train_ppo_mjx.py",
            "--env", env,
            "--total_timesteps", "5000000",
            "--n_envs", "2048",
        ]
    
    print(f"Running: {' '.join(cmd)}\n")
    print("This may take several hours. Monitor with tensorboard:")
    
    if algorithm.upper() == "SAC":
        print("  tensorboard --logdir logs/tensorboard_sac")
    else:
        print("  tensorboard --logdir logs/tensorboard")
    
    print()
    subprocess.run(cmd, check=True)
    
    print(f"\n✓ Full training completed!")


def test_model(env: str, model_path: str, algorithm: str = "SAC"):
    """Test a trained model."""
    print(f"\n{'='*60}")
    print(f"Testing {algorithm} model on {env} environment")
    print(f"{'='*60}\n")
    
    if algorithm.upper() == "SAC":
        cmd = [
            sys.executable, "train_sac_mujoco.py",
            "--eval",
            "--env", env,
            "--model_path", model_path,
            "--n_eval_episodes", "10",
            "--render",
        ]
    else:  # PPO
        cmd = [
            sys.executable, "train_ppo_mjx.py",
            "--eval",
            "--env", env,
            "--model_path", model_path,
            "--n_eval_episodes", "10",
        ]
    
    print(f"Running: {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)


def train_all(algorithm: str = "SAC", quick: bool = False):
    """Train on all three environments."""
    print(f"\n{'='*60}")
    print(f"Training on ALL environments with {algorithm}")
    print(f"{'='*60}\n")
    
    environments = ["hit", "defend", "prepare"]
    
    for i, env in enumerate(environments, 1):
        print(f"\n[{i}/3] Training {env}...")
        if quick:
            quick_train(env, algorithm)
        else:
            full_train(env, algorithm)
        print(f"✓ {env} completed\n")
    
    print(f"\n{'='*60}")
    print("All training completed!")
    print(f"{'='*60}\n")
    
    # Generate visualizations
    print("Generating visualizations...")
    for env in environments:
        try:
            if algorithm.upper() == "SAC":
                log_dir = f"logs/tensorboard_sac/SAC_1"
            else:
                log_dir = f"logs/tensorboard/PPO_1"
            
            subprocess.run([
                sys.executable, "visualize_performance.py",
                "--mode", "tensorboard",
                "--log_dir", log_dir,
                "--save_path", f"visualizations/{env}_training.png"
            ], check=False)  # Don't fail if visualization fails
        except Exception as e:
            print(f"Warning: Visualization for {env} failed: {e}")
    
    print("\n✓ All done! Check visualizations/ directory for plots")


def setup_agent_builder(algorithm: str = "SAC"):
    """Help set up agent_builder.py with trained models."""
    print(f"\n{'='*60}")
    print("Setting up agent_builder.py")
    print(f"{'='*60}\n")
    
    agent_builder_path = Path("air_hockey_agent/agent_builder.py")
    
    if not agent_builder_path.exists():
        print(f"Error: {agent_builder_path} not found!")
        return
    
    # Create rl_agent.py if it doesn't exist
    rl_agent_path = Path("air_hockey_agent/rl_agent.py")
    if not rl_agent_path.exists():
        print("Creating rl_agent.py...")
        print("Please use the rl_agent.py script provided separately")
    
    print("\nTo use your trained models, update agent_builder.py:")
    print("\n" + "="*60)
    print("""
from air_hockey_agent.rl_agent import build_rl_agent

def build_agent(env_info, **kwargs):
    return build_rl_agent(
        env_info,
        model_dir="trained_models_sac",  # or "trained_models" for PPO
        algorithm="SAC",  # or "PPO"
        **kwargs
    )
""")
    print("="*60 + "\n")


def main():
    parser = ArgumentParser(description="Quick start for RL agent training")
    parser.add_argument("--mode", type=str, required=True,
                       choices=["train", "test", "train_all", "setup"],
                       help="Operation mode")
    parser.add_argument("--env", type=str, choices=["hit", "defend", "prepare"],
                       help="Environment (for train/test modes)")
    parser.add_argument("--algorithm", type=str, default="SAC",
                       choices=["SAC", "PPO"],
                       help="RL algorithm")
    parser.add_argument("--model_path", type=str,
                       help="Path to model (for test mode)")
    parser.add_argument("--quick", action="store_true",
                       help="Quick training with reduced timesteps")
    
    args = parser.parse_args()
    
    # Check dependencies
    if not setup_environment():
        return
    
    # Execute requested mode
    if args.mode == "train":
        if not args.env:
            print("Error: --env required for train mode")
            return
        
        if args.quick:
            quick_train(args.env, args.algorithm)
        else:
            full_train(args.env, args.algorithm)
    
    elif args.mode == "test":
        if not args.env or not args.model_path:
            print("Error: --env and --model_path required for test mode")
            return
        
        test_model(args.env, args.model_path, args.algorithm)
    
    elif args.mode == "train_all":
        train_all(args.algorithm, args.quick)
    
    elif args.mode == "setup":
        setup_agent_builder(args.algorithm)
    
    print("\n" + "="*60)
    print("Next steps:")
    print("="*60)
    
    if args.mode in ["train", "train_all"]:
        print("1. View training curves:")
        if args.algorithm.upper() == "SAC":
            print("   tensorboard --logdir logs/tensorboard_sac")
        else:
            print("   tensorboard --logdir logs/tensorboard")
        print("\n2. Test your model:")
        print(f"   python quickstart.py --mode test --env hit --model_path trained_models_{args.algorithm.lower()}/hit/final")
        print("\n3. Setup agent_builder.py:")
        print("   python quickstart.py --mode setup")
        print("\n4. Run official evaluation:")
        print("   python run.py -e hit defend prepare --n_episodes 10")
    
    elif args.mode == "test":
        print("Model tested successfully!")
        print("\nTo use in competition:")
        print("1. Setup agent_builder.py:")
        print("   python quickstart.py --mode setup")
        print("2. Run official evaluation:")
        print("   python run.py -e hit defend prepare --n_episodes 10")
    
    print()


if __name__ == "__main__":
    main()