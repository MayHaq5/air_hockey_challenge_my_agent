"""
CPU-Optimized SAC Training Script
- Reduced network sizes for faster training
- Smaller buffer and batch sizes
- Optimized for CPU performance
- Reasonable training times on CPU (2-4 hours per task)

Usage:
    python train_sac_cpu_optimized.py --env hit --total_timesteps 300000
"""

import os
import pickle
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from air_hockey_challenge.framework import AirHockeyChallengeWrapper


def make_env(env_name: str, seed: int = 0):
    """Create a single environment instance."""
    def _init():
        env = AirHockeyChallengeWrapper(
            env=env_name,
            interpolation_order=3,
        )
        env = Monitor(env)
        env.seed(seed)
        return env
    return _init


def train_sac_cpu(
    env_name: str,
    total_timesteps: int = 300_000,  # Reduced for CPU
    learning_rate: float = 3e-4,
    buffer_size: int = 200_000,  # Reduced for CPU
    batch_size: int = 128,  # Reduced for faster updates
    save_dir: str = "trained_models_sac_cpu",
    tensorboard_log: str = "logs/tensorboard_sac_cpu",
    save_freq: int = 25_000,
    normalize: bool = True,
    n_eval_episodes: int = 5,  # Reduced for faster evaluation
):
    """
    Train SAC agent optimized for CPU.
    
    CPU Optimizations:
    - Smaller neural networks (128x128 instead of 256x256)
    - Smaller replay buffer (200K instead of 1M)
    - Smaller batch size (128 instead of 256)
    - Fewer evaluation episodes
    - Reduced total timesteps with good performance
    """
    
    print(f"CPU-Optimized SAC Training on {env_name}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    
    # Set optimal number of threads for CPU
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    
    # Create save directory
    save_path = Path(save_dir) / env_name
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Create training environment
    env = DummyVecEnv([make_env(env_name, seed=i) for i in range(1)])
    
    # Wrap with VecNormalize
    if normalize:
        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
        )
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env(env_name, seed=100)])
    if normalize:
        eval_env = VecNormalize(
            eval_env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
            training=False,
        )
    
    # Create SAC model with smaller networks for CPU
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        verbose=1,
        tensorboard_log=tensorboard_log,
        policy_kwargs=dict(
            net_arch=dict(pi=[128, 128], qf=[128, 128]),  # Smaller networks
        ),
        device='cpu',  # Explicitly use CPU
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=str(save_path / "checkpoints"),
        name_prefix="sac_model",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(save_path / "best_model"),
        log_path=str(save_path / "eval_logs"),
        eval_freq=5000,  # More frequent evaluation
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )
    
    # Train the model
    print("\nStarting training...")
    print("Estimated time: 2-4 hours on modern CPU")
    print("Monitor progress with: tensorboard --logdir logs/tensorboard_sac_cpu\n")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True,
    )
    
    # Save final model
    final_path = save_path / "final"
    final_path.mkdir(exist_ok=True)
    model.save(final_path / "model")
    
    if isinstance(env, VecNormalize):
        env.save(final_path / "vecnormalize.pkl")
    
    print(f"\nTraining complete! Model saved to {final_path}")
    
    return model, env


def evaluate_model(
    env_name: str,
    model_path: str,
    n_eval_episodes: int = 10,
    render: bool = False,
):
    """Evaluate a trained SAC model."""
    
    print(f"\nEvaluating CPU-optimized SAC model on {env_name}")
    
    # Load model
    model = SAC.load(Path(model_path) / "model")
    
    # Load normalizer if exists
    normalizer_path = Path(model_path) / "vecnormalize.pkl"
    
    # Create environment
    env = AirHockeyChallengeWrapper(env=env_name, interpolation_order=3)
    env = Monitor(env)
    
    if normalizer_path.exists():
        env = DummyVecEnv([lambda: env])
        env = VecNormalize.load(normalizer_path, env)
        env.training = False
        env.norm_reward = False
    
    # Evaluation loop
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    for ep in range(n_eval_episodes):
        obs = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            
            if render:
                env.render()
            
            if isinstance(env, VecNormalize):
                episode_reward += reward[0]
            else:
                episode_reward += reward
                
            episode_length += 1
            
            if isinstance(done, np.ndarray):
                done = done[0]
                
            if done:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"Episode {ep + 1}/{n_eval_episodes}: Reward={episode_reward:.2f}, Length={episode_length}")
    
    # Print statistics
    print("\n" + "="*50)
    print("Evaluation Results:")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print("="*50)
    
    env.close()
    
    return episode_rewards, episode_lengths


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--env", type=str, default="hit", choices=["hit", "defend", "prepare"])
    parser.add_argument("--total_timesteps", type=int, default=300_000)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--buffer_size", type=int, default=200_000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--save_dir", type=str, default="trained_models_sac_cpu")
    parser.add_argument("--eval", action="store_true", help="Evaluate existing model")
    parser.add_argument("--model_path", type=str, help="Path to model for evaluation")
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true", help="Render during evaluation")
    
    args = parser.parse_args()
    
    if args.eval:
        if not args.model_path:
            print("Error: --model_path required for evaluation")
        else:
            evaluate_model(args.env, args.model_path, args.n_eval_episodes, args.render)
    else:
        print("\n" + "="*60)
        print("CPU-Optimized SAC Training")
        print("="*60)
        print(f"\nSettings optimized for CPU training:")
        print(f"  - Network size: 128x128 (vs 256x256)")
        print(f"  - Buffer size: {args.buffer_size:,} (vs 1M)")
        print(f"  - Batch size: {args.batch_size} (vs 256)")
        print(f"  - Total steps: {args.total_timesteps:,}")
        print(f"\nExpected training time: 2-4 hours")
        print("="*60 + "\n")
        
        train_sac_cpu(
            env_name=args.env,
            total_timesteps=args.total_timesteps,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            save_dir=args.save_dir,
        )