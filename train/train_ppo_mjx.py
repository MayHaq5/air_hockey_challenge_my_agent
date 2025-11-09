import os
import pickle
from pathlib import Path
from argparse import ArgumentParser
import jax
import numpy as np
from sbx import PPO
from stable_baselines3.common.vec_env import VecNormalize

from air_hockey_challenge.framework.brax_air_hockey_challenge_wrapper import AirHockeyChallengeWrapper
from baseline.ppo_baseline_agent.utils.brax_wrapper import BraxSB3Wrapper, AutoResetWrapper


# Optimizations for better performance
os.environ["XLA_FLAGS"] = (
    "--xla_gpu_triton_gemm_any=True "
    "--xla_gpu_enable_latency_hiding_scheduler=true "
)


def make_env(env_name: str, n_envs: int = 2048, backend: str = "gpu"):
    """Create vectorized Brax environment wrapped for SB3."""
    
    # Import the appropriate environment based on task
    if env_name == "hit":
        from baseline.ppo_baseline_agent.modified_envs.env_hit import EnvHit
        env = EnvHit()
    elif env_name == "defend":
        from baseline.ppo_baseline_agent.modified_envs.env_defend import EnvDefend
        env = EnvDefend()
    elif env_name == "prepare":
        from baseline.ppo_baseline_agent.modified_envs.env_prepare import EnvPrepare
        env = EnvPrepare()
    else:
        # Use default challenge wrapper
        env = AirHockeyChallengeWrapper(
            env=env_name,
            interpolation_order=3
        )
    
    # Apply auto-reset wrapper
    env = AutoResetWrapper(env)
    
    # Vectorize the environment
    env = BraxSB3Wrapper(env, seed=0, backend=backend)
    env.num_envs = n_envs
    
    return env


def train_ppo(
    env_name: str,
    total_timesteps: int = 5_000_000,
    n_envs: int = 2048,
    learning_rate: float = 3e-4,
    batch_size: int = 256,
    n_steps: int = 10,
    save_dir: str = "trained_models",
    tensorboard_log: str = "logs/tensorboard",
    save_freq: int = 100_000,
    normalize: bool = True,
):
    """
    Train PPO agent on the specified environment.
    
    Args:
        env_name: Environment name (hit, defend, prepare)
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        learning_rate: Learning rate
        batch_size: Batch size for training
        n_steps: Number of steps to collect before update
        save_dir: Directory to save models
        tensorboard_log: Directory for tensorboard logs
        save_freq: Frequency to save checkpoints
        normalize: Whether to normalize observations
    """
    
    print(f"Training PPO on {env_name} environment")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Number of parallel environments: {n_envs}")
    print(f"JAX backend: {jax.default_backend()}")
    
    # Create save directory
    save_path = Path(save_dir) / env_name
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Create environment
    env = make_env(env_name, n_envs=n_envs)
    
    # Wrap with VecNormalize for observation normalization
    if normalize:
        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
        )
    
    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        verbose=1,
        tensorboard_log=tensorboard_log,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=jax.nn.tanh,
        ),
    )
    
    # Training callback for periodic saves
    class SaveCallback:
        def __init__(self, save_freq, save_path, env):
            self.save_freq = save_freq
            self.save_path = save_path
            self.env = env
            self.n_calls = 0
            
        def __call__(self, locals_dict, globals_dict):
            self.n_calls += 1
            if self.n_calls % self.save_freq == 0:
                checkpoint_path = self.save_path / f"checkpoint_{self.n_calls}"
                checkpoint_path.mkdir(exist_ok=True)
                
                # Save model
                locals_dict['self'].save(checkpoint_path / "model")
                
                # Save normalizer if exists
                if isinstance(self.env, VecNormalize):
                    self.env.save(checkpoint_path / "vecnormalize.pkl")
                
                print(f"\nCheckpoint saved at step {self.n_calls}")
            
            return True
    
    callback = SaveCallback(save_freq // n_steps, save_path, env)
    
    # Train the model
    print("\nStarting training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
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
    """
    Evaluate a trained model.
    
    Args:
        env_name: Environment name
        model_path: Path to saved model
        n_eval_episodes: Number of episodes to evaluate
        render: Whether to render evaluation
    """
    
    print(f"\nEvaluating model on {env_name}")
    
    # Load model
    model = PPO.load(Path(model_path) / "model")
    
    # Load normalizer if exists
    normalizer_path = Path(model_path) / "vecnormalize.pkl"
    
    # Create environment
    env = make_env(env_name, n_envs=1)
    
    if normalizer_path.exists():
        with open(normalizer_path, "rb") as f:
            normalizer = pickle.load(f)
        normalizer.training = False
        normalizer.norm_reward = False
    else:
        normalizer = None
    
    # Evaluation loop
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    for ep in range(n_eval_episodes):
        obs = env.reset()
        if normalizer:
            obs = normalizer.normalize_obs(obs)
        
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            
            if normalizer:
                obs = normalizer.normalize_obs(obs)
            
            episode_reward += reward[0]
            episode_length += 1
            
            if done[0]:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Check for success (environment dependent)
        print(f"Episode {ep + 1}/{n_eval_episodes}: Reward={episode_reward:.2f}, Length={episode_length}")
    
    # Print statistics
    print("\n" + "="*50)
    print("Evaluation Results:")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print("="*50)
    
    return episode_rewards, episode_lengths


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--env", type=str, default="hit", choices=["hit", "defend", "prepare"])
    parser.add_argument("--total_timesteps", type=int, default=5_000_000)
    parser.add_argument("--n_envs", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_steps", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="trained_models")
    parser.add_argument("--eval", action="store_true", help="Evaluate existing model")
    parser.add_argument("--model_path", type=str, help="Path to model for evaluation")
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    
    args = parser.parse_args()
    
    if args.eval:
        if not args.model_path:
            print("Error: --model_path required for evaluation")
        else:
            evaluate_model(args.env, args.model_path, args.n_eval_episodes)
    else:
        train_ppo(
            env_name=args.env,
            total_timesteps=args.total_timesteps,
            n_envs=args.n_envs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            n_steps=args.n_steps,
            save_dir=args.save_dir,
        )