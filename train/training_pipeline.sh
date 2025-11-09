#!/bin/bash
# Complete training pipeline for Air Hockey Challenge
# This script trains agents on all three tasks and evaluates them

set -e  # Exit on error

echo "=========================================="
echo "Air Hockey Challenge Training Pipeline"
echo "=========================================="

# Configuration
ALGORITHM=${1:-"SAC"}  # SAC or PPO
TIMESTEPS=${2:-1000000}
N_ENVS=${3:-2048}  # Only for PPO

echo "Algorithm: $ALGORITHM"
echo "Timesteps: $TIMESTEPS"

# Create directories
mkdir -p trained_models
mkdir -p logs
mkdir -p visualizations

# Function to train on a specific environment
train_env() {
    local env=$1
    echo ""
    echo "=========================================="
    echo "Training on $env environment..."
    echo "=========================================="
    
    if [ "$ALGORITHM" == "PPO" ]; then
        python train_ppo_mjx.py \
            --env $env \
            --total_timesteps $TIMESTEPS \
            --n_envs $N_ENVS \
            --save_dir trained_models_ppo
    else
        python train_sac_mujoco.py \
            --env $env \
            --total_timesteps $TIMESTEPS \
            --save_dir trained_models_sac
    fi
    
    echo "Training on $env completed!"
}

# Function to evaluate a trained model
evaluate_env() {
    local env=$1
    echo ""
    echo "=========================================="
    echo "Evaluating on $env environment..."
    echo "=========================================="
    
    if [ "$ALGORITHM" == "PPO" ]; then
        python train_ppo_mjx.py \
            --eval \
            --env $env \
            --model_path trained_models_ppo/$env/final \
            --n_eval_episodes 20
    else
        python train_sac_mujoco.py \
            --eval \
            --env $env \
            --model_path trained_models_sac/$env/final \
            --n_eval_episodes 20 \
            --render
    fi
}

# Function to visualize training curves
visualize_training() {
    local env=$1
    echo ""
    echo "Generating training curves for $env..."
    
    if [ "$ALGORITHM" == "PPO" ]; then
        LOG_DIR="logs/tensorboard/PPO_1"
    else
        LOG_DIR="logs/tensorboard_sac/SAC_1"
    fi
    
    python visualize_performance.py \
        --mode tensorboard \
        --log_dir $LOG_DIR \
        --save_path visualizations/${env}_training_curves.png
}

# Train on all environments
echo ""
echo "Starting training on all environments..."
echo ""

for env in hit defend prepare; do
    train_env $env
done

echo ""
echo "=========================================="
echo "All training completed!"
echo "=========================================="

# Evaluate all models
echo ""
echo "Starting evaluation..."
echo ""

for env in hit defend prepare; do
    evaluate_env $env
done

echo ""
echo "=========================================="
echo "Evaluation completed!"
echo "=========================================="

# Generate visualizations
echo ""
echo "Generating visualizations..."
echo ""

for env in hit defend prepare; do
    visualize_training $env
done

# Run full evaluation using the challenge framework
echo ""
echo "=========================================="
echo "Running official evaluation..."
echo "=========================================="

# Note: You need to integrate the trained models into your agent_builder.py first
# python run.py -e hit defend prepare --n_episodes 10 --n_cores 4 --log_dir logs/final_eval

echo ""
echo "=========================================="
echo "Pipeline completed successfully!"
echo "=========================================="
echo ""
echo "Results:"
if [ "$ALGORITHM" == "PPO" ]; then
    echo "- Trained models: trained_models_ppo/"
else
    echo "- Trained models: trained_models_sac/"
fi
echo "- Tensorboard logs: logs/tensorboard*/"
echo "- Visualizations: visualizations/"
echo ""
echo "To view tensorboard:"
if [ "$ALGORITHM" == "PPO" ]; then
    echo "  tensorboard --logdir logs/tensorboard"
else
    echo "  tensorboard --logdir logs/tensorboard_sac"
fi