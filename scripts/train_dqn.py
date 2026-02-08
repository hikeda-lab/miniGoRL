#!/usr/bin/env python3
"""Train DQN agent for 9x9 Go."""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.dqn_trainer import DQNTrainer


def main():
    parser = argparse.ArgumentParser(description="Train DQN agent for 9x9 Go")

    # Training parameters
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Number of training episodes (default: 1000)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (default: 1e-4)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor (default: 0.99)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--buffer-size", type=int, default=50000,
                        help="Replay buffer size (default: 50000)")

    # Epsilon parameters
    parser.add_argument("--epsilon-start", type=float, default=1.0,
                        help="Initial epsilon (default: 1.0)")
    parser.add_argument("--epsilon-end", type=float, default=0.1,
                        help="Final epsilon (default: 0.1)")
    parser.add_argument("--epsilon-decay", type=int, default=10000,
                        help="Epsilon decay steps (default: 10000)")

    # Network parameters
    parser.add_argument("--target-update", type=int, default=1000,
                        help="Target network update frequency (default: 1000)")
    parser.add_argument("--dueling", action="store_true",
                        help="Use Dueling DQN architecture")

    # Training settings
    parser.add_argument("--update-freq", type=int, default=4,
                        help="Network update frequency (default: 4)")
    parser.add_argument("--eval-freq", type=int, default=100,
                        help="Evaluation frequency (default: 100)")
    parser.add_argument("--eval-episodes", type=int, default=20,
                        help="Evaluation episodes (default: 20)")
    parser.add_argument("--checkpoint-freq", type=int, default=500,
                        help="Checkpoint frequency (default: 500)")

    # Output settings
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/dqn",
                        help="Checkpoint directory (default: checkpoints/dqn)")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable progress bar")
    parser.add_argument("--plot", action="store_true",
                        help="Plot training history after training")

    args = parser.parse_args()

    # Create trainer
    trainer = DQNTrainer(
        board_size=9,
        learning_rate=args.lr,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        target_update_freq=args.target_update,
        use_dueling=args.dueling,
        checkpoint_dir=args.checkpoint_dir
    )

    print("=" * 60)
    print("DQN Training for 9x9 Go")
    print("=" * 60)
    print(f"Episodes: {args.episodes}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Buffer size: {args.buffer_size}")
    print(f"Epsilon: {args.epsilon_start} -> {args.epsilon_end}")
    print(f"Architecture: {'Dueling DQN' if args.dueling else 'DQN'}")
    print("=" * 60)

    # Train
    history = trainer.train(
        num_episodes=args.episodes,
        update_freq=args.update_freq,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        checkpoint_freq=args.checkpoint_freq,
        show_progress=not args.no_progress
    )

    print("\nTraining completed!")

    # Final statistics
    if history['eval_win_rates']:
        print(f"Final win rate vs random: {history['eval_win_rates'][-1]:.2%}")

    # Plot if requested
    if args.plot:
        plot_path = os.path.join(args.checkpoint_dir, "training_history.png")
        trainer.plot_training_history(save_path=plot_path)


if __name__ == "__main__":
    main()
