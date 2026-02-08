#!/usr/bin/env python3
"""Train AlphaZero agent for 9x9 Go."""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.alphazero_trainer import AlphaZeroTrainer


def main():
    parser = argparse.ArgumentParser(description="Train AlphaZero agent for 9x9 Go")

    # Training parameters
    parser.add_argument("--iterations", type=int, default=50,
                        help="Number of training iterations (default: 50)")
    parser.add_argument("--games-per-iter", type=int, default=25,
                        help="Self-play games per iteration (default: 25)")
    parser.add_argument("--epochs-per-iter", type=int, default=10,
                        help="Training epochs per iteration (default: 10)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="Weight decay (default: 1e-4)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--buffer-size", type=int, default=10000,
                        help="Experience buffer size (default: 10000)")

    # Network parameters
    parser.add_argument("--num-filters", type=int, default=64,
                        help="Number of network filters (default: 64)")
    parser.add_argument("--num-blocks", type=int, default=4,
                        help="Number of residual blocks (default: 4)")

    # MCTS parameters
    parser.add_argument("--num-simulations", type=int, default=100,
                        help="MCTS simulations per move (default: 100)")
    parser.add_argument("--c-puct", type=float, default=1.0,
                        help="MCTS exploration constant (default: 1.0)")

    # Evaluation
    parser.add_argument("--eval-games", type=int, default=20,
                        help="Evaluation games per iteration (default: 20)")
    parser.add_argument("--checkpoint-freq", type=int, default=10,
                        help="Checkpoint frequency (default: 10)")

    # Output settings
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/alphazero",
                        help="Checkpoint directory (default: checkpoints/alphazero)")
    parser.add_argument("--plot", action="store_true",
                        help="Plot training history after training")

    args = parser.parse_args()

    # Create trainer
    trainer = AlphaZeroTrainer(
        board_size=9,
        num_filters=args.num_filters,
        num_residual_blocks=args.num_blocks,
        num_simulations=args.num_simulations,
        c_puct=args.c_puct,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir
    )

    print("=" * 60)
    print("AlphaZero Training for 9x9 Go")
    print("=" * 60)
    print(f"Iterations: {args.iterations}")
    print(f"Games per iteration: {args.games_per_iter}")
    print(f"Network: {args.num_blocks} blocks, {args.num_filters} filters")
    print(f"MCTS simulations: {args.num_simulations}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 60)

    # Train
    history = trainer.train(
        num_iterations=args.iterations,
        games_per_iteration=args.games_per_iter,
        epochs_per_iteration=args.epochs_per_iter,
        eval_games=args.eval_games,
        checkpoint_freq=args.checkpoint_freq,
        show_progress=True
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
