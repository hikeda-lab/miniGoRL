"""AlphaZero-style trainer for Go."""

import os
from typing import Dict, List, Optional, Tuple
from collections import deque
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from ..env_wrapper import GoEnvWrapper
from ..agents.alphazero_agent import AlphaZeroAgent
from ..agents.random_agent import RandomAgent
from ..models.policy_value_network import PolicyValueLoss
from ..utils.device import get_device, print_device_info


class AlphaZeroTrainer:
    """Trainer for AlphaZero-style learning.

    Training loop:
    1. Self-play to generate training data
    2. Train network on collected data
    3. Evaluate against previous version
    4. Repeat
    """

    def __init__(
        self,
        board_size: int = 9,
        num_filters: int = 64,
        num_residual_blocks: int = 4,
        num_simulations: int = 100,
        c_puct: float = 1.0,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        buffer_size: int = 10000,
        batch_size: int = 32,
        checkpoint_dir: str = "checkpoints",
        device: Optional[torch.device] = None
    ):
        """Initialize the trainer.

        Args:
            board_size: Size of the Go board.
            num_filters: Number of network filters.
            num_residual_blocks: Number of residual blocks.
            num_simulations: MCTS simulations per move.
            c_puct: MCTS exploration constant.
            learning_rate: Learning rate.
            weight_decay: L2 regularization.
            buffer_size: Size of replay buffer.
            batch_size: Training batch size.
            checkpoint_dir: Directory for checkpoints.
            device: Device to run on.
        """
        self.board_size = board_size
        self.batch_size = batch_size
        self.checkpoint_dir = checkpoint_dir
        self.device = device if device else get_device()

        # Create environment
        self.env = GoEnvWrapper(board_size=board_size)

        # Create agent
        self.agent = AlphaZeroAgent(
            board_size=board_size,
            num_filters=num_filters,
            num_residual_blocks=num_residual_blocks,
            num_simulations=num_simulations,
            c_puct=c_puct,
            use_simple_mcts=True,
            device=self.device
        )

        # Optimizer
        self.optimizer = optim.Adam(
            self.agent.network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Loss function
        self.loss_fn = PolicyValueLoss()

        # Experience buffer
        self.buffer = deque(maxlen=buffer_size)

        # Random agent for evaluation
        self.random_agent = RandomAgent()

        # Training history
        self.history: Dict[str, List[float]] = {
            'policy_loss': [],
            'value_loss': [],
            'total_loss': [],
            'eval_win_rates': []
        }

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

    def train(
        self,
        num_iterations: int = 50,
        games_per_iteration: int = 25,
        epochs_per_iteration: int = 10,
        eval_games: int = 20,
        checkpoint_freq: int = 10,
        show_progress: bool = True
    ) -> Dict[str, List[float]]:
        """Train the AlphaZero agent.

        Args:
            num_iterations: Number of training iterations.
            games_per_iteration: Self-play games per iteration.
            epochs_per_iteration: Training epochs per iteration.
            eval_games: Games for evaluation.
            checkpoint_freq: Iterations between checkpoints.
            show_progress: Whether to show progress.

        Returns:
            Training history.
        """
        print_device_info()

        for iteration in range(num_iterations):
            print(f"\n{'='*60}")
            print(f"Iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*60}")

            # Self-play
            print("Self-play...")
            self._self_play(games_per_iteration, show_progress)
            print(f"Buffer size: {len(self.buffer)}")

            # Train
            print("Training...")
            losses = self._train_epoch(epochs_per_iteration, show_progress)
            self.history['policy_loss'].append(losses['policy'])
            self.history['value_loss'].append(losses['value'])
            self.history['total_loss'].append(losses['total'])
            print(f"Loss - Policy: {losses['policy']:.4f}, "
                  f"Value: {losses['value']:.4f}, "
                  f"Total: {losses['total']:.4f}")

            # Evaluate
            print("Evaluating...")
            win_rate = self._evaluate(eval_games)
            self.history['eval_win_rates'].append(win_rate)
            print(f"Win rate vs random: {win_rate:.2%}")

            # Checkpoint
            if (iteration + 1) % checkpoint_freq == 0:
                self._save_checkpoint(iteration + 1)

        # Final checkpoint
        self._save_checkpoint(num_iterations, final=True)

        return self.history

    def _self_play(self, num_games: int, show_progress: bool) -> None:
        """Generate training data through self-play.

        Args:
            num_games: Number of games to play.
            show_progress: Whether to show progress bar.
        """
        self.agent.eval_mode()
        self.agent.set_temperature(1.0)

        iterator = range(num_games)
        if show_progress:
            iterator = tqdm(iterator, desc="Self-play")

        for _ in iterator:
            game_data = self._play_game()
            self.buffer.extend(game_data)

    def _play_game(self) -> List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]:
        """Play a single self-play game.

        Returns:
            List of (state, policy, value, action_mask) tuples.
        """
        obs, action_mask = self.env.reset()
        game_history = []
        done = False

        while not done:
            # Get action and policy from MCTS
            action, policy = self.agent.get_action_with_policy(
                obs, action_mask, temperature=1.0
            )

            # Store state and policy
            game_history.append({
                'state': obs.copy(),
                'policy': policy.copy(),
                'action_mask': action_mask.copy(),
                'player': self.env.get_current_player_index()
            })

            # Execute action
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            if not done:
                obs, action_mask = self.env._get_current_state()

        # Determine game outcome
        # Last reward indicates game result
        final_reward = reward

        # Create training data with actual game outcomes
        training_data = []
        for i, data in enumerate(game_history):
            # Value from perspective of player who made the move
            # If player 0 (black) won (reward > 0), black moves get +1, white get -1
            if data['player'] == 0:
                value = final_reward if final_reward != 0 else 0
            else:
                value = -final_reward if final_reward != 0 else 0

            training_data.append((
                data['state'],
                data['policy'],
                value,
                data['action_mask']
            ))

        return training_data

    def _train_epoch(
        self,
        num_epochs: int,
        show_progress: bool
    ) -> Dict[str, float]:
        """Train for specified epochs.

        Args:
            num_epochs: Number of training epochs.
            show_progress: Whether to show progress.

        Returns:
            Average losses.
        """
        if len(self.buffer) < self.batch_size:
            return {'policy': 0.0, 'value': 0.0, 'total': 0.0}

        self.agent.train_mode()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_loss = 0.0
        num_batches = 0

        for _ in range(num_epochs):
            # Sample batch
            indices = np.random.choice(
                len(self.buffer), min(self.batch_size, len(self.buffer)), replace=False
            )
            batch = [self.buffer[i] for i in indices]

            states = torch.FloatTensor(np.array([x[0] for x in batch])).to(self.device)
            target_policies = torch.FloatTensor(np.array([x[1] for x in batch])).to(self.device)
            target_values = torch.FloatTensor([x[2] for x in batch]).to(self.device)
            action_masks = torch.BoolTensor(np.array([x[3] for x in batch])).to(self.device)

            # Forward pass
            policy_logits, values = self.agent.network(states)

            # Compute loss
            loss, policy_loss, value_loss = self.loss_fn(
                policy_logits, target_policies,
                values, target_values,
                action_masks
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.network.parameters(), 1.0)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_loss += loss.item()
            num_batches += 1

        return {
            'policy': total_policy_loss / num_batches,
            'value': total_value_loss / num_batches,
            'total': total_loss / num_batches
        }

    def _evaluate(self, num_games: int) -> float:
        """Evaluate agent against random opponent.

        Args:
            num_games: Number of evaluation games.

        Returns:
            Win rate.
        """
        self.agent.eval_mode()
        self.agent.set_temperature(0.0)  # Greedy

        wins = 0

        for _ in range(num_games):
            obs, action_mask = self.env.reset()
            done = False

            while not done:
                current_player = self.env.get_current_player_index()

                if current_player == 0:  # AlphaZero plays black
                    action = self.agent.select_action(obs, action_mask, training=False)
                else:  # Random plays white
                    action = self.random_agent.select_action(obs, action_mask)

                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                if not done:
                    obs, action_mask = self.env._get_current_state()

            # Check if AlphaZero (black) won
            if reward > 0:
                wins += 1

        return wins / num_games

    def _save_checkpoint(self, iteration: int, final: bool = False) -> None:
        """Save checkpoint.

        Args:
            iteration: Current iteration.
            final: Whether this is the final checkpoint.
        """
        if final:
            path = os.path.join(self.checkpoint_dir, "model_final.pt")
        else:
            path = os.path.join(self.checkpoint_dir, f"model_iter{iteration}.pt")

        self.agent.save(path)
        print(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load checkpoint.

        Args:
            path: Path to checkpoint.
        """
        self.agent.load(path)
        print(f"Checkpoint loaded: {path}")

    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """Plot training history.

        Args:
            save_path: Path to save plot.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Policy loss
        ax = axes[0, 0]
        ax.plot(self.history['policy_loss'])
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('Policy Loss')

        # Value loss
        ax = axes[0, 1]
        ax.plot(self.history['value_loss'])
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('Value Loss')

        # Total loss
        ax = axes[1, 0]
        ax.plot(self.history['total_loss'])
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('Total Loss')

        # Win rate
        ax = axes[1, 1]
        ax.plot(self.history['eval_win_rates'], marker='o')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Win Rate')
        ax.set_title('Win Rate vs Random')
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved: {save_path}")
        else:
            plt.show()
