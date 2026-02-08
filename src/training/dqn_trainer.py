"""DQN Trainer for Go."""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

from ..env_wrapper import GoEnvWrapper
from ..agents.dqn_agent import DQNAgent
from ..agents.random_agent import RandomAgent
from ..utils.device import get_device, print_device_info


class DQNTrainer:
    """Trainer for DQN agent on Go.

    Handles the training loop, evaluation, and checkpointing.
    """

    def __init__(
        self,
        board_size: int = 9,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 10000,
        buffer_size: int = 50000,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        use_dueling: bool = False,
        checkpoint_dir: str = "checkpoints",
        device: Optional[torch.device] = None
    ):
        """Initialize the trainer.

        Args:
            board_size: Size of the Go board.
            learning_rate: Learning rate.
            gamma: Discount factor.
            epsilon_start: Initial exploration rate.
            epsilon_end: Final exploration rate.
            epsilon_decay_steps: Steps to decay epsilon.
            buffer_size: Replay buffer capacity.
            batch_size: Training batch size.
            target_update_freq: Steps between target network updates.
            use_dueling: Whether to use Dueling DQN.
            checkpoint_dir: Directory for saving checkpoints.
            device: Device to run on.
        """
        self.board_size = board_size
        self.checkpoint_dir = checkpoint_dir
        self.device = device if device else get_device()

        # Create environment
        self.env = GoEnvWrapper(board_size=board_size)

        # Create agent
        self.agent = DQNAgent(
            board_size=board_size,
            learning_rate=learning_rate,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay_steps=epsilon_decay_steps,
            buffer_size=buffer_size,
            batch_size=batch_size,
            target_update_freq=target_update_freq,
            use_dueling=use_dueling,
            device=self.device
        )

        # Random agent for evaluation
        self.random_agent = RandomAgent()

        # Training history
        self.history: Dict[str, List[float]] = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'epsilon': [],
            'eval_win_rates': []
        }

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

    def train(
        self,
        num_episodes: int = 1000,
        update_freq: int = 4,
        eval_freq: int = 100,
        eval_episodes: int = 20,
        checkpoint_freq: int = 500,
        show_progress: bool = True
    ) -> Dict[str, List[float]]:
        """Train the DQN agent.

        Args:
            num_episodes: Total number of episodes to train.
            update_freq: Steps between network updates.
            eval_freq: Episodes between evaluations.
            eval_episodes: Number of episodes for evaluation.
            checkpoint_freq: Episodes between checkpoints.
            show_progress: Whether to show progress bar.

        Returns:
            Training history.
        """
        print_device_info()

        iterator = range(num_episodes)
        if show_progress:
            iterator = tqdm(iterator, desc="Training")

        for episode in iterator:
            # Play one episode
            episode_reward, episode_length, losses = self._train_episode(update_freq)

            # Record history
            self.history['episode_rewards'].append(episode_reward)
            self.history['episode_lengths'].append(episode_length)
            self.history['epsilon'].append(self.agent.epsilon)
            if losses:
                self.history['losses'].extend(losses)

            # Evaluation
            if (episode + 1) % eval_freq == 0:
                win_rate = self._evaluate(eval_episodes)
                self.history['eval_win_rates'].append(win_rate)

                if show_progress:
                    avg_reward = np.mean(self.history['episode_rewards'][-100:])
                    tqdm.write(
                        f"Episode {episode + 1}: "
                        f"Avg Reward: {avg_reward:.3f}, "
                        f"Win Rate vs Random: {win_rate:.2%}, "
                        f"Epsilon: {self.agent.epsilon:.3f}"
                    )

            # Checkpoint
            if (episode + 1) % checkpoint_freq == 0:
                self._save_checkpoint(episode + 1)

        # Final checkpoint
        self._save_checkpoint(num_episodes, final=True)

        return self.history

    def _train_episode(self, update_freq: int) -> Tuple[float, int, List[float]]:
        """Train for one episode.

        Returns:
            Tuple of (total_reward, episode_length, losses).
        """
        obs, action_mask = self.env.reset()
        self.agent.reset()

        total_reward = 0.0
        step = 0
        losses = []
        done = False

        while not done:
            # Select action
            action = self.agent.select_action(obs, action_mask, training=True)

            # Execute action
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Get next action mask
            if not done:
                _, next_action_mask = self.env._get_current_state()
            else:
                next_action_mask = np.zeros(self.env.action_size, dtype=bool)

            # Store transition
            self.agent.store_transition(
                state=obs,
                action=action,
                reward=reward,
                next_state=next_obs,
                done=done,
                action_mask=action_mask,
                next_action_mask=next_action_mask
            )

            # Update network
            if step % update_freq == 0:
                loss = self.agent.update()
                if loss is not None:
                    losses.append(loss)

            total_reward += reward
            obs = next_obs
            action_mask = next_action_mask if not done else action_mask
            step += 1

        return total_reward, step, losses

    def _evaluate(self, num_episodes: int) -> float:
        """Evaluate agent against random opponent.

        Args:
            num_episodes: Number of evaluation episodes.

        Returns:
            Win rate against random agent.
        """
        wins = 0

        for _ in range(num_episodes):
            obs, action_mask = self.env.reset()
            done = False

            while not done:
                current_player = self.env.get_current_player_index()

                if current_player == 0:  # DQN agent plays black
                    action = self.agent.select_action(obs, action_mask, training=False)
                else:  # Random agent plays white
                    action = self.random_agent.select_action(obs, action_mask)

                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                if not done:
                    obs, action_mask = self.env._get_current_state()

            # Check if DQN agent (black) won
            if reward > 0:  # Black wins
                wins += 1

        return wins / num_episodes

    def _save_checkpoint(self, episode: int, final: bool = False) -> None:
        """Save a training checkpoint.

        Args:
            episode: Current episode number.
            final: Whether this is the final checkpoint.
        """
        if final:
            path = os.path.join(self.checkpoint_dir, "model_final.pt")
        else:
            path = os.path.join(self.checkpoint_dir, f"model_ep{episode}.pt")

        self.agent.save(path)
        print(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load a training checkpoint.

        Args:
            path: Path to the checkpoint.
        """
        self.agent.load(path)
        print(f"Checkpoint loaded: {path}")

    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """Plot training history.

        Args:
            save_path: Path to save the plot (shows if None).
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Episode rewards
        ax = axes[0, 0]
        rewards = self.history['episode_rewards']
        ax.plot(rewards, alpha=0.3, label='Raw')
        if len(rewards) >= 100:
            smoothed = np.convolve(rewards, np.ones(100)/100, mode='valid')
            ax.plot(range(99, len(rewards)), smoothed, label='Smoothed (100)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Episode Rewards')
        ax.legend()

        # Episode lengths
        ax = axes[0, 1]
        lengths = self.history['episode_lengths']
        ax.plot(lengths, alpha=0.3, label='Raw')
        if len(lengths) >= 100:
            smoothed = np.convolve(lengths, np.ones(100)/100, mode='valid')
            ax.plot(range(99, len(lengths)), smoothed, label='Smoothed (100)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Length')
        ax.set_title('Episode Lengths')
        ax.legend()

        # Epsilon decay
        ax = axes[1, 0]
        ax.plot(self.history['epsilon'])
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_title('Exploration Rate')

        # Win rate vs random
        ax = axes[1, 1]
        if self.history['eval_win_rates']:
            eval_episodes = list(range(0, len(self.history['eval_win_rates']) * 100, 100))
            ax.plot(eval_episodes, self.history['eval_win_rates'], marker='o')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Win Rate')
        ax.set_title('Win Rate vs Random Agent')
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved: {save_path}")
        else:
            plt.show()
