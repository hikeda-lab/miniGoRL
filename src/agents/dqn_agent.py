"""DQN Agent for Go."""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .base_agent import BaseAgent
from ..models.dqn_network import DQNNetwork, DuelingDQNNetwork
from ..training.replay_buffer import ReplayBuffer
from ..utils.device import get_device


class DQNAgent(BaseAgent):
    """Double DQN Agent with experience replay.

    Implements Double DQN to reduce overestimation bias in Q-learning.
    """

    def __init__(
        self,
        board_size: int = 9,
        input_channels: int = 17,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 10000,
        buffer_size: int = 50000,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        use_dueling: bool = False,
        device: Optional[torch.device] = None
    ):
        """Initialize the DQN agent.

        Args:
            board_size: Size of the Go board.
            input_channels: Number of input channels (default 17 for PettingZoo Go).
            learning_rate: Learning rate for optimizer.
            gamma: Discount factor.
            epsilon_start: Initial exploration rate.
            epsilon_end: Final exploration rate.
            epsilon_decay_steps: Steps to decay epsilon.
            buffer_size: Replay buffer capacity.
            batch_size: Training batch size.
            target_update_freq: Steps between target network updates.
            use_dueling: Whether to use Dueling DQN architecture.
            device: Device to run on (auto-detected if None).
        """
        super().__init__(name="DQNAgent")

        self.board_size = board_size
        self.input_channels = input_channels
        self.num_actions = board_size * board_size + 1
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = device if device else get_device()

        # Networks
        NetworkClass = DuelingDQNNetwork if use_dueling else DQNNetwork
        self.policy_net = NetworkClass(board_size, self.num_actions, input_channels).to(self.device)
        self.target_net = NetworkClass(board_size, self.num_actions, input_channels).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer and loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_size)

        # Training state
        self.steps = 0
        self.training_losses = []

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        training: bool = False
    ) -> int:
        """Select an action using epsilon-greedy policy.

        Args:
            observation: Current board state (3, board_size, board_size).
            action_mask: Boolean mask of valid actions.
            training: Whether in training mode (uses epsilon).

        Returns:
            Selected action index.
        """
        if training and np.random.random() < self.epsilon:
            # Random valid action
            valid_actions = np.where(action_mask)[0]
            return np.random.choice(valid_actions)

        # Greedy action
        state = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        mask = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.policy_net(state)
            q_values = q_values.masked_fill(~mask, float('-inf'))
            return q_values.argmax(dim=1).item()

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray
    ) -> None:
        """Store a transition in the replay buffer.

        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode ended.
            action_mask: Valid actions for current state.
            next_action_mask: Valid actions for next state.
        """
        self.replay_buffer.push(
            state, action, reward, next_state, done,
            action_mask, next_action_mask
        )

    def update(self) -> Optional[float]:
        """Perform one step of optimization.

        Returns:
            Loss value if update performed, None otherwise.
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None

        # Sample batch
        (states, actions, rewards, next_states, dones,
         action_masks, next_action_masks) = self.replay_buffer.sample(
            self.batch_size, self.device
        )

        # Compute current Q values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Double DQN: use policy network to select action, target network to evaluate
        with torch.no_grad():
            # Select best action using policy network
            next_q_policy = self.policy_net(next_states)
            next_q_policy = next_q_policy.masked_fill(~next_action_masks, float('-inf'))
            best_actions = next_q_policy.argmax(dim=1, keepdim=True)

            # Evaluate using target network
            next_q_target = self.target_net(next_states)
            next_q = next_q_target.gather(1, best_actions)

            # Compute target Q values
            target_q = rewards.unsqueeze(1) + self.gamma * next_q * (~dones).unsqueeze(1).float()

        # Compute loss and update
        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # Update epsilon
        self.steps += 1
        self._decay_epsilon()

        # Update target network
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        loss_value = loss.item()
        self.training_losses.append(loss_value)
        return loss_value

    def _decay_epsilon(self) -> None:
        """Decay epsilon linearly."""
        decay_rate = (self.epsilon_start - self.epsilon_end) / self.epsilon_decay_steps
        self.epsilon = max(self.epsilon_end, self.epsilon - decay_rate)

    def save(self, path: str) -> None:
        """Save the agent's model.

        Args:
            path: Path to save the model.
        """
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'epsilon': self.epsilon,
        }, path)

    def load(self, path: str) -> None:
        """Load the agent's model.

        Args:
            path: Path to load the model from.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint['steps']
        self.epsilon = checkpoint['epsilon']

    def reset(self) -> None:
        """Reset agent state for new episode."""
        pass

    def get_stats(self) -> dict:
        """Get training statistics.

        Returns:
            Dictionary of training stats.
        """
        return {
            'steps': self.steps,
            'epsilon': self.epsilon,
            'buffer_size': len(self.replay_buffer),
            'avg_loss': np.mean(self.training_losses[-100:]) if self.training_losses else 0.0
        }
