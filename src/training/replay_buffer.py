"""Experience Replay Buffer for DQN training."""

from collections import deque
from typing import Tuple, NamedTuple, Optional
import random
import numpy as np
import torch


class Transition(NamedTuple):
    """A single transition in the replay buffer."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray


class ReplayBuffer:
    """Fixed-size experience replay buffer for DQN.

    Stores transitions (s, a, r, s', done) and provides random sampling
    for training.
    """

    def __init__(self, capacity: int = 50000):
        """Initialize the replay buffer.

        Args:
            capacity: Maximum number of transitions to store.
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray
    ) -> None:
        """Add a transition to the buffer.

        Args:
            state: Current state observation.
            action: Action taken.
            reward: Reward received.
            next_state: Next state observation.
            done: Whether episode ended.
            action_mask: Valid actions for current state.
            next_action_mask: Valid actions for next state.
        """
        self.buffer.append(Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            action_mask=action_mask,
            next_action_mask=next_action_mask
        ))

    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu")
    ) -> Tuple[torch.Tensor, ...]:
        """Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample.
            device: Device to move tensors to.

        Returns:
            Tuple of (states, actions, rewards, next_states, dones,
                      action_masks, next_action_masks) as tensors.
        """
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))

        states = torch.FloatTensor(np.array(batch.state)).to(device)
        actions = torch.LongTensor(batch.action).to(device)
        rewards = torch.FloatTensor(batch.reward).to(device)
        next_states = torch.FloatTensor(np.array(batch.next_state)).to(device)
        dones = torch.BoolTensor(batch.done).to(device)
        action_masks = torch.BoolTensor(np.array(batch.action_mask)).to(device)
        next_action_masks = torch.BoolTensor(np.array(batch.next_action_mask)).to(device)

        return (states, actions, rewards, next_states, dones,
                action_masks, next_action_masks)

    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples.

        Args:
            batch_size: Required batch size.

        Returns:
            True if buffer has at least batch_size samples.
        """
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer.

    Samples transitions based on their TD error priority, which can
    improve learning efficiency.
    """

    def __init__(
        self,
        capacity: int = 50000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000
    ):
        """Initialize the prioritized replay buffer.

        Args:
            capacity: Maximum number of transitions to store.
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization).
            beta_start: Initial importance sampling weight.
            beta_frames: Number of frames to anneal beta to 1.
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1

        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray
    ) -> None:
        """Add a transition with maximum priority."""
        max_priority = self.priorities.max() if self.buffer else 1.0

        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            action_mask=action_mask,
            next_action_mask=next_action_mask
        )

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition

        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu")
    ) -> Tuple[torch.Tensor, ...]:
        """Sample a batch based on priorities.

        Returns:
            Tuple including weights for importance sampling correction.
        """
        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.position]

        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        transitions = [self.buffer[idx] for idx in indices]
        batch = Transition(*zip(*transitions))

        # Importance sampling weights
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1

        weights = (len(self.buffer) * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.FloatTensor(weights).to(device)

        states = torch.FloatTensor(np.array(batch.state)).to(device)
        actions = torch.LongTensor(batch.action).to(device)
        rewards = torch.FloatTensor(batch.reward).to(device)
        next_states = torch.FloatTensor(np.array(batch.next_state)).to(device)
        dones = torch.BoolTensor(batch.done).to(device)
        action_masks = torch.BoolTensor(np.array(batch.action_mask)).to(device)
        next_action_masks = torch.BoolTensor(np.array(batch.next_action_mask)).to(device)

        return (states, actions, rewards, next_states, dones,
                action_masks, next_action_masks, weights, indices)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update priorities for sampled transitions.

        Args:
            indices: Indices of sampled transitions.
            priorities: New priorities (typically TD errors).
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6  # Small constant to ensure non-zero

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        return len(self.buffer) >= batch_size
