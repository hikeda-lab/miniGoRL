"""Policy-Value Network for AlphaZero-style training."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ResidualBlock(nn.Module):
    """Residual block with two convolutional layers."""

    def __init__(self, num_filters: int):
        """Initialize the residual block.

        Args:
            num_filters: Number of convolutional filters.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connection.

        Args:
            x: Input tensor.

        Returns:
            Output tensor with same shape as input.
        """
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class PolicyValueNetwork(nn.Module):
    """Neural network with policy and value heads.

    Architecture based on AlphaZero, but scaled down for 9x9 Go
    and local experimentation.
    """

    def __init__(
        self,
        board_size: int = 9,
        num_actions: int = 82,
        num_filters: int = 64,
        num_residual_blocks: int = 4,
        input_channels: int = 17
    ):
        """Initialize the network.

        Args:
            board_size: Size of the Go board.
            num_actions: Number of possible actions (board_size^2 + 1 for pass).
            num_filters: Number of filters in convolutional layers.
            num_residual_blocks: Number of residual blocks.
            input_channels: Number of input channels (default 17 for PettingZoo Go).
        """
        super().__init__()
        self.board_size = board_size
        self.num_actions = num_actions
        self.input_channels = input_channels

        # Initial convolutional block
        self.conv_input = nn.Conv2d(input_channels, num_filters, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_filters)

        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_filters) for _ in range(num_residual_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(num_filters, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, num_actions)

        # Value head
        self.value_conv = nn.Conv2d(num_filters, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, board_size, board_size).

        Returns:
            Tuple of (policy_logits, value).
            - policy_logits: Shape (batch, num_actions), raw logits (not softmax).
            - value: Shape (batch, 1), value in range [-1, 1].
        """
        # Input convolution
        x = F.relu(self.bn_input(self.conv_input(x)))

        # Residual tower
        for block in self.residual_blocks:
            x = block(x)

        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)

        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

    def predict(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get policy probabilities and value for a state.

        Args:
            state: Board state tensor (1, 3, board_size, board_size).
            action_mask: Boolean mask of valid actions (1, num_actions).

        Returns:
            Tuple of (policy_probs, value).
            - policy_probs: Probability distribution over valid actions.
            - value: Estimated value of the state.
        """
        with torch.no_grad():
            policy_logits, value = self.forward(state)

            # Mask invalid actions
            policy_logits = policy_logits.masked_fill(~action_mask, float('-inf'))

            # Apply softmax to get probabilities
            policy_probs = F.softmax(policy_logits, dim=1)

            return policy_probs, value

    def get_action_probs(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """Get action probabilities with temperature.

        Args:
            state: Board state tensor.
            action_mask: Boolean mask of valid actions.
            temperature: Temperature for softmax (lower = more greedy).

        Returns:
            Action probabilities.
        """
        with torch.no_grad():
            policy_logits, _ = self.forward(state)

            # Apply temperature
            if temperature != 1.0:
                policy_logits = policy_logits / temperature

            # Mask invalid actions
            policy_logits = policy_logits.masked_fill(~action_mask, float('-inf'))

            # Apply softmax
            policy_probs = F.softmax(policy_logits, dim=1)

            return policy_probs


class PolicyValueLoss(nn.Module):
    """Combined loss for policy and value heads."""

    def __init__(self, value_weight: float = 1.0):
        """Initialize the loss function.

        Args:
            value_weight: Weight for value loss relative to policy loss.
        """
        super().__init__()
        self.value_weight = value_weight

    def forward(
        self,
        policy_logits: torch.Tensor,
        target_policy: torch.Tensor,
        value: torch.Tensor,
        target_value: torch.Tensor,
        action_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute combined loss.

        Args:
            policy_logits: Predicted policy logits.
            target_policy: Target policy (from MCTS).
            value: Predicted value.
            target_value: Target value (game outcome).
            action_mask: Valid action mask.

        Returns:
            Tuple of (total_loss, policy_loss, value_loss).
        """
        # Policy loss: cross-entropy with MCTS policy
        # Mask invalid actions for stable log computation
        masked_logits = policy_logits.masked_fill(~action_mask, float('-inf'))
        log_probs = F.log_softmax(masked_logits, dim=1)

        # Replace -inf with 0 to avoid nan when multiplying by 0 probability
        log_probs = torch.where(
            torch.isinf(log_probs),
            torch.zeros_like(log_probs),
            log_probs
        )

        # Only compute loss for valid actions
        policy_loss = -(target_policy * log_probs).sum(dim=1).mean()

        # Value loss: MSE
        value_loss = F.mse_loss(value.squeeze(), target_value)

        # Total loss
        total_loss = policy_loss + self.value_weight * value_loss

        return total_loss, policy_loss, value_loss
