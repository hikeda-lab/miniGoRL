"""DQN Neural Network for 9x9 Go."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DQNNetwork(nn.Module):
    """Convolutional Neural Network for DQN on 9x9 Go board.

    Architecture:
        - 3 convolutional layers with increasing filters
        - 2 fully connected layers
        - Output: Q-values for each action
    """

    def __init__(self, board_size: int = 9, num_actions: int = 82, input_channels: int = 17):
        """Initialize the DQN network.

        Args:
            board_size: Size of the Go board (default 9).
            num_actions: Number of possible actions (board_size^2 + 1 for pass).
            input_channels: Number of input channels (default 17 for PettingZoo Go).
        """
        super().__init__()
        self.board_size = board_size
        self.num_actions = num_actions
        self.input_channels = input_channels

        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Fully connected layers
        fc_input_size = 128 * board_size * board_size
        self.fc1 = nn.Linear(fc_input_size, 256)
        self.fc2 = nn.Linear(256, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, board_size, board_size).

        Returns:
            Q-values for each action, shape (batch, num_actions).
        """
        # Convolutional layers with batch norm and ReLU
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Flatten and fully connected layers
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x

    def get_action(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        epsilon: float = 0.0
    ) -> int:
        """Get action using epsilon-greedy policy.

        Args:
            state: Board state tensor (1, 3, board_size, board_size).
            action_mask: Boolean mask of valid actions (1, num_actions).
            epsilon: Probability of random action.

        Returns:
            Selected action index.
        """
        if torch.rand(1).item() < epsilon:
            # Random valid action
            valid_actions = torch.where(action_mask[0])[0]
            idx = torch.randint(len(valid_actions), (1,)).item()
            return valid_actions[idx].item()

        # Greedy action
        with torch.no_grad():
            q_values = self.forward(state)
            # Mask invalid actions with large negative value
            q_values = q_values.masked_fill(~action_mask, float('-inf'))
            return q_values.argmax(dim=1).item()


class DuelingDQNNetwork(nn.Module):
    """Dueling DQN architecture with separate value and advantage streams.

    This architecture often provides better learning for certain problems
    by decomposing Q-values into state value and action advantages.
    """

    def __init__(self, board_size: int = 9, num_actions: int = 82, input_channels: int = 17):
        """Initialize the Dueling DQN network.

        Args:
            board_size: Size of the Go board (default 9).
            num_actions: Number of possible actions.
            input_channels: Number of input channels (default 17 for PettingZoo Go).
        """
        super().__init__()
        self.board_size = board_size
        self.num_actions = num_actions
        self.input_channels = input_channels

        # Shared convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        fc_input_size = 128 * board_size * board_size

        # Value stream
        self.value_fc1 = nn.Linear(fc_input_size, 128)
        self.value_fc2 = nn.Linear(128, 1)

        # Advantage stream
        self.advantage_fc1 = nn.Linear(fc_input_size, 128)
        self.advantage_fc2 = nn.Linear(128, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, board_size, board_size).

        Returns:
            Q-values for each action, shape (batch, num_actions).
        """
        # Shared convolutional layers
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)

        # Value stream
        value = F.relu(self.value_fc1(x))
        value = self.value_fc2(value)

        # Advantage stream
        advantage = F.relu(self.advantage_fc1(x))
        advantage = self.advantage_fc2(advantage)

        # Combine value and advantage (subtract mean advantage for stability)
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values

    def get_action(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        epsilon: float = 0.0
    ) -> int:
        """Get action using epsilon-greedy policy.

        Args:
            state: Board state tensor (1, 3, board_size, board_size).
            action_mask: Boolean mask of valid actions (1, num_actions).
            epsilon: Probability of random action.

        Returns:
            Selected action index.
        """
        if torch.rand(1).item() < epsilon:
            valid_actions = torch.where(action_mask[0])[0]
            idx = torch.randint(len(valid_actions), (1,)).item()
            return valid_actions[idx].item()

        with torch.no_grad():
            q_values = self.forward(state)
            q_values = q_values.masked_fill(~action_mask, float('-inf'))
            return q_values.argmax(dim=1).item()
