"""AlphaZero-style agent for Go."""

from typing import Optional, Tuple
import numpy as np
import torch

from .base_agent import BaseAgent
from ..models.policy_value_network import PolicyValueNetwork
from ..mcts.mcts import MCTS, MCTSSimple
from ..utils.device import get_device


class AlphaZeroAgent(BaseAgent):
    """Agent using AlphaZero-style policy-value network with MCTS."""

    def __init__(
        self,
        board_size: int = 9,
        input_channels: int = 17,
        num_filters: int = 64,
        num_residual_blocks: int = 4,
        num_simulations: int = 100,
        c_puct: float = 1.0,
        use_simple_mcts: bool = True,
        device: Optional[torch.device] = None
    ):
        """Initialize the AlphaZero agent.

        Args:
            board_size: Size of the Go board.
            input_channels: Number of input channels (default 17 for PettingZoo Go).
            num_filters: Number of filters in the network.
            num_residual_blocks: Number of residual blocks.
            num_simulations: Number of MCTS simulations.
            c_puct: MCTS exploration constant.
            use_simple_mcts: Use simplified MCTS (faster, less accurate).
            device: Device to run on.
        """
        super().__init__(name="AlphaZeroAgent")

        self.board_size = board_size
        self.input_channels = input_channels
        self.num_actions = board_size * board_size + 1
        self.device = device if device else get_device()

        # Network
        self.network = PolicyValueNetwork(
            board_size=board_size,
            num_actions=self.num_actions,
            num_filters=num_filters,
            num_residual_blocks=num_residual_blocks,
            input_channels=input_channels
        ).to(self.device)

        # MCTS
        if use_simple_mcts:
            self.mcts = MCTSSimple(
                network=self.network,
                num_simulations=num_simulations,
                c_puct=c_puct,
                device=self.device
            )
        else:
            self.mcts = MCTS(
                network=self.network,
                num_simulations=num_simulations,
                c_puct=c_puct,
                device=self.device
            )

        self.use_simple_mcts = use_simple_mcts
        self.temperature = 1.0

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        training: bool = False
    ) -> int:
        """Select an action using MCTS.

        Args:
            observation: Current board state.
            action_mask: Valid actions.
            training: Whether in training mode.

        Returns:
            Selected action.
        """
        temperature = self.temperature if training else 0.0

        if self.use_simple_mcts:
            action, _ = self.mcts.get_action_probs(
                observation, action_mask, temperature
            )
        else:
            from ..env_wrapper import GoEnvWrapper
            # For full MCTS, we need environment access
            # This is a limitation - in practice, would pass env
            action, _ = self.mcts.get_action_probs(
                observation, action_mask, temperature
            )

        return action

    def get_action_with_policy(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        temperature: float = 1.0
    ) -> Tuple[int, np.ndarray]:
        """Get action and policy distribution.

        Args:
            observation: Current state.
            action_mask: Valid actions.
            temperature: Temperature for action selection.

        Returns:
            Tuple of (action, policy).
        """
        if self.use_simple_mcts:
            return self.mcts.get_action_probs(observation, action_mask, temperature)
        else:
            # For full MCTS without env, fall back to network policy
            state_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

            probs, _ = self.network.predict(state_tensor, mask_tensor)
            policy = probs.squeeze().cpu().numpy()

            if temperature == 0:
                action = np.argmax(policy)
            else:
                action = np.random.choice(len(policy), p=policy)

            return action, policy

    def get_value(self, observation: np.ndarray) -> float:
        """Get value estimate for a state.

        Args:
            observation: Board state.

        Returns:
            Value estimate in [-1, 1].
        """
        state_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _, value = self.network(state_tensor)

        return value.item()

    def train_mode(self) -> None:
        """Set network to training mode."""
        self.network.train()

    def eval_mode(self) -> None:
        """Set network to evaluation mode."""
        self.network.eval()

    def set_temperature(self, temperature: float) -> None:
        """Set temperature for action selection.

        Args:
            temperature: Temperature value.
        """
        self.temperature = temperature

    def save(self, path: str) -> None:
        """Save the agent's model.

        Args:
            path: Path to save the model.
        """
        torch.save({
            'network': self.network.state_dict(),
            'board_size': self.board_size,
            'num_actions': self.num_actions,
        }, path)

    def load(self, path: str) -> None:
        """Load the agent's model.

        Args:
            path: Path to load the model from.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])

    def get_network(self) -> PolicyValueNetwork:
        """Get the underlying network.

        Returns:
            The policy-value network.
        """
        return self.network
