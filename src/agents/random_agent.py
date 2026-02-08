"""Random agent for baseline comparisons."""

import numpy as np
from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Agent that selects random valid actions."""

    def __init__(self, seed: int = None):
        """Initialize the random agent.

        Args:
            seed: Random seed for reproducibility.
        """
        super().__init__(name="RandomAgent")
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        training: bool = False
    ) -> int:
        """Select a random valid action.

        Args:
            observation: Current board state (unused for random agent).
            action_mask: Boolean mask of valid actions.
            training: Whether in training mode (unused for random agent).

        Returns:
            Randomly selected valid action index.
        """
        valid_actions = np.where(action_mask)[0]
        if len(valid_actions) == 0:
            # Should not happen in normal play, but return pass as fallback
            return len(action_mask) - 1  # Pass action
        return self.rng.choice(valid_actions)
