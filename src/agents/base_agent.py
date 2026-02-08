"""Base agent class for Go playing agents."""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class BaseAgent(ABC):
    """Abstract base class for all Go playing agents."""

    def __init__(self, name: str = "BaseAgent"):
        """Initialize the agent.

        Args:
            name: Name identifier for the agent.
        """
        self.name = name

    @abstractmethod
    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        training: bool = False
    ) -> int:
        """Select an action given the current state.

        Args:
            observation: Current board state (3, board_size, board_size).
            action_mask: Boolean mask of valid actions.
            training: Whether the agent is in training mode.

        Returns:
            Selected action index.
        """
        pass

    def reset(self) -> None:
        """Reset the agent's internal state for a new game."""
        pass

    def save(self, path: str) -> None:
        """Save the agent's state/model.

        Args:
            path: Path to save the agent.
        """
        pass

    def load(self, path: str) -> None:
        """Load the agent's state/model.

        Args:
            path: Path to load the agent from.
        """
        pass
