"""PettingZoo Go environment wrapper for 9x9 board."""

from typing import Optional, Tuple, Dict, Any
import numpy as np
from pettingzoo.classic import go_v5


class GoEnvWrapper:
    """Wrapper for PettingZoo Go environment optimized for RL training.

    This wrapper provides a simplified interface for 9x9 Go, handling
    state conversion and action masking.
    """

    def __init__(self, board_size: int = 9, komi: float = 6.5):
        """Initialize the Go environment.

        Args:
            board_size: Size of the board (default 9 for 9x9).
            komi: Compensation points for white player.
        """
        self.board_size = board_size
        self.komi = komi
        self.action_size = board_size * board_size + 1  # +1 for pass

        self._env = go_v5.env(board_size=board_size, komi=komi)
        self._current_agent: Optional[str] = None

        # Detect number of observation channels
        self._env.reset()
        obs, _, _, _, _ = self._env.last()
        self.num_channels = obs["observation"].shape[2]
        self._env.reset()

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Reset the environment.

        Args:
            seed: Random seed for reproducibility.

        Returns:
            Tuple of (observation, action_mask).
            - observation: (3, board_size, board_size) numpy array
            - action_mask: (action_size,) boolean numpy array
        """
        self._env.reset(seed=seed)
        self._current_agent = self._env.agent_selection
        return self._get_current_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute an action in the environment.

        Args:
            action: Integer action (0 to board_size^2 for positions, board_size^2 for pass).

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        self._env.step(action)

        # Get reward for the agent that just acted
        reward = self._env.rewards.get(self._current_agent, 0.0)

        # Move to next agent
        self._current_agent = self._env.agent_selection
        obs, action_mask = self._get_current_state()

        # Check termination
        terminated = False
        truncated = False
        if self._env.terminations.get(self._current_agent, False):
            terminated = True
        if self._env.truncations.get(self._current_agent, False):
            truncated = True

        info = {"current_player": self._current_agent}

        return obs, reward, terminated, truncated, info

    def _get_current_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get the current state for the active agent.

        Returns:
            Tuple of (observation, action_mask).
        """
        obs, _, terminated, truncated, _ = self._env.last()

        if terminated or truncated:
            # Return dummy state for terminal states
            dummy_obs = np.zeros((self.num_channels, self.board_size, self.board_size), dtype=np.float32)
            dummy_mask = np.zeros(self.action_size, dtype=bool)
            return dummy_obs, dummy_mask

        # Convert observation to (C, H, W) format for CNN
        # PettingZoo Go obs shape is (board_size, board_size, num_planes)
        # Number of planes varies by version (typically 17 in recent versions)
        observation = obs["observation"].transpose(2, 0, 1).astype(np.float32)
        action_mask = obs["action_mask"].astype(bool)

        return observation, action_mask

    def get_current_player(self) -> str:
        """Get the current player's identifier.

        Returns:
            'black_0' or 'white_0'
        """
        return self._current_agent

    def get_current_player_index(self) -> int:
        """Get the current player's index (0 for black, 1 for white).

        Returns:
            0 or 1
        """
        return 0 if self._current_agent == "black_0" else 1

    def render(self) -> None:
        """Render the current board state."""
        self._env.render()

    def close(self) -> None:
        """Close the environment."""
        self._env.close()

    def get_valid_actions(self, action_mask: np.ndarray) -> np.ndarray:
        """Get indices of valid actions.

        Args:
            action_mask: Boolean mask of valid actions.

        Returns:
            Array of valid action indices.
        """
        return np.where(action_mask)[0]

    def action_to_coord(self, action: int) -> Optional[Tuple[int, int]]:
        """Convert action index to board coordinates.

        Args:
            action: Action index.

        Returns:
            (row, col) tuple, or None if action is pass.
        """
        if action == self.board_size * self.board_size:
            return None  # Pass
        row = action // self.board_size
        col = action % self.board_size
        return (row, col)

    def coord_to_action(self, row: int, col: int) -> int:
        """Convert board coordinates to action index.

        Args:
            row: Row index.
            col: Column index.

        Returns:
            Action index.
        """
        return row * self.board_size + col

    @property
    def pass_action(self) -> int:
        """Get the pass action index."""
        return self.board_size * self.board_size
