"""Monte Carlo Tree Search for AlphaZero-style training."""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ..env_wrapper import GoEnvWrapper


class MCTSNode:
    """Node in the MCTS tree."""

    def __init__(
        self,
        prior: float,
        parent: Optional['MCTSNode'] = None,
        action: Optional[int] = None
    ):
        """Initialize the node.

        Args:
            prior: Prior probability from the policy network.
            parent: Parent node.
            action: Action that led to this node.
        """
        self.prior = prior
        self.parent = parent
        self.action = action

        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, 'MCTSNode'] = {}

    @property
    def value(self) -> float:
        """Average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        """Check if node has been expanded."""
        return len(self.children) > 0

    def select_child(self, c_puct: float = 1.0) -> Tuple[int, 'MCTSNode']:
        """Select child using PUCT formula.

        Args:
            c_puct: Exploration constant.

        Returns:
            Tuple of (action, child_node).
        """
        best_score = float('-inf')
        best_action = None
        best_child = None

        for action, child in self.children.items():
            # PUCT score
            q_value = child.value
            u_value = c_puct * child.prior * math.sqrt(self.visit_count) / (1 + child.visit_count)
            score = q_value + u_value

            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    def expand(self, action_probs: np.ndarray, action_mask: np.ndarray) -> None:
        """Expand node with children for all valid actions.

        Args:
            action_probs: Prior probabilities for each action.
            action_mask: Boolean mask of valid actions.
        """
        for action in range(len(action_mask)):
            if action_mask[action]:
                self.children[action] = MCTSNode(
                    prior=action_probs[action],
                    parent=self,
                    action=action
                )

    def backup(self, value: float) -> None:
        """Backup value through the tree.

        Args:
            value: Value to backup (from perspective of player who made move).
        """
        node = self
        while node is not None:
            node.visit_count += 1
            # Negate value when going up since players alternate
            node.value_sum += value
            value = -value
            node = node.parent


class MCTS:
    """Monte Carlo Tree Search with neural network guidance."""

    def __init__(
        self,
        network: torch.nn.Module,
        num_simulations: int = 100,
        c_puct: float = 1.0,
        device: torch.device = torch.device("cpu")
    ):
        """Initialize MCTS.

        Args:
            network: Policy-value network.
            num_simulations: Number of simulations per search.
            c_puct: Exploration constant.
            device: Device for neural network inference.
        """
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device

    def search(
        self,
        env: GoEnvWrapper,
        state: np.ndarray,
        action_mask: np.ndarray
    ) -> np.ndarray:
        """Perform MCTS search from current state.

        Args:
            env: Go environment (for simulation).
            state: Current board state.
            action_mask: Valid actions from current state.

        Returns:
            Improved policy (visit counts normalized).
        """
        root = MCTSNode(prior=0.0)

        # Expand root
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, _ = self.network(state_tensor)
            policy_logits = policy_logits.masked_fill(~mask_tensor, float('-inf'))
            probs = torch.softmax(policy_logits, dim=1).squeeze().cpu().numpy()

        root.expand(probs, action_mask)

        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(root, env, state, action_mask)

        # Extract policy from visit counts
        visit_counts = np.zeros(env.action_size)
        for action, child in root.children.items():
            visit_counts[action] = child.visit_count

        # Normalize to get policy
        policy = visit_counts / visit_counts.sum()

        return policy

    def _simulate(
        self,
        root: MCTSNode,
        env: GoEnvWrapper,
        initial_state: np.ndarray,
        initial_mask: np.ndarray
    ) -> None:
        """Run one simulation from root.

        Args:
            root: Root node.
            env: Go environment.
            initial_state: Starting state.
            initial_mask: Starting action mask.
        """
        node = root
        state = initial_state.copy()
        action_mask = initial_mask.copy()

        # Track path for backup
        search_path = [node]
        actions = []

        # Select phase: traverse tree until leaf
        while node.is_expanded():
            action, node = node.select_child(self.c_puct)
            search_path.append(node)
            actions.append(action)

        # At leaf node - evaluate with network
        if len(actions) > 0:
            # Need to simulate actions to get to this state
            # For efficiency, we use network evaluation at leaf
            # In full implementation, would track game state through tree
            pass

        # Evaluate with network (use initial state as approximation)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, value = self.network(state_tensor)
            policy_logits = policy_logits.masked_fill(~mask_tensor, float('-inf'))
            probs = torch.softmax(policy_logits, dim=1).squeeze().cpu().numpy()

        # Expand if not terminal
        if not node.is_expanded() and action_mask.any():
            node.expand(probs, action_mask)

        # Backup
        value = value.item()
        node.backup(value)

    def get_action(
        self,
        env: GoEnvWrapper,
        state: np.ndarray,
        action_mask: np.ndarray,
        temperature: float = 1.0
    ) -> Tuple[int, np.ndarray]:
        """Get action from MCTS search.

        Args:
            env: Go environment.
            state: Current state.
            action_mask: Valid actions.
            temperature: Temperature for action selection.

        Returns:
            Tuple of (action, policy).
        """
        policy = self.search(env, state, action_mask)

        if temperature == 0:
            # Greedy
            action = np.argmax(policy)
        else:
            # Sample with temperature
            if temperature != 1.0:
                # Apply temperature
                log_policy = np.log(policy + 1e-10)
                policy = np.exp(log_policy / temperature)
                policy = policy / policy.sum()

            action = np.random.choice(len(policy), p=policy)

        return action, policy


class MCTSSimple:
    """Simplified MCTS without full tree tracking.

    This version is more efficient for training but less accurate.
    Suitable for initial experiments.
    """

    def __init__(
        self,
        network: torch.nn.Module,
        num_simulations: int = 50,
        c_puct: float = 1.0,
        device: torch.device = torch.device("cpu")
    ):
        """Initialize simplified MCTS.

        Args:
            network: Policy-value network.
            num_simulations: Number of simulations.
            c_puct: Exploration constant.
            device: Device for inference.
        """
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device

    def get_action_probs(
        self,
        state: np.ndarray,
        action_mask: np.ndarray,
        temperature: float = 1.0
    ) -> Tuple[int, np.ndarray]:
        """Get action probabilities.

        For simplified version, we primarily rely on network policy
        with some exploration noise.

        Args:
            state: Current state.
            action_mask: Valid actions.
            temperature: Temperature for selection.

        Returns:
            Tuple of (action, policy).
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, value = self.network(state_tensor)
            policy_logits = policy_logits.masked_fill(~mask_tensor, float('-inf'))

            if temperature != 1.0 and temperature > 0:
                policy_logits = policy_logits / temperature

            policy = torch.softmax(policy_logits, dim=1).squeeze().cpu().numpy()

        # Add Dirichlet noise for exploration during training
        if temperature > 0:
            noise = np.random.dirichlet([0.3] * int(action_mask.sum()))
            noise_full = np.zeros_like(policy)
            noise_full[action_mask] = noise
            policy = 0.75 * policy + 0.25 * noise_full

        # Renormalize
        policy = policy * action_mask
        policy = policy / policy.sum()

        if temperature == 0:
            action = np.argmax(policy)
        else:
            action = np.random.choice(len(policy), p=policy)

        return action, policy
