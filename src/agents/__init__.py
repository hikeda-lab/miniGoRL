"""Agent implementations."""

from .base_agent import BaseAgent
from .random_agent import RandomAgent

# Lazy imports to avoid circular dependencies
def get_dqn_agent():
    from .dqn_agent import DQNAgent
    return DQNAgent

def get_alphazero_agent():
    from .alphazero_agent import AlphaZeroAgent
    return AlphaZeroAgent

__all__ = ["BaseAgent", "RandomAgent", "get_dqn_agent", "get_alphazero_agent"]
