"""Training modules."""

from .replay_buffer import ReplayBuffer

# Lazy imports to avoid circular dependencies
def get_self_play():
    from .self_play import SelfPlay
    return SelfPlay

def get_dqn_trainer():
    from .dqn_trainer import DQNTrainer
    return DQNTrainer

def get_alphazero_trainer():
    from .alphazero_trainer import AlphaZeroTrainer
    return AlphaZeroTrainer

__all__ = ["ReplayBuffer", "get_self_play", "get_dqn_trainer", "get_alphazero_trainer"]
