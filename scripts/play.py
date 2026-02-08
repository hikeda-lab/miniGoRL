#!/usr/bin/env python3
"""Play Go against trained agents or watch AI vs AI."""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.env_wrapper import GoEnvWrapper
from src.agents.random_agent import RandomAgent
from src.agents.dqn_agent import DQNAgent
from src.agents.alphazero_agent import AlphaZeroAgent
from src.utils.device import print_device_info


def load_agent(agent_type: str, model_path: str = None, board_size: int = 9):
    """Load an agent.

    Args:
        agent_type: Type of agent ('random', 'dqn', 'alphazero').
        model_path: Path to model checkpoint (for dqn/alphazero).
        board_size: Board size.

    Returns:
        Agent instance.
    """
    if agent_type == 'random':
        return RandomAgent()
    elif agent_type == 'dqn':
        agent = DQNAgent(board_size=board_size)
        if model_path:
            agent.load(model_path)
        return agent
    elif agent_type == 'alphazero':
        agent = AlphaZeroAgent(board_size=board_size)
        if model_path:
            agent.load(model_path)
        return agent
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def print_board(env: GoEnvWrapper, obs: np.ndarray) -> None:
    """Print the current board state.

    Args:
        env: Environment.
        obs: Current observation.
    """
    board_size = env.board_size
    black_stones = obs[0]  # Channel 0: current player's stones
    white_stones = obs[1]  # Channel 1: opponent's stones

    # Determine which color is current player
    current_player = env.get_current_player_index()

    if current_player == 0:  # Black's turn
        player_stones = black_stones
        opponent_stones = white_stones
    else:  # White's turn
        player_stones = white_stones
        opponent_stones = black_stones

    print("\n   ", end="")
    for i in range(board_size):
        print(f" {chr(ord('A') + i)}", end="")
    print()

    for row in range(board_size):
        print(f" {board_size - row:2d} ", end="")
        for col in range(board_size):
            if player_stones[row, col] == 1:
                char = "X" if current_player == 0 else "O"
            elif opponent_stones[row, col] == 1:
                char = "O" if current_player == 0 else "X"
            else:
                char = "."
            print(f" {char}", end="")
        print(f" {board_size - row}")

    print("   ", end="")
    for i in range(board_size):
        print(f" {chr(ord('A') + i)}", end="")
    print()
    print(f"\nCurrent player: {'Black (X)' if current_player == 0 else 'White (O)'}")


def parse_human_move(move_str: str, board_size: int) -> int:
    """Parse human move input.

    Args:
        move_str: Move string (e.g., 'A1', 'pass').
        board_size: Board size.

    Returns:
        Action index.
    """
    move_str = move_str.strip().upper()

    if move_str == 'PASS':
        return board_size * board_size

    if len(move_str) < 2:
        raise ValueError("Invalid move format")

    col = ord(move_str[0]) - ord('A')
    row = board_size - int(move_str[1:])

    if not (0 <= col < board_size and 0 <= row < board_size):
        raise ValueError("Move out of bounds")

    return row * board_size + col


def human_select_action(
    env: GoEnvWrapper,
    action_mask: np.ndarray
) -> int:
    """Get human player's move.

    Args:
        env: Environment.
        action_mask: Valid actions.

    Returns:
        Selected action.
    """
    while True:
        try:
            move = input("\nEnter your move (e.g., 'A1' or 'pass'): ")
            action = parse_human_move(move, env.board_size)

            if not action_mask[action]:
                print("Invalid move! That position is not allowed.")
                continue

            return action
        except ValueError as e:
            print(f"Invalid input: {e}")
        except KeyboardInterrupt:
            print("\nGame interrupted.")
            sys.exit(0)


def play_game(
    env: GoEnvWrapper,
    black_agent,
    white_agent,
    human_plays_as: str = None,
    show_board: bool = True
) -> str:
    """Play a single game.

    Args:
        env: Environment.
        black_agent: Agent for black.
        white_agent: Agent for white.
        human_plays_as: 'black' or 'white' if human is playing.
        show_board: Whether to show the board.

    Returns:
        Winner ('black', 'white', or 'draw').
    """
    obs, action_mask = env.reset()
    done = False
    move_count = 0

    if show_board:
        print_board(env, obs)

    while not done:
        current_player = env.get_current_player_index()

        # Select action
        if human_plays_as == 'black' and current_player == 0:
            action = human_select_action(env, action_mask)
        elif human_plays_as == 'white' and current_player == 1:
            action = human_select_action(env, action_mask)
        else:
            agent = black_agent if current_player == 0 else white_agent
            action = agent.select_action(obs, action_mask, training=False)

            if show_board:
                if action == env.pass_action:
                    print(f"\n{'Black' if current_player == 0 else 'White'} passes")
                else:
                    row, col = env.action_to_coord(action)
                    print(f"\n{'Black' if current_player == 0 else 'White'} plays: "
                          f"{chr(ord('A') + col)}{env.board_size - row}")

        # Execute action
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        move_count += 1

        if not done:
            obs, action_mask = env._get_current_state()
            if show_board:
                print_board(env, obs)

    # Determine winner
    if reward > 0:
        winner = 'black'
    elif reward < 0:
        winner = 'white'
    else:
        winner = 'draw'

    if show_board:
        print(f"\n{'='*40}")
        print(f"Game Over! Winner: {winner.upper()}")
        print(f"Total moves: {move_count}")
        print(f"{'='*40}")

    return winner


def main():
    parser = argparse.ArgumentParser(description="Play Go games")

    # Mode
    parser.add_argument("--mode", type=str, default="ai-vs-ai",
                        choices=["human-vs-ai", "ai-vs-ai"],
                        help="Game mode")

    # Agent settings
    parser.add_argument("--black", type=str, default="random",
                        choices=["random", "dqn", "alphazero", "human"],
                        help="Black player agent type")
    parser.add_argument("--white", type=str, default="random",
                        choices=["random", "dqn", "alphazero", "human"],
                        help="White player agent type")
    parser.add_argument("--black-model", type=str, default=None,
                        help="Model path for black agent")
    parser.add_argument("--white-model", type=str, default=None,
                        help="Model path for white agent")

    # Game settings
    parser.add_argument("--num-games", type=int, default=1,
                        help="Number of games to play")
    parser.add_argument("--quiet", action="store_true",
                        help="Don't show board (for AI vs AI)")

    args = parser.parse_args()

    print_device_info()
    print()

    # Create environment
    env = GoEnvWrapper(board_size=9)

    # Determine human player
    human_plays_as = None
    if args.black == "human":
        human_plays_as = "black"
        args.black = "random"  # Placeholder
    elif args.white == "human":
        human_plays_as = "white"
        args.white = "random"  # Placeholder

    # Load agents
    black_agent = load_agent(args.black, args.black_model)
    white_agent = load_agent(args.white, args.white_model)

    # Play games
    results = {'black': 0, 'white': 0, 'draw': 0}

    for game_num in range(args.num_games):
        if args.num_games > 1:
            print(f"\n{'='*60}")
            print(f"Game {game_num + 1}/{args.num_games}")
            print(f"{'='*60}")

        show_board = not args.quiet or human_plays_as is not None
        winner = play_game(env, black_agent, white_agent, human_plays_as, show_board)
        results[winner] += 1

    # Print summary
    if args.num_games > 1:
        print(f"\n{'='*60}")
        print("Results Summary")
        print(f"{'='*60}")
        print(f"Black wins: {results['black']} ({results['black']/args.num_games:.1%})")
        print(f"White wins: {results['white']} ({results['white']/args.num_games:.1%})")
        print(f"Draws: {results['draw']} ({results['draw']/args.num_games:.1%})")

    env.close()


if __name__ == "__main__":
    main()
