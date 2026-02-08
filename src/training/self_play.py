"""Self-play training for two-player games."""

from typing import Tuple, List, Optional, Dict, Any
import numpy as np
from tqdm import tqdm

from ..env_wrapper import GoEnvWrapper
from ..agents.base_agent import BaseAgent


class SelfPlay:
    """Self-play game generator for training.

    Generates games by having agents play against each other,
    collecting experience for training.
    """

    def __init__(
        self,
        env: GoEnvWrapper,
        agent_black: BaseAgent,
        agent_white: Optional[BaseAgent] = None
    ):
        """Initialize self-play.

        Args:
            env: Go environment wrapper.
            agent_black: Agent playing as black.
            agent_white: Agent playing as white (same as black if None).
        """
        self.env = env
        self.agent_black = agent_black
        self.agent_white = agent_white if agent_white else agent_black

    def play_game(
        self,
        training: bool = True,
        render: bool = False
    ) -> Tuple[List[Dict[str, Any]], float, float]:
        """Play a single game.

        Args:
            training: Whether agents are in training mode.
            render: Whether to render the game.

        Returns:
            Tuple of (transitions, black_reward, white_reward).
            transitions: List of dicts with state, action, reward, etc.
        """
        self.agent_black.reset()
        self.agent_white.reset()

        obs, action_mask = self.env.reset()
        transitions = []

        done = False
        step = 0
        max_steps = self.env.board_size * self.env.board_size * 2  # Reasonable limit

        while not done and step < max_steps:
            current_player = self.env.get_current_player_index()
            agent = self.agent_black if current_player == 0 else self.agent_white

            # Select action
            action = agent.select_action(obs, action_mask, training=training)

            # Store transition info before step
            transition = {
                'state': obs.copy(),
                'action': action,
                'action_mask': action_mask.copy(),
                'player': current_player
            }

            # Execute action
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Get next action mask
            if not done:
                next_action_mask = info.get('action_mask', np.ones(self.env.action_size, dtype=bool))
            else:
                next_action_mask = np.zeros(self.env.action_size, dtype=bool)

            # Note: In Go, rewards typically come at the end
            transition['reward'] = reward
            transition['next_state'] = next_obs.copy()
            transition['next_action_mask'] = next_action_mask
            transition['done'] = done

            transitions.append(transition)

            obs = next_obs
            action_mask = next_action_mask if not done else action_mask
            step += 1

            if render:
                self.env.render()

        # Get final rewards
        black_reward = 0.0
        white_reward = 0.0

        # Update final rewards in transitions
        if len(transitions) > 0:
            # In Go, rewards are typically given at the end
            # We need to propagate the final result back
            for t in transitions:
                if t['player'] == 0:
                    black_reward = t['reward']
                else:
                    white_reward = t['reward']

        return transitions, black_reward, white_reward

    def generate_games(
        self,
        num_games: int,
        training: bool = True,
        show_progress: bool = True
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Generate multiple games for training.

        Args:
            num_games: Number of games to play.
            training: Whether agents are in training mode.
            show_progress: Whether to show progress bar.

        Returns:
            Tuple of (all_transitions, stats).
            stats: Dictionary with game statistics.
        """
        all_transitions = []
        stats = {'black_wins': 0, 'white_wins': 0, 'draws': 0}

        iterator = range(num_games)
        if show_progress:
            iterator = tqdm(iterator, desc="Self-play games")

        for _ in iterator:
            transitions, black_reward, white_reward = self.play_game(training=training)
            all_transitions.extend(transitions)

            if black_reward > white_reward:
                stats['black_wins'] += 1
            elif white_reward > black_reward:
                stats['white_wins'] += 1
            else:
                stats['draws'] += 1

        return all_transitions, stats


class SelfPlayDQN:
    """Self-play specifically optimized for DQN training.

    Handles the special requirements of DQN training in adversarial games,
    where rewards need to be adjusted for the opponent's perspective.
    """

    def __init__(self, env: GoEnvWrapper, agent):
        """Initialize self-play for DQN.

        Args:
            env: Go environment wrapper.
            agent: DQN agent (plays both sides).
        """
        self.env = env
        self.agent = agent

    def play_and_train(
        self,
        num_episodes: int,
        update_freq: int = 4,
        show_progress: bool = True
    ) -> Dict[str, List[float]]:
        """Play games and train the agent.

        Args:
            num_episodes: Number of episodes to play.
            update_freq: Steps between network updates.
            show_progress: Whether to show progress bar.

        Returns:
            Dictionary with training history.
        """
        history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'win_rates': []
        }

        recent_results = []  # Track recent game results

        iterator = range(num_episodes)
        if show_progress:
            iterator = tqdm(iterator, desc="DQN Training")

        for episode in iterator:
            episode_reward, episode_length, result = self._play_episode(update_freq)
            history['episode_rewards'].append(episode_reward)
            history['episode_lengths'].append(episode_length)

            recent_results.append(result)
            if len(recent_results) > 100:
                recent_results.pop(0)

            win_rate = sum(1 for r in recent_results if r == 'black') / len(recent_results)
            history['win_rates'].append(win_rate)

            if show_progress and episode % 100 == 0:
                stats = self.agent.get_stats()
                avg_reward = np.mean(history['episode_rewards'][-100:])
                tqdm.write(
                    f"Episode {episode}: "
                    f"Avg Reward: {avg_reward:.3f}, "
                    f"Epsilon: {stats['epsilon']:.3f}, "
                    f"Win Rate: {win_rate:.2%}"
                )

        return history

    def _play_episode(self, update_freq: int) -> Tuple[float, int, str]:
        """Play a single episode and update the agent.

        Returns:
            Tuple of (total_reward, episode_length, result).
        """
        obs, action_mask = self.env.reset()
        self.agent.reset()

        total_reward = 0.0
        step = 0
        done = False

        # Store transitions for both players
        pending_transitions = {0: None, 1: None}

        while not done:
            current_player = self.env.get_current_player_index()

            # Select action
            action = self.agent.select_action(obs, action_mask, training=True)

            # Execute action
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Get next state info
            if not done:
                next_action_mask = np.ones(self.env.action_size, dtype=bool)
                _, next_action_mask = next_obs, action_mask  # Will be updated by env
            else:
                next_action_mask = np.zeros(self.env.action_size, dtype=bool)

            # Create transition for current player
            transition = {
                'state': obs,
                'action': action,
                'reward': reward,
                'next_state': next_obs,
                'done': done,
                'action_mask': action_mask,
                'next_action_mask': next_action_mask
            }

            # For adversarial games, we need to handle rewards carefully
            # Store the transition
            self.agent.store_transition(
                state=obs,
                action=action,
                reward=reward,
                next_state=next_obs,
                done=done,
                action_mask=action_mask,
                next_action_mask=next_action_mask
            )

            total_reward += reward
            step += 1

            # Update network
            if step % update_freq == 0:
                loss = self.agent.update()
                if loss is not None:
                    pass  # Could log loss here

            obs = next_obs
            action_mask = next_action_mask if not done else action_mask

        # Determine result
        if total_reward > 0:
            result = 'black'
        elif total_reward < 0:
            result = 'white'
        else:
            result = 'draw'

        return total_reward, step, result
