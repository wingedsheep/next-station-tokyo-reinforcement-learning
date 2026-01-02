"""
Next Station: Tokyo - Dual Environment for Self-Play

Two agents play simultaneously with shared card draws.
"""

import random
from typing import Optional

import numpy as np

from .game import (
    Card,
    CardType,
    GameState,
    SharedObjective,
    Symbol,
    TokyoMap,
)
from .environment import TokyoEnvironment


class DualTokyoEnvironment:
    """Two parallel games with shared card sequence for self-play training."""

    STATE_SIZE = TokyoEnvironment.STATE_SIZE
    MAX_ACTIONS = TokyoEnvironment.MAX_ACTIONS

    def __init__(
        self,
        use_objectives: bool = True,
        fixed_objectives: Optional[list[SharedObjective]] = None,
        reward_scale: float = 20.0,
    ):
        self.map = TokyoMap()
        self.reward_scale = reward_scale
        self.use_objectives = use_objectives
        self.fixed_objectives = fixed_objectives

        self.env_a = TokyoEnvironment(use_objectives, fixed_objectives)
        self.env_b = TokyoEnvironment(use_objectives, fixed_objectives)

        self.env_a.map = self.map
        self.env_b.map = self.map

        self._idx_to_connection = {i: conn for conn, i in self.map._connection_to_idx.items()}

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reset both environments with shared objectives and deck."""
        objectives = []
        if self.use_objectives:
            if self.fixed_objectives is not None:
                objectives = self.fixed_objectives
            else:
                objectives = random.sample(list(SharedObjective), 2)

        shared_deck = self._create_deck()

        self.env_a.state = GameState(self.map, objectives)
        self.env_b.state = GameState(self.map, objectives)

        self.env_a.deck = [Card(c.card_type, c.symbol, c.is_pink) for c in shared_deck]
        self.env_b.deck = [Card(c.card_type, c.symbol, c.is_pink) for c in shared_deck]

        self.env_a.state.start_round(0)
        self.env_b.state.start_round(0)

        self.env_a._reset_stats()
        self.env_b._reset_stats()

        self._draw_card_sync()

        obs_a = self.env_a._get_observation()
        obs_b = self.env_b._get_observation()
        mask_a = self.env_a.get_action_mask()
        mask_b = self.env_b.get_action_mask()

        return obs_a, mask_a, obs_b, mask_b

    def _create_deck(self) -> list[Card]:
        deck = [Card(c.card_type, c.symbol, c.is_pink) for c in GameState.DECK_COMPOSITION]
        random.shuffle(deck)
        return deck

    def _draw_card_sync(self):
        """Draw the same card for both environments."""
        if not self.env_a.deck:
            self.env_a.current_card = None
            self.env_b.current_card = None
            return

        card_a = self.env_a.deck.pop()
        card_b = self.env_b.deck.pop()

        self.env_a.current_card = card_a
        self.env_b.current_card = card_b

        self.env_a.state.turn_in_round += 1
        self.env_b.state.turn_in_round += 1

        if not card_a.is_pink:
            self.env_a.state.subway_count += 1
            self.env_b.state.subway_count += 1

        if card_a.card_type == CardType.SPLIT:
            if self.env_a.state.turn_in_round > 2:
                self.env_a.state.split_mode = True
                self.env_b.state.split_mode = True
                self.env_a.episode_stats["splits_used"] += 1
                self.env_b.episode_stats["splits_used"] += 1

            if self.env_a.deck:
                follow_a = self.env_a.deck.pop()
                follow_b = self.env_b.deck.pop()
                self.env_a.current_card = follow_a
                self.env_b.current_card = follow_b
                if not follow_a.is_pink:
                    self.env_a.state.subway_count += 1
                    self.env_b.state.subway_count += 1
            else:
                self.env_a.current_card = None
                self.env_b.current_card = None

    def _start_new_round_sync(self):
        """Start a new round for both environments with shared deck."""
        shared_deck = self._create_deck()
        self.env_a.deck = [Card(c.card_type, c.symbol, c.is_pink) for c in shared_deck]
        self.env_b.deck = [Card(c.card_type, c.symbol, c.is_pink) for c in shared_deck]

        self.env_a.state.start_round(self.env_a.state.current_round)
        self.env_b.state.start_round(self.env_b.state.current_round)

        self._draw_card_sync()

    def step(
        self, action_a: int, action_b: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool, dict]:
        """
        Step both environments with their respective actions.

        Returns:
            obs_a, mask_a, obs_b, mask_b, reward_a, reward_b, done, info
        """
        self._apply_action(self.env_a, action_a)
        self._apply_action(self.env_b, action_b)

        round_ended = self.env_a.state.subway_count >= 5
        done = False
        reward_a, reward_b = 0.0, 0.0
        info = {}

        if not round_ended:
            self._draw_card_sync()
            if self.env_a.current_card is None:
                round_ended = True

        if round_ended:
            if self.env_a.state.current_round < 3:
                self.env_a.state.current_round += 1
                self.env_b.state.current_round += 1
                self._start_new_round_sync()
            else:
                done = True
                scores_a = self.env_a.state.calculate_final_score()
                scores_b = self.env_b.state.calculate_final_score()

                score_diff = scores_a["final"] - scores_b["final"]
                relative_reward = np.tanh(score_diff / self.reward_scale)

                reward_a = relative_reward
                reward_b = -relative_reward

                info = {
                    "score_a": scores_a["final"],
                    "score_b": scores_b["final"],
                    "scores_a": scores_a,
                    "scores_b": scores_b,
                    "winner": "A" if score_diff > 0 else "B" if score_diff < 0 else "tie",
                    "margin": abs(score_diff),
                }

        obs_a = self.env_a._get_observation()
        obs_b = self.env_b._get_observation()
        mask_a = self.env_a.get_action_mask()
        mask_b = self.env_b.get_action_mask()

        return obs_a, mask_a, obs_b, mask_b, reward_a, reward_b, done, info

    def _apply_action(self, env: TokyoEnvironment, action: int):
        """Apply an action to a single environment."""
        if env.current_card is None:
            return

        valid_moves = env._get_valid_moves_by_connection()
        made_move = False

        if 1 <= action <= TokyoMap.NUM_CONNECTIONS:
            conn_idx = action - 1
            if conn_idx in valid_moves:
                from_id, to_id, is_double = valid_moves[conn_idx]
                env.state.make_move(from_id, to_id, is_double)
                made_move = True
                env.episode_stats["moves_per_round"][env.state.current_round] += 1
                if is_double:
                    env.episode_stats["doubles_used"] += 1

        if not made_move:
            env.episode_stats["passes_per_round"][env.state.current_round] += 1
            if env.state.split_mode:
                env.state.clear_split_mode()

        env.episode_stats["cards_drawn_per_round"][env.state.current_round] += 1


class VectorizedDualEnv:
    """Vectorized dual environment for parallel self-play training."""

    def __init__(self, n_envs: int = 8, use_objectives: bool = True):
        self.n_envs = n_envs
        self.envs = [DualTokyoEnvironment(use_objectives=use_objectives) for _ in range(n_envs)]

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_a, masks_a, obs_b, masks_b = [], [], [], []
        for env in self.envs:
            oa, ma, ob, mb = env.reset()
            obs_a.append(oa)
            masks_a.append(ma)
            obs_b.append(ob)
            masks_b.append(mb)
        return np.array(obs_a), np.array(masks_a), np.array(obs_b), np.array(masks_b)

    def step(
        self, actions_a: np.ndarray, actions_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        obs_a, masks_a, obs_b, masks_b = [], [], [], []
        rewards_a, rewards_b, dones = [], [], []
        infos = []

        for i, env in enumerate(self.envs):
            oa, ma, ob, mb, ra, rb, done, info = env.step(int(actions_a[i]), int(actions_b[i]))

            if done:
                infos.append(info)
                oa, ma, ob, mb = env.reset()

            obs_a.append(oa)
            masks_a.append(ma)
            obs_b.append(ob)
            masks_b.append(mb)
            rewards_a.append(ra)
            rewards_b.append(rb)
            dones.append(done)

        return (
            np.array(obs_a),
            np.array(masks_a),
            np.array(obs_b),
            np.array(masks_b),
            np.array(rewards_a, dtype=np.float32),
            np.array(rewards_b, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            infos,
        )
