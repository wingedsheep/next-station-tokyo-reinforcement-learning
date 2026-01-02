"""
Next Station: Tokyo - RL Environment

Improved state representation:
- Station-centric (52 stations) instead of grid-based (100 positions)
- Removed redundant static features
- Added useful derived features (current scores, progress)
- Total: ~820 features instead of ~1400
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


class TokyoEnvironment:
    MAX_ACTIONS = 1 + TokyoMap.NUM_CONNECTIONS

    # New state composition:
    # - Game context: 16 (round 4 + card 8 + subway 1 + split 1 + turn 1 + cards_remaining 1)
    # - Station symbols: 208 (52 × 4, static but needed for card matching)
    # - Station on loop: 52 (static but important for scoring)
    # - Line ownership: 208 (52 × 4)
    # - Used sections: NUM_CONNECTIONS (131)
    # - Double sections: NUM_CONNECTIONS (131)
    # - Current line endpoints: 52
    # - Interchange counts: 52
    # - Loop connected: 8
    # - Tourist stamps: 8
    # - Active objectives: 5
    # - Current line scores: 4
    # - Score components: 4 (lines_total, stamps, loop_penalty, interchange)
    STATE_SIZE = 16 + 208 + 52 + 208 + TokyoMap.NUM_CONNECTIONS * 2 + 52 + 52 + 8 + 8 + 5 + 4 + 4

    def __init__(
        self,
        use_objectives: bool = True,
        fixed_objectives: Optional[list[SharedObjective]] = None,
    ):
        self.map = TokyoMap()
        self.state: Optional[GameState] = None
        self.current_card: Optional[Card] = None
        self.deck: list[Card] = []
        self._idx_to_connection = {i: conn for conn, i in self.map._connection_to_idx.items()}
        self.episode_stats = {}
        self.use_objectives = use_objectives
        self.fixed_objectives = fixed_objectives

        self._station_symbols = self._precompute_station_symbols()
        self._station_on_loop = self._precompute_station_on_loop()

    def _precompute_station_symbols(self) -> np.ndarray:
        """Precompute static station symbol features (52 × 4)."""
        features = np.zeros((TokyoMap.NUM_STATIONS, 4), dtype=np.float32)
        for sid, station in self.map.stations.items():
            features[sid, station.symbol.value] = 1.0
        return features

    def _precompute_station_on_loop(self) -> np.ndarray:
        """Precompute static central loop membership (52)."""
        features = np.zeros(TokyoMap.NUM_STATIONS, dtype=np.float32)
        for sid in self.map.central_loop_stations:
            features[sid] = 1.0
        return features

    def _reset_stats(self):
        self.episode_stats = {
            "moves_per_round": [0, 0, 0, 0],
            "passes_per_round": [0, 0, 0, 0],
            "splits_used": 0,
            "doubles_used": 0,
            "cards_drawn_per_round": [0, 0, 0, 0],
        }

    def _create_deck(self) -> list[Card]:
        deck = [Card(c.card_type, c.symbol, c.is_pink) for c in GameState.DECK_COMPOSITION]
        random.shuffle(deck)
        return deck

    def reset(self) -> np.ndarray:
        objectives = []
        if self.use_objectives:
            if self.fixed_objectives is not None:
                objectives = self.fixed_objectives
            else:
                objectives = random.sample(list(SharedObjective), 2)

        self.state = GameState(self.map, objectives)
        self.deck = self._create_deck()
        self.state.start_round(0)
        self._reset_stats()
        self._draw_card()
        return self._get_observation()

    def _draw_card(self):
        if not self.deck:
            self.current_card = None
            return

        self.current_card = self.deck.pop()
        self.state.turn_in_round += 1

        if not self.current_card.is_pink:
            self.state.subway_count += 1

        if self.current_card.card_type == CardType.SPLIT:
            if self.state.turn_in_round > 2:
                self.state.split_mode = True
                self.episode_stats["splits_used"] += 1
            if self.deck:
                self.current_card = self.deck.pop()
                if not self.current_card.is_pink:
                    self.state.subway_count += 1
            else:
                self.current_card = None

    def _get_observation(self) -> np.ndarray:
        obs = np.zeros(self.STATE_SIZE, dtype=np.float32)
        idx = 0

        # Game context (16 features)
        obs[idx + self.state.current_round] = 1.0
        idx += 4

        if self.current_card:
            obs[idx + self.current_card.card_type.value] = 1.0
            idx += 3
            if self.current_card.symbol:
                obs[idx + self.current_card.symbol.value] = 1.0
            idx += 4
            obs[idx] = 1.0 if self.current_card.is_pink else 0.0
            idx += 1
        else:
            idx += 8

        obs[idx] = self.state.subway_count / 5.0
        idx += 1
        obs[idx] = 1.0 if self.state.split_mode else 0.0
        idx += 1
        obs[idx] = self.state.turn_in_round / 11.0
        idx += 1
        obs[idx] = len(self.deck) / 11.0
        idx += 1

        # Station symbols - static but needed for understanding valid moves (208)
        obs[idx:idx + 208] = self._station_symbols.flatten()
        idx += 208

        # Station on central loop - static but important for scoring (52)
        obs[idx:idx + 52] = self._station_on_loop
        idx += 52

        # Line ownership per station (52 × 4 = 208)
        for sid in range(TokyoMap.NUM_STATIONS):
            for i, color in enumerate(GameState.LINE_COLORS):
                if sid in self.state.lines[color].stations:
                    obs[idx + sid * 4 + i] = 1.0
        idx += 208

        # Used sections (NUM_CONNECTIONS)
        for conn, conn_idx in self.map._connection_to_idx.items():
            if conn in self.state.all_sections:
                obs[idx + conn_idx] = 1.0
        idx += TokyoMap.NUM_CONNECTIONS

        # Double sections (NUM_CONNECTIONS)
        for conn, conn_idx in self.map._connection_to_idx.items():
            if conn in self.state.double_sections:
                obs[idx + conn_idx] = 1.0
        idx += TokyoMap.NUM_CONNECTIONS

        # Current line endpoints (52)
        if self.state.current_line:
            if self.state.split_mode:
                for sid in self.state.current_line.stations:
                    obs[idx + sid] = 1.0
            else:
                for sid in self.state.current_line.get_endpoints():
                    obs[idx + sid] = 1.0
        idx += TokyoMap.NUM_STATIONS

        # Interchange counts per station (52)
        for sid in range(TokyoMap.NUM_STATIONS):
            count = sum(1 for line in self.state.lines.values() if sid in line.stations)
            if sid in self.map.central_loop_stations:
                count += 1
            obs[idx + sid] = count / 5.0
        idx += TokyoMap.NUM_STATIONS

        # Loop stations connected (8)
        loop_stations_list = sorted(self.map.central_loop_stations)
        for i, sid in enumerate(loop_stations_list):
            if any(sid in line.stations for line in self.state.lines.values()):
                obs[idx + i] = 1.0
        idx += 8

        # Tourist stamps (8)
        outer_districts = [5, 6, 7, 8, 9, 10, 11, 12]
        for i, district in enumerate(outer_districts):
            if district in self.state.tourist_stamps:
                obs[idx + i] = 1.0
        idx += 8

        # Active objectives (5)
        for obj in SharedObjective:
            if obj in self.state.active_objectives:
                obs[idx + obj.value] = 1.0
        idx += 5

        # Current line scores (4) - helps agent understand progress
        for i, color in enumerate(GameState.LINE_COLORS):
            score = self.state.calculate_line_score(self.state.lines[color])
            obs[idx + i] = score / 50.0
        idx += 4

        # Score components (4) - normalized current score breakdown
        scores = self.state.calculate_final_score()
        obs[idx] = scores["total_lines"] / 100.0
        obs[idx + 1] = scores["tourist_stamps"] / 80.0
        obs[idx + 2] = scores["loop_penalty"] / 24.0
        obs[idx + 3] = scores["interchange_bonus"] / 100.0
        idx += 4

        return obs

    def get_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.MAX_ACTIONS, dtype=np.float32)
        mask[0] = 1.0

        if self.current_card and self.state and self.current_card.card_type != CardType.SPLIT:
            valid_moves = self._get_valid_moves_by_connection()
            for conn_idx in valid_moves:
                mask[1 + conn_idx] = 1.0
        return mask

    def _get_valid_moves_by_connection(self) -> dict[int, tuple[int, int, bool]]:
        if not self.current_card or not self.state or not self.state.current_line:
            return {}

        result = {}
        target_symbols = self.current_card.get_valid_symbols()
        is_joker = self.current_card.card_type == CardType.JOKER

        if self.state.split_mode:
            start_points = set(self.state.current_line.stations)
        else:
            start_points = set(self.state.current_line.get_endpoints())

        for conn_idx, (a, b) in self._idx_to_connection.items():
            from_id, to_id = None, None

            if a in start_points and b not in start_points:
                from_id, to_id = a, b
            elif b in start_points and a not in start_points:
                from_id, to_id = b, a
            elif a in start_points and b in start_points:
                from_id, to_id = a, b

            if from_id is None:
                continue

            to_station = self.map.stations[to_id]
            if to_station.symbol not in target_symbols:
                continue

            key = (min(from_id, to_id), max(from_id, to_id))
            is_green_edge = self.map.is_central_loop_edge(from_id, to_id)
            already_used = key in self.state.all_sections or is_green_edge

            if already_used and not is_joker:
                continue
            if already_used and key in self.state.double_sections:
                continue
            if already_used and self.state.current_line.has_section(from_id, to_id):
                continue
            if to_id in self.state.current_line.stations:
                continue
            if self.state._would_cross_existing(from_id, to_id):
                continue

            result[conn_idx] = (from_id, to_id, already_used)

        return result

    def get_valid_moves(self) -> list[tuple[int, int, bool]]:
        return list(self._get_valid_moves_by_connection().values())

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        reward = 0.0
        info = {}
        current_round = self.state.current_round

        if self.current_card:
            valid_moves = self._get_valid_moves_by_connection()
            made_move = False

            if 1 <= action <= TokyoMap.NUM_CONNECTIONS:
                conn_idx = action - 1
                if conn_idx in valid_moves:
                    from_id, to_id, is_double = valid_moves[conn_idx]
                    self.state.make_move(from_id, to_id, is_double)
                    made_move = True
                    self.episode_stats["moves_per_round"][current_round] += 1
                    if is_double:
                        self.episode_stats["doubles_used"] += 1

            if not made_move:
                self.episode_stats["passes_per_round"][current_round] += 1
                if self.state.split_mode:
                    self.state.clear_split_mode()

            self.episode_stats["cards_drawn_per_round"][current_round] += 1

        round_ended = self.state.subway_count >= 5
        done = False

        if not round_ended:
            self._draw_card()
            if self.current_card is None:
                round_ended = True

        if round_ended:
            if self.state.current_round < 3:
                self.state.current_round += 1
                self.state.start_round(self.state.current_round)
                self.deck = self._create_deck()
                self._draw_card()
            else:
                done = True
                final = self.state.calculate_final_score()
                reward = float(final["final"])
                info["final_score"] = final["final"]
                info["scores"] = final
                info["stats"] = self._compile_final_stats()

        return self._get_observation(), reward, done, info

    def _compile_final_stats(self) -> dict:
        stats = dict(self.episode_stats)
        stats["total_moves"] = sum(stats["moves_per_round"])
        stats["total_passes"] = sum(stats["passes_per_round"])

        stats["stations_per_line"] = {}
        stats["districts_per_line"] = {}
        for color, line in self.state.lines.items():
            stats["stations_per_line"][color] = len(line.stations)
            districts = set(self.map.stations[sid].district for sid in line.stations)
            stats["districts_per_line"][color] = len(districts)

        stats["total_stations"] = sum(stats["stations_per_line"].values())
        stats["total_districts"] = len(set(
            self.map.stations[sid].district
            for line in self.state.lines.values()
            for sid in line.stations
        ))

        interchange_counts = {2: 0, 3: 0, 4: 0, 5: 0}
        for sid in self.map.stations:
            count = sum(1 for line in self.state.lines.values() if sid in line.stations)
            if sid in self.map.central_loop_stations:
                count += 1
            if count >= 2:
                interchange_counts[min(count, 5)] += 1
        stats["interchanges"] = interchange_counts

        stats["loop_stations_connected"] = sum(
            1 for sid in self.map.central_loop_stations
            if any(sid in line.stations for line in self.state.lines.values())
        )
        stats["loop_stations_total"] = len(self.map.central_loop_stations)
        stats["tourist_stamps"] = len(self.state.tourist_stamps)
        stats["tourist_stamps_districts"] = list(self.state.tourist_stamps)

        return stats


class VectorizedTokyoEnv:
    def __init__(self, n_envs: int = 16, use_objectives: bool = True):
        self.n_envs = n_envs
        self.envs = [TokyoEnvironment(use_objectives=use_objectives) for _ in range(n_envs)]
        self.episode_rewards = [0.0] * n_envs
        self.episode_lengths = [0] * n_envs
        self.completed_episodes: list[dict] = []

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        states = []
        masks = []
        for env in self.envs:
            s = env.reset()
            m = env.get_action_mask()
            states.append(s)
            masks.append(m)
        self.episode_rewards = [0.0] * self.n_envs
        self.episode_lengths = [0] * self.n_envs
        self.completed_episodes = []
        return np.array(states), np.array(masks)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        next_states = []
        next_masks = []
        rewards = []
        dones = []
        infos = []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            ns, r, done, info = env.step(int(action))
            nm = env.get_action_mask()

            self.episode_rewards[i] += r
            self.episode_lengths[i] += 1

            if done:
                self.completed_episodes.append({
                    "reward": self.episode_rewards[i],
                    "length": self.episode_lengths[i],
                    "final_score": info.get("final_score", 0),
                    "scores": info.get("scores", {}),
                    "stats": info.get("stats", {}),
                })
                ns = env.reset()
                nm = env.get_action_mask()
                self.episode_rewards[i] = 0.0
                self.episode_lengths[i] = 0

            next_states.append(ns)
            next_masks.append(nm)
            rewards.append(r)
            dones.append(done)
            infos.append(info)

        return (
            np.array(next_states),
            np.array(next_masks),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            infos,
        )

    def get_completed_episodes(self) -> list[dict]:
        episodes = self.completed_episodes
        self.completed_episodes = []
        return episodes
