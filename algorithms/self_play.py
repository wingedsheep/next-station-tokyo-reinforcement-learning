"""
Self-Play Training for Next Station: Tokyo

Features:
- Opponent pool with historical checkpoints
- ELO rating system
- Relative reward based on score difference
"""

import os
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .ppo import ActorCritic, get_device


@dataclass
class Opponent:
    """A historical checkpoint serving as an opponent."""
    path: str
    elo: float = 1200.0
    games_played: int = 0
    wins: int = 0


@dataclass
class ELOTracker:
    """Tracks ELO ratings for self-play."""
    k_factor: float = 32.0
    current_elo: float = 1200.0
    history: list[float] = field(default_factory=list)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(self, opponent_elo: float, result: float) -> float:
        """
        Update ELO after a game.
        result: 1.0 = win, 0.5 = draw, 0.0 = loss
        """
        expected = self.expected_score(self.current_elo, opponent_elo)
        delta = self.k_factor * (result - expected)
        self.current_elo += delta
        self.history.append(self.current_elo)
        return delta


class SelfPlayAgent:
    """PPO agent designed for self-play training."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        epochs: int = 4,
        batch_size: int = 256,
        hidden: int = 512,
        n_shared_blocks: int = 2,
        n_head_blocks: int = 1,
        dropout: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or get_device()
        self.entropy_coef = 0.02

        self.net = ActorCritic(
            state_size, action_size, hidden, n_shared_blocks, n_head_blocks, dropout
        ).to(self.device)

        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=1000, eta_min=1e-5
        )

    def act_batch(
        self, states: np.ndarray, masks: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = torch.FloatTensor(states).to(self.device)
        m = torch.FloatTensor(masks).to(self.device)

        with torch.no_grad():
            dist, vals = self.net(s, m)
            if deterministic:
                actions = dist.probs.argmax(-1)
            else:
                actions = dist.sample()
            log_probs = dist.log_prob(actions)

        return actions.cpu().numpy(), log_probs.cpu().numpy(), vals.squeeze(-1).cpu().numpy()

    def compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[float],
        next_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_steps = len(rewards)
        advantages = np.zeros(n_steps, dtype=np.float32)
        returns = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0

        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]

            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_val * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return advantages, returns

    def update(self, rollout: dict) -> dict:
        states = torch.FloatTensor(rollout["states"]).to(self.device)
        actions = torch.LongTensor(rollout["actions"]).to(self.device)
        old_log_probs = torch.FloatTensor(rollout["log_probs"]).to(self.device)
        masks = torch.FloatTensor(rollout["masks"]).to(self.device)
        advantages = torch.FloatTensor(rollout["advantages"]).to(self.device)
        returns = torch.FloatTensor(rollout["returns"]).to(self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_samples = len(states)
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        for _ in range(self.epochs):
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_idx = indices[start:end]

                dist, vals = self.net(states[batch_idx], masks[batch_idx])
                new_log_probs = dist.log_prob(actions[batch_idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs[batch_idx])
                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[batch_idx]

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(vals.squeeze(-1), returns[batch_idx])
                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                n_updates += 1

        self.scheduler.step()

        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
        }

    def save(self, path: str, metadata: Optional[dict] = None):
        data = {
            "net": self.net.state_dict(),
            "opt": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "entropy_coef": self.entropy_coef,
        }
        if metadata:
            data.update(metadata)
        torch.save(data, path)

    def load(self, path: str) -> dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        if "opt" in ckpt:
            self.opt.load_state_dict(ckpt["opt"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if "entropy_coef" in ckpt:
            self.entropy_coef = ckpt["entropy_coef"]
        return ckpt

    def load_weights_only(self, path: str):
        """Load only network weights (for opponents)."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])


class OpponentPool:
    """Manages a pool of historical opponents for self-play."""

    def __init__(
        self,
        save_dir: str,
        max_opponents: int = 20,
        initial_elo: float = 1200.0,
    ):
        self.save_dir = save_dir
        self.max_opponents = max_opponents
        self.initial_elo = initial_elo
        self.opponents: list[Opponent] = []

        os.makedirs(save_dir, exist_ok=True)

    def add_checkpoint(self, agent: SelfPlayAgent, update_num: int, elo: float):
        """Save current agent as a new opponent."""
        path = os.path.join(self.save_dir, f"opponent_{update_num:05d}.pt")
        agent.save(path, {"elo": elo, "update": update_num})

        opponent = Opponent(path=path, elo=elo)
        self.opponents.append(opponent)

        if len(self.opponents) > self.max_opponents:
            old = self.opponents.pop(0)
            if os.path.exists(old.path):
                os.remove(old.path)

    def sample_opponent(self, current_elo: float, temperature: float = 1.0) -> Optional[Opponent]:
        """Sample an opponent, weighted by ELO similarity."""
        if not self.opponents:
            return None

        elo_diffs = np.array([abs(op.elo - current_elo) for op in self.opponents])
        weights = np.exp(-elo_diffs / (200.0 * temperature))
        weights /= weights.sum()

        return np.random.choice(self.opponents, p=weights)

    def update_opponent_elo(self, opponent: Opponent, result: float, current_elo: float):
        """Update opponent's ELO after a game."""
        k = 16.0
        expected = 1.0 / (1.0 + 10 ** ((current_elo - opponent.elo) / 400.0))
        opponent.elo += k * (result - expected)
        opponent.games_played += 1
        if result > 0.5:
            opponent.wins += 1


class SelfPlayTrainer:
    """Orchestrates self-play training."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        n_envs: int = 8,
        save_dir: str = "checkpoints_selfplay",
        checkpoint_interval: int = 50,
        max_opponents: int = 20,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.n_envs = n_envs
        self.save_dir = save_dir
        self.checkpoint_interval = checkpoint_interval

        os.makedirs(save_dir, exist_ok=True)

        self.agent = SelfPlayAgent(state_size, action_size)
        self.opponent_agent = SelfPlayAgent(state_size, action_size)

        self.opponent_pool = OpponentPool(
            os.path.join(save_dir, "opponents"),
            max_opponents=max_opponents,
        )

        self.elo = ELOTracker()
        self.stats = {
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "total_games": 0,
            "score_history": [],
            "margin_history": [],
        }

    def _load_opponent(self, opponent: Optional[Opponent]):
        """Load opponent weights or use current agent as opponent."""
        if opponent is None:
            self.opponent_agent.net.load_state_dict(self.agent.net.state_dict())
        else:
            self.opponent_agent.load_weights_only(opponent.path)

    def train(
        self,
        n_updates: int = 1000,
        steps_per_update: int = 256,
        use_objectives: bool = True,
        self_play_ratio: float = 0.5,
    ):
        from environments.next_station_tokyo.dual_environment import VectorizedDualEnv

        env = VectorizedDualEnv(n_envs=self.n_envs, use_objectives=use_objectives)

        print(f"\nSelf-Play Training on {self.agent.device}")
        print(f"  Environments: {self.n_envs}")
        print(f"  Steps/update: {steps_per_update}")
        print(f"  Updates: {n_updates}")
        print(f"  Network params: {sum(p.numel() for p in self.agent.net.parameters()):,}")

        obs_a, masks_a, obs_b, masks_b = env.reset()
        current_opponent = None

        for update in range(n_updates):
            if random.random() < self_play_ratio or not self.opponent_pool.opponents:
                current_opponent = None
                self._load_opponent(None)
            else:
                current_opponent = self.opponent_pool.sample_opponent(self.elo.current_elo)
                self._load_opponent(current_opponent)

            rollout = {
                "states": [], "actions": [], "rewards": [], "dones": [],
                "values": [], "log_probs": [], "masks": [],
            }

            for _ in range(steps_per_update):
                actions_a, log_probs_a, values_a = self.agent.act_batch(obs_a, masks_a)

                with torch.no_grad():
                    actions_b, _, _ = self.opponent_agent.act_batch(obs_b, masks_b)

                next_obs_a, next_masks_a, next_obs_b, next_masks_b, rewards_a, rewards_b, dones, infos = env.step(
                    actions_a, actions_b
                )

                for i in range(self.n_envs):
                    rollout["states"].append(obs_a[i])
                    rollout["actions"].append(actions_a[i])
                    rollout["rewards"].append(rewards_a[i])
                    rollout["dones"].append(dones[i])
                    rollout["values"].append(values_a[i])
                    rollout["log_probs"].append(log_probs_a[i])
                    rollout["masks"].append(masks_a[i])

                for info in infos:
                    self._record_game(info, current_opponent)

                obs_a, masks_a = next_obs_a, next_masks_a
                obs_b, masks_b = next_obs_b, next_masks_b

            _, _, next_values = self.agent.act_batch(obs_a, masks_a)

            all_advantages = []
            all_returns = []

            for i in range(self.n_envs):
                env_indices = list(range(i, len(rollout["rewards"]), self.n_envs))
                env_rewards = [rollout["rewards"][j] for j in env_indices]
                env_values = [rollout["values"][j] for j in env_indices]
                env_dones = [rollout["dones"][j] for j in env_indices]

                adv, ret = self.agent.compute_gae(env_rewards, env_values, env_dones, next_values[i])
                all_advantages.append(adv)
                all_returns.append(ret)

            final_advantages = np.zeros(len(rollout["rewards"]), dtype=np.float32)
            final_returns = np.zeros(len(rollout["rewards"]), dtype=np.float32)

            for i in range(self.n_envs):
                env_indices = list(range(i, len(rollout["rewards"]), self.n_envs))
                for j, idx in enumerate(env_indices):
                    final_advantages[idx] = all_advantages[i][j]
                    final_returns[idx] = all_returns[i][j]

            rollout["states"] = np.array(rollout["states"])
            rollout["actions"] = np.array(rollout["actions"])
            rollout["masks"] = np.array(rollout["masks"])
            rollout["log_probs"] = np.array(rollout["log_probs"])
            rollout["advantages"] = final_advantages
            rollout["returns"] = final_returns

            train_stats = self.agent.update(rollout)

            if (update + 1) % 10 == 0:
                win_rate = self.stats["wins"] / max(1, self.stats["total_games"])
                avg_margin = np.mean(self.stats["margin_history"][-100:]) if self.stats["margin_history"] else 0
                lr = self.agent.opt.param_groups[0]['lr']

                print(
                    f"Update {update+1:4d} | ELO: {self.elo.current_elo:.0f} | "
                    f"Win: {win_rate:.1%} | Margin: {avg_margin:.1f} | "
                    f"Games: {self.stats['total_games']} | LR: {lr:.1e}"
                )

            if (update + 1) % self.checkpoint_interval == 0:
                self.opponent_pool.add_checkpoint(self.agent, update + 1, self.elo.current_elo)
                self.save(os.path.join(self.save_dir, "latest.pt"), update + 1)
                print(f"         Added opponent checkpoint (pool size: {len(self.opponent_pool.opponents)})")

        self.save(os.path.join(self.save_dir, "final.pt"), n_updates)
        print(f"\nTraining complete! Final ELO: {self.elo.current_elo:.0f}")

        return self.agent

    def _record_game(self, info: dict, opponent: Optional[Opponent]):
        """Record game outcome and update ELO."""
        self.stats["total_games"] += 1
        self.stats["score_history"].append(info["score_a"])
        self.stats["margin_history"].append(info["margin"])

        if info["winner"] == "A":
            result = 1.0
            self.stats["wins"] += 1
        elif info["winner"] == "B":
            result = 0.0
            self.stats["losses"] += 1
        else:
            result = 0.5
            self.stats["ties"] += 1

        opponent_elo = opponent.elo if opponent else self.elo.current_elo
        self.elo.update(opponent_elo, result)

        if opponent:
            self.opponent_pool.update_opponent_elo(opponent, 1.0 - result, self.elo.current_elo)

    def save(self, path: str, update: int):
        self.agent.save(path, {
            "update": update,
            "elo": self.elo.current_elo,
            "elo_history": self.elo.history,
            "stats": self.stats,
        })

    def load(self, path: str) -> dict:
        ckpt = self.agent.load(path)
        if "elo" in ckpt:
            self.elo.current_elo = ckpt["elo"]
        if "elo_history" in ckpt:
            self.elo.history = ckpt["elo_history"]
        if "stats" in ckpt:
            self.stats = ckpt["stats"]
        return ckpt
