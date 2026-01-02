"""
Proximal Policy Optimization (PPO) Algorithm

Improved network architecture:
- Deeper network with 6 residual blocks (was 3)
- Wider hidden layers (768 -> 384 taper)
- Separate feature extractors for actor/critic
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def orthogonal_init(layer, gain=1.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0)


class ResidualBlock(nn.Module):
    def __init__(self, size: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(size, size)
        self.fc2 = nn.Linear(size, size)
        self.ln = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        orthogonal_init(self.fc1, gain=np.sqrt(2))
        orthogonal_init(self.fc2, gain=0.1)

    def forward(self, x):
        residual = x
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.relu(self.ln(x + residual))


class ResidualStack(nn.Module):
    def __init__(self, size: int, n_blocks: int, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(size, dropout) for _ in range(n_blocks)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class ActorCritic(nn.Module):
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden: int = 768,
        n_shared_blocks: int = 4,
        n_head_blocks: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )

        self.shared_blocks = ResidualStack(hidden, n_shared_blocks, dropout)

        head_hidden = hidden // 2

        self.actor_transform = nn.Sequential(
            nn.Linear(hidden, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.ReLU(),
        )
        self.actor_blocks = ResidualStack(head_hidden, n_head_blocks, dropout)
        self.actor_head = nn.Linear(head_hidden, action_size)

        self.critic_transform = nn.Sequential(
            nn.Linear(hidden, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.ReLU(),
        )
        self.critic_blocks = ResidualStack(head_hidden, n_head_blocks, dropout)
        self.critic_head = nn.Linear(head_hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                orthogonal_init(m, gain=np.sqrt(2))
        orthogonal_init(self.actor_head, gain=0.01)
        orthogonal_init(self.critic_head, gain=1.0)

    def _shared_features(self, state):
        x = self.input_layer(state)
        return self.shared_blocks(x)

    def forward(self, state, mask):
        shared = self._shared_features(state)

        actor_features = self.actor_transform(shared)
        actor_features = self.actor_blocks(actor_features)
        logits = self.actor_head(actor_features)
        logits = logits.masked_fill(mask == 0, float('-inf'))

        critic_features = self.critic_transform(shared)
        critic_features = self.critic_blocks(critic_features)
        value = self.critic_head(critic_features)

        return Categorical(logits=logits), value

    def get_value(self, state):
        shared = self._shared_features(state)
        critic_features = self.critic_transform(shared)
        critic_features = self.critic_blocks(critic_features)
        return self.critic_head(critic_features)

    def get_policy(self, state, mask):
        shared = self._shared_features(state)
        actor_features = self.actor_transform(shared)
        actor_features = self.actor_blocks(actor_features)
        logits = self.actor_head(actor_features)
        logits = logits.masked_fill(mask == 0, float('-inf'))
        return Categorical(logits=logits)


class PPOAgent:
    def __init__(
        self,
        state_size: int,
        action_size: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        epochs: int = 6,
        batch_size: int = 256,
        hidden: int = 768,
        n_shared_blocks: int = 2,
        n_head_blocks: int = 2,
        dropout: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or get_device()
        self.entropy_coef = 0.05
        self.net = ActorCritic(
            state_size, action_size, hidden, n_shared_blocks, n_head_blocks, dropout
        ).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=500, eta_min=1e-5)
        self.memory = {"s": [], "a": [], "r": [], "d": [], "v": [], "lp": [], "m": []}

    def act(self, state: np.ndarray, mask: np.ndarray, deterministic: bool = False):
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        m = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist, val = self.net(s, m)
            a = dist.probs.argmax(-1) if deterministic else dist.sample()
            return a.item(), dist.log_prob(a).item(), val.item()

    def store(self, s, a, r, d, v, lp, m):
        self.memory["s"].append(s)
        self.memory["a"].append(a)
        self.memory["r"].append(r)
        self.memory["d"].append(d)
        self.memory["v"].append(v)
        self.memory["lp"].append(lp)
        self.memory["m"].append(m)

    def update(self, next_s, next_m):
        if len(self.memory["s"]) < self.batch_size:
            return
        s_t = torch.FloatTensor(next_s).unsqueeze(0).to(self.device)
        with torch.no_grad():
            nv = self.net.get_value(s_t).item()

        adv = np.zeros(len(self.memory["r"]), dtype=np.float32)
        ret = np.zeros_like(adv)
        gae = 0
        for t in reversed(range(len(self.memory["r"]))):
            mask = 1 - self.memory["d"][t]
            delta = self.memory["r"][t] + self.gamma * nv * mask - self.memory["v"][t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            adv[t] = gae
            ret[t] = adv[t] + self.memory["v"][t]
            nv = self.memory["v"][t]

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        states = torch.FloatTensor(np.array(self.memory["s"])).to(self.device)
        actions = torch.LongTensor(self.memory["a"]).to(self.device)
        old_lp = torch.FloatTensor(self.memory["lp"]).to(self.device)
        masks = torch.FloatTensor(np.array(self.memory["m"])).to(self.device)
        adv_t = torch.FloatTensor(adv).to(self.device)
        ret_t = torch.FloatTensor(ret).to(self.device)

        for _ in range(self.epochs):
            idx = np.random.permutation(len(states))
            for start in range(0, len(states), self.batch_size):
                end = min(start + self.batch_size, len(states))
                b = idx[start:end]
                dist, vals = self.net(states[b], masks[b])
                new_lp = dist.log_prob(actions[b])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_lp - old_lp[b])
                s1 = ratio * adv_t[b]
                s2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t[b]
                loss = (
                    -torch.min(s1, s2).mean()
                    + 0.5 * F.mse_loss(vals.squeeze(-1), ret_t[b])
                    - self.entropy_coef * entropy
                )
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

        self.scheduler.step()
        self.entropy_coef = max(0.005, self.entropy_coef * 0.995)
        for k in self.memory:
            self.memory[k].clear()

    def save(self, path: str, episode: int, best: float, history: list):
        torch.save({
            "net": self.net.state_dict(),
            "opt": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "episode": episode,
            "best": best,
            "history": history,
            "entropy_coef": self.entropy_coef,
        }, path)

    def load(self, path: str) -> dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.opt.load_state_dict(ckpt["opt"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if "entropy_coef" in ckpt:
            self.entropy_coef = ckpt["entropy_coef"]
        return ckpt


class PPOAgentParallel:
    def __init__(
        self,
        state_size: int,
        action_size: int,
        n_envs: int = 16,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        epochs: int = 6,
        batch_size: int = 256,
        hidden: int = 768,
        n_shared_blocks: int = 2,
        n_head_blocks: int = 2,
        dropout: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size
        self.n_envs = n_envs
        self.device = device or get_device()
        self.entropy_coef = 0.05

        self.net = ActorCritic(
            state_size, action_size, hidden, n_shared_blocks, n_head_blocks, dropout
        ).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=500, eta_min=1e-5)

    def act_batch(self, states: np.ndarray, masks: np.ndarray, deterministic: bool = False):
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

    def compute_gae(self, rewards, values, dones, next_value):
        n_steps = len(rewards)
        advantages = np.zeros(n_steps, dtype=np.float32)
        returns = np.zeros(n_steps, dtype=np.float32)
        gae = 0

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

    def update(self, rollout: dict):
        states = torch.FloatTensor(rollout["states"]).to(self.device)
        actions = torch.LongTensor(rollout["actions"]).to(self.device)
        old_log_probs = torch.FloatTensor(rollout["log_probs"]).to(self.device)
        masks = torch.FloatTensor(rollout["masks"]).to(self.device)
        advantages = torch.FloatTensor(rollout["advantages"]).to(self.device)
        returns = torch.FloatTensor(rollout["returns"]).to(self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_samples = len(states)
        for _ in range(self.epochs):
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_idx = indices[start:end]

                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_lp = old_log_probs[batch_idx]
                batch_masks = masks[batch_idx]
                batch_adv = advantages[batch_idx]
                batch_ret = returns[batch_idx]

                dist, vals = self.net(batch_states, batch_masks)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - batch_old_lp)
                surr1 = ratio * batch_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * batch_adv

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(vals.squeeze(-1), batch_ret)
                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

        self.scheduler.step()
        self.entropy_coef = max(0.005, self.entropy_coef * 0.995)

    def save(self, path: str, update: int, best: float, history: list):
        torch.save({
            "net": self.net.state_dict(),
            "opt": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "update": update,
            "best": best,
            "history": history,
            "entropy_coef": self.entropy_coef,
        }, path)

    def load(self, path: str) -> dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.opt.load_state_dict(ckpt["opt"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if "entropy_coef" in ckpt:
            self.entropy_coef = ckpt["entropy_coef"]
        return ckpt
