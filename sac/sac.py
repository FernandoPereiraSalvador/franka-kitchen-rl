"""Soft Actor-Critic con dos críticos y temperatura automática.

Haarnoja et al., Soft Actor-Critic Algorithms and Applications (2018).
https://arxiv.org/abs/1812.05905
"""

import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from networks import Critic


class GaussianActor(nn.Module):
    """Para cada acción predice una media y el logaritmo de su desviación."""

    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        features = self.network(state)
        return self.mean(features), self.log_std(features).clamp(-20, 2)

    def sample(self, state):
        mean, log_std = self(state)
        distribution = Normal(mean, log_std.exp())
        # rsample permite derivar la pérdida del actor a través de la acción.
        u = distribution.rsample()
        action = torch.tanh(u)
        # Corrección por tanh en forma estable, incluso para acciones cercanas a ±1.
        log_jacobian = 2 * (math.log(2) - u - F.softplus(-2 * u))
        log_prob = (distribution.log_prob(u) - log_jacobian).sum(dim=-1, keepdim=True)
        return action, log_prob


class SAC:
    def __init__(self, state_dim, action_dim, hidden_dim=256, actor_lr=1e-4,
                 critic_lr=3e-4, gamma=0.995, tau=0.005, initial_alpha=0.01,
                 alpha_lr=3e-4, target_entropy=None, seed=42, device=None):
        if not 0 <= gamma <= 1 or not 0 < tau <= 1:
            raise ValueError("Revisa gamma y tau.")
        if any(not math.isfinite(x) or x <= 0 for x in (initial_alpha, alpha_lr, actor_lr, critic_lr)):
            raise ValueError("La temperatura inicial y las tasas deben ser positivas y finitas.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.gamma = gamma
        self.tau = tau
        self.state_dim = state_dim
        self.total_updates = 0

        self.actor = GaussianActor(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_1 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_2 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_1_target = copy.deepcopy(self.critic_1).requires_grad_(False)
        self.critic_2_target = copy.deepcopy(self.critic_2).requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        parameters = list(self.critic_1.parameters()) + list(self.critic_2.parameters())
        self.critic_optimizer = torch.optim.Adam(parameters, lr=critic_lr)

        # Optimizamos log(alpha) para mantener positiva la temperatura.
        self.target_entropy = -float(action_dim) if target_entropy is None else float(target_entropy)
        if not math.isfinite(self.target_entropy):
            raise ValueError("La entropía objetivo debe ser finita.")
        self.log_alpha = torch.tensor(math.log(initial_alpha), device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    @torch.no_grad()
    def select_action(self, state, explore=False):
        state = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device)
        if state.shape != (self.state_dim,):
            raise ValueError(f"Se esperaba un estado de dimensión {self.state_dim}.")
        mean, log_std = self.actor(state.unsqueeze(0))
        # En validación y test usamos siempre la media antes de aplicar tanh.
        u = Normal(mean, log_std.exp()).sample() if explore else mean
        return torch.tanh(u)[0].cpu().numpy()

    def train(self, replay_buffer, batch_size=256):
        if len(replay_buffer) < batch_size:
            return None
        states, actions, rewards, next_states, terminated, _ = replay_buffer.sample(batch_size)
        states, actions, rewards, next_states, terminated = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in (states, actions, rewards, next_states, terminated)
        ]
        rewards = rewards.reshape(-1, 1)
        terminated = terminated.reshape(-1, 1)
        alpha = self.log_alpha.detach().exp()

        # 1. Objetivo de Bellman con entropía. El límite de pasos permite continuar.
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_states)
            q1 = self.critic_1_target(next_states, next_actions)
            q2 = self.critic_2_target(next_states, next_actions)
            next_value = torch.minimum(q1, q2) - alpha * next_log_prob
            target = rewards + self.gamma * (1 - terminated) * next_value

        # 2. Entrenar los dos críticos con el mismo objetivo.
        critic_loss = (F.mse_loss(self.critic_1(states, actions), target)
                       + F.mse_loss(self.critic_2(states, actions), target))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        # 3. Mejorar la política manteniendo fijos los críticos.
        self.critic_1.requires_grad_(False)
        self.critic_2.requires_grad_(False)
        try:
            new_actions, log_prob = self.actor.sample(states)
            q = torch.minimum(self.critic_1(states, new_actions), self.critic_2(states, new_actions))
            actor_loss = (alpha * log_prob - q).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic_1.requires_grad_(True)
            self.critic_2.requires_grad_(True)

        # 4. Ajustar la exploración según la entropía observada.
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # 5. Acercar lentamente las redes objetivo a los críticos actuales.
        self._soft_update(self.critic_1, self.critic_1_target)
        self._soft_update(self.critic_2, self.critic_2_target)
        self.total_updates += 1
        return {"updates": self.total_updates, "critic_loss": critic_loss.item(),
                "actor_loss": actor_loss.item(), "alpha": self.log_alpha.detach().exp().item(),
                "alpha_loss": alpha_loss.item(), "entropy": -log_prob.detach().mean().item()}

    @torch.no_grad()
    def _soft_update(self, network, target):
        for param, target_param in zip(network.parameters(), target.parameters()):
            target_param.lerp_(param, self.tau)

    def save_actor(self, filename):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), path)

    def load_actor(self, filename):
        weights = torch.load(filename, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(weights)
