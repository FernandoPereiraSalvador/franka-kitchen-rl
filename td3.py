"""TD3 para FrankaKitchen: acciones continuas limitadas a [-1, 1].

Necesita networks.py (Actor y Critic) y el ReplayBuffer de nuestro proyecto.
Este archivo implementa el aprendizaje; el bucle con la cocina irá en train.py.

Referencias para estudiar y citar en la memoria:
  Fujimoto, van Hoof y Meger (2018), Addressing Function Approximation Error
  in Actor-Critic Methods. https://arxiv.org/abs/1802.09477
  https://spinningup.openai.com/en/latest/algorithms/td3.html
"""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from networks import Actor, Critic


class TD3:
    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=256,
        actor_lr=3e-4,
        critic_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_delay=2,
        seed=42,
        device=None,
    ):
        if not 0 <= gamma <= 1:
            raise ValueError("gamma debe estar entre 0 y 1.")
        if not 0 < tau <= 1:
            raise ValueError("tau debe estar entre 0 (excluido) y 1.")
        if not isinstance(policy_delay, int) or policy_delay < 1:
            raise ValueError("policy_delay debe ser un entero positivo.")
        if policy_noise < 0 or noise_clip < 0:
            raise ValueError("Los parámetros de ruido no pueden ser negativos.")

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.total_updates = 0

        # Redes que aprenden: un actor y dos críticos independientes.
        self.actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_1 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_2 = Critic(state_dim, action_dim, hidden_dim).to(self.device)

        # Redes objetivo: inicialmente son copias exactas de las anteriores.
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        for network in (
            self.actor_target, self.critic_1_target, self.critic_2_target
        ):
            network.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic_1.parameters()) + list(self.critic_2.parameters()),
            lr=critic_lr,
        )
        self.loss_function = nn.MSELoss()

    def select_action(self, state, exploration_noise=0.0):
        """Devuelve una acción. Para evaluar, dejar exploration_noise=0."""
        if exploration_noise < 0:
            raise ValueError("exploration_noise no puede ser negativo.")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(
                f"Se esperaba un vector de {self.state_dim} valores. "
                "Pasa observacion['observation'], no el diccionario completo."
            )
        state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]

        # Ruido para explorar al interactuar con la cocina durante entrenamiento.
        if exploration_noise > 0:
            action = action + self.rng.normal(
                0.0, exploration_noise, size=self.action_dim
            )
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def train(self, replay_buffer, batch_size=256):
        """Realiza UNA actualización con un lote; no ejecuta episodios.

        Devuelve None si faltan experiencias. En otro caso devuelve las pérdidas.
        actor_loss es None en los pasos donde el actor no se actualiza.
        """
        if batch_size < 1:
            raise ValueError("batch_size debe ser positivo.")
        if len(replay_buffer) < batch_size:
            return None

        states, actions, rewards, next_states, terminated, truncated = (
            replay_buffer.sample(batch_size)
        )
        states, actions, rewards, next_states, terminated = [
            torch.as_tensor(values, dtype=torch.float32, device=self.device)
            for values in (states, actions, rewards, next_states, terminated)
        ]
        rewards = rewards.reshape(-1, 1)
        terminated = terminated.reshape(-1, 1)
        self.total_updates += 1

        # 1. Calcular el objetivo de Bellman sin construir gradientes.
        with torch.no_grad():
            # Este ruido suaviza la política objetivo. Es distinto del ruido
            # de exploración que se aplica en select_action().
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.actor_target(next_states) + noise).clamp(-1, 1)
            next_q1 = self.critic_1_target(next_states, next_actions)
            next_q2 = self.critic_2_target(next_states, next_actions)
            next_q = torch.minimum(next_q1, next_q2)

            # Si se completó la tarea, no hay retorno futuro.
            # Un truncamiento por límite de pasos NO elimina ese retorno.
            # train.py deberá reiniciar el episodio en ambos casos.
            target_q = rewards + self.gamma * (1.0 - terminated) * next_q

        # 2. Ambos críticos aprenden a aproximar el mismo objetivo.
        q1 = self.critic_1(states, actions)
        q2 = self.critic_2(states, actions)
        critic_loss = (
            self.loss_function(q1, target_q)
            + self.loss_function(q2, target_q)
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss_value = None
        # 3. Actualizar el actor con menos frecuencia que los críticos.
        if self.total_updates % self.policy_delay == 0:
            # Mantener fijos los pesos del crítico, pero permitir que el
            # gradiente atraviese su entrada para llegar al actor.
            self.critic_1.requires_grad_(False)
            actor_loss = -self.critic_1(states, self.actor(states)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            self.critic_1.requires_grad_(True)
            actor_loss_value = actor_loss.item()

            # 4. Acercar lentamente las redes objetivo a las redes actuales.
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic_1, self.critic_1_target)
            self._soft_update(self.critic_2, self.critic_2_target)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss_value,
            "updates": self.total_updates,
        }

    @torch.no_grad()
    def _soft_update(self, network, target_network):
        """Objetivo = (1 - tau) * objetivo + tau * red actual."""
        for parameter, target_parameter in zip(
            network.parameters(), target_network.parameters()
        ):
            target_parameter.mul_(1.0 - self.tau)
            target_parameter.add_(parameter, alpha=self.tau)

    def save_actor(self, filename):
        """Guarda SOLO el actor para evaluación, no para reanudar entrenamiento."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), path)

    def load_actor(self, filename):
        """Carga un actor de la misma arquitectura para seleccionar acciones.

        No restaura críticos, optimizadores ni memoria de experiencias.
        """
        weights = torch.load(filename, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(weights)
        self.actor_target.load_state_dict(weights)


if __name__ == "__main__":
    from replay_buffer import ReplayBuffer

    # Prueba de funcionamiento con datos ficticios: no entrena en la cocina.
    agent = TD3(state_dim=59, action_dim=9, hidden_dim=64, device="cpu")
    buffer = ReplayBuffer(capacity=100, seed=42)
    rng = np.random.default_rng(42)
    for i in range(64):
        buffer.push(
            rng.normal(size=59),
            rng.uniform(-1, 1, size=9),
            float(i % 10 == 0),
            rng.normal(size=59),
            i % 10 == 0,
            i % 10 == 1,
        )

    print("Dimensión de la acción:", agent.select_action(np.zeros(59)).shape)
    print("Actualización 1:", agent.train(buffer, batch_size=32))
    print("Actualización 2:", agent.train(buffer, batch_size=32))
    print("Prueba terminada. La cocina se conectará desde train.py.")
