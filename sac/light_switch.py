"""Recompensa potencial para el interruptor de FrankaKitchen."""
import gymnasium as gym
import mujoco
import numpy as np


class LightSwitchWrapper(gym.Wrapper):
    def __init__(self, env, gamma, enabled=False, distance_weight=0.25,
                 progress_weight=0.55, distance_scale=0.4):
        super().__init__(env)
        if set(self.unwrapped.goal) != {"light switch"}:
            raise ValueError("Se requiere la tarea light switch.")
        if not 0 <= gamma <= 1 or not np.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError("Revisa gamma y distance_scale.")
        if any(not np.isfinite(w) or w < 0 for w in (distance_weight, progress_weight)):
            raise ValueError("Los pesos deben ser finitos y no negativos.")
        self.gamma = gamma
        self.enabled = enabled
        self.distance_weight = distance_weight
        self.progress_weight = progress_weight
        self.distance_scale = distance_scale
        self.model = self.unwrapped.model
        self.geometry = mujoco.MjData(self.model)
        self.hand = self.model.site("end_effector").id
        self.switch = self.model.site("light_site").id
        self.previous_potential = None

    def measure(self, obs):
        # Actualizar las posiciones en una copia sin alterar la física.
        g = self.geometry
        g.qpos[:] = self.unwrapped.data.qpos
        mujoco.mj_kinematics(self.model, g)
        distance = float(np.linalg.norm(g.site_xpos[self.hand] - g.site_xpos[self.switch]))

        # Usamos las dos componentes de la meta que proporciona Gymnasium.
        goal = obs["desired_goal"]["light switch"]
        actual = obs["achieved_goal"]["light switch"]
        error = np.linalg.norm(goal - actual)
        progress = float(np.clip(1 - error / max(np.linalg.norm(goal), 1e-9), 0, 1))
        proximity = 1 - np.tanh(distance / self.distance_scale)
        potential = self.distance_weight * proximity + self.progress_weight * progress
        return {"switch_distance_m": distance, "switch_progress": progress,
                "potential": float(potential)}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        metrics = self.measure(obs)
        self.previous_potential = metrics["potential"]
        return obs, {**info, **metrics}

    def step(self, action):
        if self.previous_potential is None:
            raise RuntimeError("Llama a reset() antes de step().")
        obs, reward, terminated, truncated, info = self.env.step(action)
        metrics = self.measure(obs)
        future = 0.0 if terminated else metrics["potential"]
        shaping = self.gamma * future - self.previous_potential if self.enabled else 0.0
        self.previous_potential = None if terminated or truncated else future
        total = float(reward) + shaping
        return obs, total, terminated, truncated, {
            **info, **metrics, "original_reward": float(reward),
            "shaping_reward": float(shaping), "learning_reward": total,
        }
