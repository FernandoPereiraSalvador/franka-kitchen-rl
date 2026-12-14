"""Recompensa potencial y medidas geométricas para FrankaKitchen/microwave.

F(s, s') = gamma * Phi(s') - Phi(s).
En una terminación real Phi(s')=0; en un truncamiento se conserva Phi(s').
Referencia: Ng, Harada y Russell (1999), Policy invariance under reward
transformations: Theory and application to reward shaping.
https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf

No modifica la física, observaciones, acciones ni condición de éxito.
La geometría exacta se usa como información del simulador para diseñar la
recompensa; la política sigue recibiendo el vector observation de 59 valores.
"""

import gymnasium as gym
import mujoco
import numpy as np


class MicrowaveRewardWrapper(gym.Wrapper):
    def __init__(
        self, env, gamma=0.99, enabled=False,
        distance_weight=1.0, opening_weight=2.0, distance_scale=0.4,
    ):
        super().__init__(env)
        if not 0 <= gamma <= 1:
            raise ValueError("gamma debe estar entre 0 y 1.")
        if any(not np.isfinite(v) or v < 0 for v in (distance_weight, opening_weight)):
            raise ValueError("Los pesos deben ser finitos y no negativos.")
        if not np.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError("distance_scale debe ser finito y positivo.")
        if set(self.unwrapped.goal) != {"microwave"}:
            raise ValueError("Este wrapper requiere SOLO la tarea microwave.")
        self.enabled = bool(enabled)
        self.gamma = gamma
        self.distance_weight = distance_weight
        self.opening_weight = opening_weight
        self.distance_scale = distance_scale
        self.model = self.unwrapped.model
        self.ee_id = self._find(mujoco.mjtObj.mjOBJ_SITE, "end_effector")
        self.handle_id = self._find(mujoco.mjtObj.mjOBJ_SITE, "microhandle_site")
        joint_id = self._find(mujoco.mjtObj.mjOBJ_JOINT, "microwave")
        self.angle_index = int(self.model.jnt_qposadr[joint_id])
        self.target_angle = float(np.asarray(self.unwrapped.goal["microwave"]).item())
        self.angle_scale = abs(self.target_angle)
        if self.angle_scale < 1e-6:
            raise ValueError("Se esperaba un objetivo de apertura distinto de cero.")

        # Calcular coordenadas en una copia de datos. No se toca el estado
        # físico, el solver ni sus cachés en la simulación original.
        self.geometry = mujoco.MjData(self.model)
        self.previous_potential = None

    def _find(self, kind, name):
        identifier = mujoco.mj_name2id(self.model, kind, name)
        if identifier < 0:
            raise ValueError(f"No existe '{name}' en este modelo de MuJoCo.")
        return identifier

    def measure(self):
        self.geometry.qpos[:] = self.unwrapped.data.qpos
        mujoco.mj_kinematics(self.model, self.geometry)
        distance = float(np.linalg.norm(
            self.geometry.site_xpos[self.ee_id]
            - self.geometry.site_xpos[self.handle_id]
        ))
        angle = float(self.geometry.qpos[self.angle_index])
        error = abs(angle - self.target_angle)
        # Potencial fijo y acotado: menor distancia/error -> potencial mayor.
        potential = (
            -self.distance_weight * np.tanh(distance / self.distance_scale)
            -self.opening_weight * np.tanh(error / self.angle_scale)
        )
        return {
            "distance_to_handle_m": distance,
            "microwave_angle_rad": angle,
            "angle_error_rad": error,
            "opening_progress": float(np.clip(1 - error / self.angle_scale, 0, 1)),
            "potential": float(potential),
        }

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        metrics = self.measure()
        self.previous_potential = metrics["potential"]
        return observation, {**info, **metrics}

    def step(self, action):
        if self.previous_potential is None:
            raise RuntimeError("Llama a reset() antes de step().")
        observation, reward, terminated, truncated, info = self.env.step(action)
        metrics = self.measure()
        # TimeLimit no es un estado terminal: TD3 seguirá haciendo bootstrap.
        next_potential = 0.0 if terminated else metrics["potential"]
        shaping = (
            self.gamma * next_potential - self.previous_potential
            if self.enabled else 0.0
        )
        self.previous_potential = metrics["potential"]
        learning_reward = float(reward) + shaping
        info = {
            **info, **metrics,
            "original_reward": float(reward),
            "shaping_reward": float(shaping),
            "learning_reward": learning_reward,
        }
        if terminated or truncated:
            self.previous_potential = None
        return observation, learning_reward, terminated, truncated, info
