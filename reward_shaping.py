"""Recompensa potencial para el microondas de FrankaKitchen.

Ng, Harada y Russell (1999), Policy invariance under reward transformations.
El potencial combina distancia, error de apertura y posición de la pinza.
"""

import gymnasium as gym
import mujoco
import numpy as np


class MicrowaveRewardWrapper(gym.Wrapper):
    def __init__(self, env, gamma=0.99, enabled=False, distance_weight=1.0,
                 opening_weight=2.0, distance_scale=0.4, grasp_enabled=False,
                 alignment_weight=0.5):
        super().__init__(env)
        if set(self.unwrapped.goal) != {"microwave"}:
            raise ValueError("Se requiere la tarea microwave como único objetivo.")
        if not 0 <= gamma <= 1 or not np.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError("Revisa gamma y distance_scale.")
        weights = (distance_weight, opening_weight, alignment_weight)
        if any(not np.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Los pesos deben ser finitos y no negativos.")

        self.gamma = gamma
        self.enabled = enabled
        self.distance_weight = distance_weight
        self.distance_scale = distance_scale
        self.opening_weight = opening_weight
        self.alignment_weight = alignment_weight if grasp_enabled else 0.0
        self.previous_potential = None

        # Usamos una copia para medir la geometría sin alterar la simulación.
        self.model = self.unwrapped.model
        self.geometry = mujoco.MjData(self.model)
        self.ee_id = self.model.site("end_effector").id
        self.handle_id = self.model.site("microhandle_site").id
        self.angle_index = int(self.model.jnt_qposadr[self.model.joint("microwave").id])
        self.target_angle = float(np.asarray(self.unwrapped.goal["microwave"]).item())
        if abs(self.target_angle) < 1e-6:
            raise ValueError("El ángulo objetivo debe ser distinto de cero.")
        self._setup_grasp_geometry()

    def _setup_grasp_geometry(self):
        # Las cápsulas son las superficies de contacto de la pinza y la manilla.
        m = self.model
        self.fingers = []
        self.pads = []
        for name in ("panda0_leftfinger", "panda0_rightfinger"):
            body = m.body(name).id
            ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body
                   and (m.geom_contype[g] or m.geom_conaffinity[g])]
            pads = [g for g in ids if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)]
            if not pads:
                raise ValueError(f"No se encuentran superficies de contacto en {name}.")
            self.fingers.append(set(ids))
            self.pads.append(pads)

        body = m.site_bodyid[self.handle_id]
        centre = m.site_pos[self.handle_id]
        matches = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body
                   and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
                   and (m.geom_contype[g] or m.geom_conaffinity[g])
                   and np.linalg.norm(m.geom_pos[g] - centre) < 1e-5]
        if len(matches) != 1:
            raise ValueError("No se pudo identificar la manilla.")
        self.handle = matches[0]
        radii = [float(m.geom_size[ids, 0].mean()) for ids in self.pads]
        self.desired_gap = 2 * float(m.geom_size[self.handle, 0]) + sum(radii) + 0.01

    def grip_score(self):
        """Puntúa la colocación de la pinza alrededor de la manilla."""
        g = self.geometry
        left, right = [g.geom_xpos[ids].mean(axis=0) for ids in self.pads]
        centre = (left + right) / 2
        handle = g.geom_xpos[self.handle]
        axis = g.geom_xmat[self.handle].reshape(3, 3)[:, 2]

        # Punto más próximo en el 80 % central de la manilla, lejos de los soportes.
        limit = 0.8 * self.model.geom_size[self.handle, 1]
        target = handle + np.clip(np.dot(centre - handle, axis), -limit, limit) * axis
        distance = float(np.linalg.norm(centre - target))
        span = right - left
        gap = float(np.linalg.norm(span))
        closing_axis = span / max(gap, 1e-9)
        fraction = float(np.dot(target - left, closing_axis) / max(gap, 1e-9))

        centering = max(0.0, 1.0 - abs(2 * fraction - 1))
        alignment = np.clip(1 - np.dot(closing_axis, axis)**2, 0, 1)
        clearance = np.exp(-((gap - self.desired_gap) / 0.03)**2)
        return float(np.exp(-(distance / 0.06)**2) * alignment * centering * clearance)

    def bilateral_contact(self):
        """Comprueba si ambos dedos ejercen fuerza sobre la manilla."""
        data = self.unwrapped.data
        force = np.zeros(6)
        touching = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.handle in pair:
                mujoco.mj_contactForce(self.model, data, i, force)
                if force[0] > 1e-6:
                    touching.update(pair)
        return int(all(touching & finger for finger in self.fingers))

    def measure(self):
        g = self.geometry
        g.qpos[:] = self.unwrapped.data.qpos
        mujoco.mj_kinematics(self.model, g)
        distance = float(np.linalg.norm(g.site_xpos[self.ee_id] - g.site_xpos[self.handle_id]))
        error = abs(float(g.qpos[self.angle_index]) - self.target_angle) / abs(self.target_angle)
        grip = self.grip_score()
        potential = (-self.distance_weight * np.tanh(distance / self.distance_scale)
                     - self.opening_weight * np.tanh(error)
                     + self.alignment_weight * grip)
        return {
            "distance_to_handle_m": distance,
            "opening_progress": float(np.clip(1 - error, 0, 1)),
            "grip_placement_score": grip,
            "bilateral_contact": self.bilateral_contact(),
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
        # Al alcanzar el límite de pasos se conserva el potencial del siguiente estado.
        next_potential = 0.0 if terminated else metrics["potential"]
        shaping = self.gamma * next_potential - self.previous_potential if self.enabled else 0.0
        self.previous_potential = None if terminated or truncated else next_potential
        total = float(reward) + shaping
        info = {**info, **metrics, "original_reward": float(reward),
                "shaping_reward": float(shaping), "learning_reward": total}
        return observation, total, terminated, truncated, info
