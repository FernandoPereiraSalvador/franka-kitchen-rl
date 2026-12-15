"""Recompensa potencial para el microondas de FrankaKitchen.

Ng, Harada y Russell (1999), Policy invariance under reward transformations.
El potencial guía la aproximación y el agarre. El bonus opcional de tracción
es una preferencia adicional de entrenamiento, fuera del término potencial.
"""

import gymnasium as gym
import mujoco
import numpy as np


class MicrowaveRewardWrapper(gym.Wrapper):
    def __init__(self, env, gamma=0.99, enabled=False, distance_weight=1.0,
                 opening_weight=2.0, distance_scale=0.4, grasp_enabled=False,
                 alignment_weight=0.5, contact_weight=0.0, pull_weight=0.0):
        super().__init__(env)
        if set(self.unwrapped.goal) != {"microwave"}:
            raise ValueError("Se requiere la tarea microwave como único objetivo.")
        if not 0 <= gamma <= 1 or not np.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError("Revisa gamma y distance_scale.")
        weights = (distance_weight, opening_weight, alignment_weight, contact_weight, pull_weight)
        if any(not np.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Los pesos deben ser finitos y no negativos.")

        self.gamma = gamma
        self.enabled = enabled
        self.distance_weight = distance_weight
        self.distance_scale = distance_scale
        self.opening_weight = opening_weight
        self.alignment_weight = alignment_weight if grasp_enabled else 0.0
        if (contact_weight or pull_weight) and not grasp_enabled:
            raise ValueError("Activa grasp_enabled para usar contact_weight o pull_weight.")
        self.contact_weight = contact_weight
        self.pull_weight = pull_weight
        self.grip_mode = bool(contact_weight or pull_weight)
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
        placement = float(np.exp(-(distance / 0.06)**2) * alignment * centering * clearance)
        # La manilla debe quedar entre los dedos y cerca de su eje de cierre.
        between = 0 < fraction < 1 and distance < 0.04 and alignment > 0.5
        return placement, bool(between)

    def contacts(self):
        """Distingue tocar con dos dedos de presionar desde lados opuestos."""
        data = self.unwrapped.data
        force = np.zeros(6)
        normals = [[], []]
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = int(contact.geom1), int(contact.geom2)
            if self.handle not in (a, b):
                continue
            finger = b if a == self.handle else a
            mujoco.mj_contactForce(self.model, data, i, force)
            if force[0] <= 1e-6:
                continue
            # Orientar todas las normales desde la manilla hacia el dedo.
            normal = contact.frame[:3] if a == self.handle else -contact.frame[:3]
            for side, ids in enumerate(self.fingers):
                if finger in ids:
                    normals[side].append(normal)
        bilateral = bool(normals[0] and normals[1])
        # Producto escalar menor que -0.5 equivale a más de 120 grados.
        opposed = any(np.dot(l, r) < -0.5 for l in normals[0] for r in normals[1])
        return int(bilateral), bool(opposed)

    def measure(self):
        g = self.geometry
        g.qpos[:] = self.unwrapped.data.qpos
        mujoco.mj_kinematics(self.model, g)
        distance = float(np.linalg.norm(g.site_xpos[self.ee_id] - g.site_xpos[self.handle_id]))
        error = abs(float(g.qpos[self.angle_index]) - self.target_angle) / abs(self.target_angle)
        progress = float(np.clip(1 - error, 0, 1))
        grip, between = self.grip_score()
        bilateral, opposed = self.contacts()
        grasp = between and opposed
        if self.grip_mode:
            proximity = 1 - np.tanh(distance / self.distance_scale)
            potential = (self.distance_weight * proximity
                         + self.alignment_weight * grip
                         + self.opening_weight * progress
                         + self.contact_weight * grasp)
        else:
            # Compatibilidad con los YAML de las ejecuciones anteriores.
            potential = (-self.distance_weight * np.tanh(distance / self.distance_scale)
                         - self.opening_weight * np.tanh(error)
                         + self.alignment_weight * grip)
        return {
            "distance_to_handle_m": distance,
            "opening_progress": progress,
            "grip_placement_score": grip,
            "bilateral_contact": bilateral,
            "opposed_grasp": grasp,
            "potential": float(potential),
        }

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        metrics = self.measure()
        self.previous_potential = metrics["potential"]
        self.max_progress = metrics["opening_progress"]
        self.previous_grasp = False
        return observation, {**info, **metrics}

    def step(self, action):
        if self.previous_potential is None:
            raise RuntimeError("Llama a reset() antes de step().")
        observation, reward, terminated, truncated, info = self.env.step(action)
        metrics = self.measure()
        # Al alcanzar el límite de pasos se conserva el potencial del siguiente estado.
        next_potential = 0.0 if terminated else metrics["potential"]
        # Solo premiar nuevos máximos con agarre en dos pasos consecutivos.
        # El máximo también se actualiza al hacer palanca para evitar cobrar dos veces.
        progress = metrics["opening_progress"]
        advance = max(0.0, progress - self.max_progress)
        held = self.previous_grasp and metrics["opposed_grasp"]
        self.max_progress = max(self.max_progress, progress)
        self.previous_grasp = metrics["opposed_grasp"]
        bonus = self.pull_weight * advance if self.enabled and held else 0.0
        shaping = 0.0
        if self.enabled:
            shaping = self.gamma * next_potential - self.previous_potential + bonus
        self.previous_potential = None if terminated or truncated else next_potential
        total = float(reward) + shaping
        info = {**info, **metrics, "original_reward": float(reward),
                "pull_bonus": bonus, "shaping_reward": float(shaping), "learning_reward": total}
        return observation, total, terminated, truncated, info
