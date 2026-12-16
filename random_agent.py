import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FrankaKitchen-v1",
    tasks_to_complete=["microwave"],
    render_mode="human",
    max_episode_steps=3000,
)

observacion, info = env.reset(seed=42)
env.action_space.seed(42)

print("Espacio de acciones:", env.action_space)
print("Claves de la observación:", observacion.keys())

recompensa_total = 0

for paso in range(3000):
    accion = env.action_space.sample()

    observacion, recompensa, terminado, truncado, info = env.step(accion)
    recompensa_total += recompensa

    if terminado or truncado:
        break

print("Pasos ejecutados:", paso + 1)
print("Recompensa total:", recompensa_total)

env.close()