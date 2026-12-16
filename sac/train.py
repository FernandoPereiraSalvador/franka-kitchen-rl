"""Entrenamiento y validación de TD3 y SAC para tres tareas de FrankaKitchen.

Estructura basada en la práctica Q-learning II de Intro2AI (LunarLander).
Cada agente implementa sus actualizaciones en td3.py o sac.py.
"""

import argparse
import csv
import json
import platform
import random
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import yaml

from replay_buffer import ReplayBuffer
from reward_shaping import MicrowaveRewardWrapper
from td3 import TD3
from sac import SAC

ROOT = Path(__file__).resolve().parent
gym.register_envs(gymnasium_robotics)


def algorithm(config):
    # Los resultados anteriores de TD3 se guardaron sin la clave algorithm.
    name = config.get("algorithm", "td3")
    if name not in ("td3", "sac") or name not in config:
        raise ValueError("El algoritmo debe tener su propia sección td3 o sac en el YAML.")
    return name


def make_agent(config, env, device):
    name = algorithm(config)
    agent_class = SAC if name == "sac" else TD3
    return agent_class(state_dim=env.observation_space["observation"].shape[0],
                       action_dim=env.action_space.shape[0], seed=config["seed"],
                       device=None if device == "auto" else device, **config[name])


def read_config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/td3.yaml")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-shaping", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config.setdefault("experiment", "custom")
    config.setdefault("shaping", {"enabled": False})
    if args.no_shaping:
        config["shaping"]["enabled"] = False
    for key, value in (("total_steps", args.steps), ("seed", args.seed), ("device", args.device)):
        if value is not None:
            config[key] = value

    name = config["experiment"]
    if not isinstance(name, str) or not name.replace("_", "").isalnum():
        parser.error("Usa letras, números y guiones bajos en experiment.")
    for key in ("enabled", "grasp_enabled"):
        if not isinstance(config["shaping"].get(key, False), bool):
            parser.error(f"shaping.{key} debe ser true o false.")
    for key in ("total_steps", "max_episode_steps", "learning_starts", "batch_size",
                "buffer_capacity", "eval_every", "loss_log_every", "torch_threads", "start_steps"):
        minimum = 0 if key == "start_steps" else 1
        if type(config[key]) is not int or config[key] < minimum:
            parser.error(f"{key} debe ser un entero mayor o igual que {minimum}.")
    if min(config["buffer_capacity"], config["learning_starts"]) < config["batch_size"]:
        parser.error("buffer_capacity y learning_starts deben ser al menos batch_size.")
    if config["device"] not in ("auto", "cpu", "cuda"):
        parser.error("Usa auto, cpu o cuda.")
    if algorithm(config) == "td3" and config["exploration_noise"] < 0:
        parser.error("exploration_noise debe ser no negativo.")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA no disponible. Usa --device cpu.")

    validation, test = config["validation_seeds"], config["test_seeds"]
    seeds = [config["seed"]] + validation + test
    if not validation or not test or any(type(s) is not int or s < 0 for s in seeds):
        parser.error("Usa semillas enteras no negativas para cada fase.")
    if len(set(seeds)) != len(seeds) or config["seed"] >= 2**32:
        parser.error("Usa semillas distintas y una semilla de entrenamiento menor que 2**32.")
    return config


def make_env(config, training=False, render_mode=None):
    task = config.get("task", "microwave")
    if task == "light switch":
        from light_switch import LightSwitchWrapper
        wrapper = LightSwitchWrapper
    elif task == "slide cabinet":
        from light_switch import SlideCabinetWrapper
        wrapper = SlideCabinetWrapper
    elif task == "microwave":
        wrapper = MicrowaveRewardWrapper
    else:
        raise ValueError(f"Tarea desconocida: {task}")
    env = gym.make("FrankaKitchen-v1", tasks_to_complete=[task],
                   terminate_on_tasks_completed=True, remove_task_when_completed=True,
                   max_episode_steps=config["max_episode_steps"], render_mode=render_mode)
    shaping = config.get("shaping", {}).copy()
    shaping["enabled"] = training and shaping.get("enabled", False)
    try:
        env = wrapper(env, gamma=config[algorithm(config)]["gamma"], **shaping)
        env.task_name = task
        env.distance_key = "switch_distance_m" if task == "light switch" else "distance_to_handle_m"
        env.progress_key = "switch_progress" if task == "light switch" else "opening_progress"
        return env
    except Exception:
        env.close()
        raise


def get_state(observation):
    return np.array(observation["observation"], dtype=np.float32, copy=True)


def evaluate(agent, env, seeds, training_step, phase):
    rows = []
    previous_mode = agent.actor.training
    agent.actor.eval()
    try:
        for episode, seed in enumerate(seeds, start=1):
            obs, info = env.reset(seed=seed)
            distance = info[env.distance_key]
            opening = info[env.progress_key]
            total = placement = 0.0
            steps = contacts = 0
            success = False
            while True:
                action = agent.select_action(get_state(obs))
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
                total += info["original_reward"]
                distance = min(distance, info[env.distance_key])
                opening = max(opening, info[env.progress_key])
                if env.task_name == "microwave":
                    contacts += info["bilateral_contact"]
                    placement = max(placement, info["grip_placement_score"])
                success = success or env.task_name in info["episode_task_completions"]
                if terminated or truncated:
                    break
            rows.append({
                "phase": phase, "training_step": training_step, "episode": episode,
                "seed": seed, "return": total, "steps": steps, "success": int(success),
                "terminated": int(terminated), "truncated": int(truncated),
                "min_distance_m": distance, "max_opening_progress": opening,
            })
            if env.task_name == "microwave":
                rows[-1].update(bilateral_contact_steps=contacts, max_grip_placement=placement)
    finally:
        agent.actor.train(previous_mode)

    returns = [row["return"] for row in rows]
    stats = {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns, ddof=1)) if len(rows) > 1 else 0.0,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "episodes": len(rows),
        "mean_min_distance_m": float(np.mean([r["min_distance_m"] for r in rows])),
        "mean_max_opening_progress": float(np.mean([r["max_opening_progress"] for r in rows])),
    }


    if env.task_name == "microwave":
        stats["bilateral_contact_episode_rate"] = float(np.mean([r["bilateral_contact_steps"] > 0 for r in rows]))
    return rows, stats


def selection_key(stats):
    # En caso de empate, priorizamos mayor apertura y menor distancia.
    return (stats["success_rate"], stats["mean_return"],
            round(stats["mean_max_opening_progress"], 4),
            -round(stats["mean_min_distance_m"], 4))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def validate(agent, env, seeds, step, folder, writer, best):
    rows, stats = evaluate(agent, env, seeds, step, "validation")
    if step == 0:
        writer.writerow(rows[0].keys())
    writer.writerows(row.values() for row in rows)
    agent.save_actor(folder / "checkpoints" / f"actor_step_{step:09d}.pt")
    agent.save_actor(folder / "actor_latest.pt")
    contact = ""
    if env.task_name == "microwave":
        contact = f" | Contacto bilateral: {stats['bilateral_contact_episode_rate']:.1%}"
    print(f"[validation] Paso {step} | Retorno: {stats['mean_return']:.3f} "
          f"± {stats['std_return']:.3f} | Éxito: {stats['success_rate']:.1%} | "
          f"Distancia: {100*stats['mean_min_distance_m']:.1f} cm | "
          f"Progreso: {stats['mean_max_opening_progress']:.1%}{contact}", flush=True)
    if best is None or selection_key(stats) > selection_key(best["stats"]):
        best = {"training_step": step, "stats": stats}
        agent.save_actor(folder / "actor_best.pt")
        save_json(folder / "best_validation.json", best)
        print(f"Modelo seleccionado por validación: paso {step}", flush=True)
    return best


def train(agent, env, eval_env, config, folder, train_csv, eval_csv, loss_csv):
    seed = config["seed"]
    budget = config["total_steps"]
    buffer = ReplayBuffer(capacity=config["buffer_capacity"], seed=seed)
    train_csv.writerow(["seed", "episode", "training_step", "episode_steps", "return",
                        "learning_return", "shaping_return", "min_distance_m", "max_opening_progress",
                        "success", "terminated", "truncated", "complete", "training_seconds"])
    is_sac = algorithm(config) == "sac"
    extra = ["alpha", "alpha_loss", "entropy"] if is_sac else []
    loss_csv.writerow(["training_step", "updates", "critic_loss", "actor_loss", "actor_loss_update", *extra])
    last_loss = last_update = best = None
    start = time.perf_counter()
    seconds = 0.0
    step = episode = episode_steps = 0
    status = "completed"

    try:
        best = validate(agent, eval_env, config["validation_seeds"], 0, folder, eval_csv, best)
        env.action_space.seed(seed)
        while step < budget:
            episode += 1
            obs, info = env.reset(seed=seed if episode == 1 else None)
            state = get_state(obs)
            distance = info[env.distance_key]
            opening = info[env.progress_key]
            total = learning = shaping = 0.0
            success = False

            while step < budget:
                tick = time.perf_counter()
                # Tras el inicio aleatorio, SAC muestrea su política y TD3 añade ruido.
                if step < config["start_steps"]:
                    action = env.action_space.sample()
                elif is_sac:
                    action = agent.select_action(state, explore=True)
                else:
                    action = agent.select_action(state, config["exploration_noise"])
                obs, reward, terminated, truncated, info = env.step(action)
                next_state = get_state(obs)
                buffer.push(state, action, reward, next_state, terminated, truncated)
                state = next_state
                step += 1
                episode_steps += 1
                total += info["original_reward"]
                learning += float(reward)
                shaping += info["shaping_reward"]
                distance = min(distance, info[env.distance_key])
                opening = max(opening, info[env.progress_key])
                success = success or env.task_name in info["episode_task_completions"]

                if step >= config["learning_starts"]:
                    losses = agent.train(buffer, batch_size=config["batch_size"])
                    if losses["actor_loss"] is not None:
                        last_loss, last_update = losses["actor_loss"], losses["updates"]
                    if any(v is not None and not np.isfinite(v) for v in losses.values()):
                        raise FloatingPointError(f"Valor no finito en el paso {step}.")
                    if losses["updates"] == 1 or step % config["loss_log_every"] == 0:
                        loss_csv.writerow([step, losses["updates"], losses["critic_loss"],
                                           last_loss, last_update, *[losses[key] for key in extra]])
                seconds += time.perf_counter() - tick

                if step % config["eval_every"] == 0 or step == budget:
                    best = validate(agent, eval_env, config["validation_seeds"], step,
                                    folder, eval_csv, best)
                if terminated or truncated:
                    break

            complete = terminated or truncated
            train_csv.writerow([seed, episode, step, episode_steps, total, learning, shaping,
                                distance, opening, int(success), int(terminated), int(truncated),
                                int(complete), seconds])
            episode_steps = 0
            print(f"Paso {step}/{budget} | Episodio {episode} | Retorno original: {total:.1f} | "
                  f"Retorno aprendizaje: {learning:.2f} | Éxito: {int(success)} | "
                  f"Dist. mín.: {100*distance:.1f} cm | Progreso máx.: {opening:.1%} | "
                  f"Actualizaciones: {agent.total_updates}", flush=True)

        agent.save_actor(folder / "actor_final.pt")
    except KeyboardInterrupt:
        status = "interrupted"
        if episode_steps:
            train_csv.writerow([seed, episode, step, episode_steps, total, learning, shaping,
                                distance, opening, int(success), int(terminated), int(truncated),
                                int(terminated or truncated), seconds])
        agent.save_actor(folder / "actor_interrupted.pt")
        print("Entrenamiento interrumpido. Actor guardado.")

    return {"status": status, "seed": seed, "training_steps": step,
            "gradient_updates": agent.total_updates, "training_seconds_excluding_evaluation": seconds,
            "wall_seconds": time.perf_counter() - start, "best_validation": best,
            "test_performed": False}


def main():
    config = read_config()
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["torch_threads"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    mode = "shaping" if config["shaping"].get("enabled") else "original"
    name = algorithm(config)
    task = config.get("task", "microwave")
    print(f"Tarea: {task}")
    base = ROOT / "results"
    if task != "microwave":
        base = base / task.replace(" ", "_")
    folder = base / f"{name}_review_{config['experiment']}_{mode}_seed{seed}_{stamp}"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    with ExitStack() as stack:
        env = stack.enter_context(make_env(config, training=True))
        eval_env = stack.enter_context(make_env(config))
        state_dim = env.observation_space["observation"].shape[0]
        action_dim = env.action_space.shape[0]
        if not (np.allclose(env.action_space.low, -1) and np.allclose(env.action_space.high, 1)):
            raise ValueError("Se requieren acciones en [-1, 1].")
        agent = make_agent(config, env, config["device"])
        print(f"{name.upper()} | Dispositivo: {agent.device} | Estado: {state_dim} | Acción: {action_dim}")
        print(f"Resultados: {folder}", flush=True)
        if config["total_steps"] < config["learning_starts"]:
            print("Aviso. El presupuesto es insuficiente para actualizar las redes.")

        rewards = {"algorithm": name, "training_reward": mode, "evaluation_reward": "original_sparse"}
        packages = ("torch", "numpy", "gymnasium", "gymnasium-robotics", "mujoco", "PyYAML")
        save_json(folder / "metadata.json", {
            **rewards, "environment": "FrankaKitchen-v1", "task": task,
            "shaping": config["shaping"], "state_dim": state_dim, "action_dim": action_dim,
            "device": str(agent.device), "python": platform.python_version(),
            "platform": platform.platform(), "packages": {name: version(name) for name in packages},
            "gpu": torch.cuda.get_device_name(agent.device) if agent.device.type == "cuda" else None,
        })

        def open_csv(name):
            file = stack.enter_context((folder / name).open("w", newline="", encoding="utf-8", buffering=1))
            return csv.writer(file)

        summary = train(agent, env, eval_env, config, folder, open_csv("train.csv"),
                        open_csv("evaluation.csv"), open_csv("losses.csv"))
        save_json(folder / "summary.json", {**summary, **rewards})
        print(f"Fin. Resultados y actor guardados en: {folder}")


if __name__ == "__main__":
    main()
