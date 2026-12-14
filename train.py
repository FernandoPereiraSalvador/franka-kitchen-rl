"""Entrenamiento de TD3 con recompensa potencial para FrankaKitchen.

Ejecutar: python3 train_mejorado.py --config configs/td3_B_buffer.yaml
Prueba corta: añadir --steps 1200
Requiere td3.py, networks.py, replay_buffer.py y reward_shaping.py.
La evaluación utiliza exclusivamente la recompensa original del entorno.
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
from td3 import TD3
from reward_shaping import MicrowaveRewardWrapper

ROOT = Path(__file__).resolve().parent
gym.register_envs(gymnasium_robotics)


def make_env(config, training=False, render_mode=None):
    # Dos llamadas producen dos simulaciones independientes: train y evaluación.
    env = gym.make(
        "FrankaKitchen-v1",
        tasks_to_complete=["microwave"],
        terminate_on_tasks_completed=True,
        remove_task_when_completed=True,
        max_episode_steps=config["max_episode_steps"],
        render_mode=render_mode,
    )
    shaping = config.get("shaping", {})
    try:
        return MicrowaveRewardWrapper(
            env,
            gamma=config["td3"]["gamma"],
            enabled=training and shaping.get("enabled", False),
            distance_weight=shaping.get("distance_weight", 1.0),
            opening_weight=shaping.get("opening_weight", 2.0),
            distance_scale=shaping.get("distance_scale", 0.4),
            grasp_enabled=shaping.get("grasp_enabled", False),
            alignment_weight=shaping.get("alignment_weight", 0.5),
        )
    except Exception:
        env.close()
        raise


def get_state(observation):
    # La red recibe el vector físico, no el diccionario completo del entorno.
    return np.array(observation["observation"], dtype=np.float32, copy=True)


def evaluate(agent, env, seeds, training_step, phase):
    """Episodios completos sin exploración, sin memoria y sin aprendizaje."""
    rows = []
    previous_mode = agent.actor.training
    agent.actor.eval()
    try:
        for episode, seed in enumerate(seeds, start=1):
            observation, info = env.reset(seed=seed)
            min_distance = info["distance_to_handle_m"]
            max_opening = info["opening_progress"]
            episode_return = 0.0
            success = False
            steps = 0
            contact_steps = 0
            max_placement = 0.0
            while True:
                action = agent.select_action(get_state(observation))
                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += info["original_reward"]
                min_distance = min(min_distance, info["distance_to_handle_m"])
                max_opening = max(max_opening, info["opening_progress"])
                steps += 1
                contact_steps += info["bilateral_contact"]
                max_placement = max(max_placement, info["grip_placement_score"])
                success = success or "microwave" in info["episode_task_completions"]
                if terminated or truncated:
                    break
            rows.append({
                "phase": phase, "training_step": training_step,
                "episode": episode, "seed": seed, "return": episode_return,
                "steps": steps, "success": int(success),
                "bilateral_contact_steps": contact_steps, "max_grip_placement": max_placement,
                "min_distance_m": min_distance, "max_opening_progress": max_opening,
                "terminated": int(terminated), "truncated": int(truncated),
            })
    finally:
        agent.actor.train(previous_mode)
    returns = np.array([row["return"] for row in rows])
    return rows, {
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "episodes": len(rows),
        "bilateral_contact_episode_rate": float(np.mean([r["bilateral_contact_steps"] > 0 for r in rows])),
        "mean_min_distance_m": float(np.mean([r["min_distance_m"] for r in rows])),
        "mean_max_opening_progress": float(np.mean([r["max_opening_progress"] for r in rows])),
    }


def selection_key(stats):
    """Orden de selección fijado antes del experimento, solo con validación."""
    return (stats["success_rate"], stats["mean_return"],
            round(stats["mean_max_opening_progress"], 4),
            -round(stats["mean_min_distance_m"], 4))


def read_config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/td3_B_buffer.yaml")
    parser.add_argument("--steps", type=int, help="Sobrescribe total_steps del YAML.")
    parser.add_argument("--seed", type=int, help="Semilla de entrenamiento.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-shaping", action="store_true",
                        help="Control con recompensa original, mismo presupuesto y diagnósticos.")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config.setdefault("experiment", "custom")
    if not isinstance(config["experiment"], str) or not config["experiment"].replace("_", "").isalnum():
        raise ValueError("experiment debe contener solo letras, números y guiones bajos.")
    config.setdefault("shaping", {"enabled": False})
    if args.no_shaping:
        config["shaping"]["enabled"] = False
    if not isinstance(config["shaping"].get("enabled", False), bool):
        raise ValueError("shaping.enabled debe ser true o false.")
    if args.steps is not None:
        config["total_steps"] = args.steps
    if args.seed is not None:
        config["seed"] = args.seed
    if args.device is not None:
        config["device"] = args.device

    for key in (
        "total_steps", "max_episode_steps", "learning_starts", "batch_size",
        "buffer_capacity", "eval_every", "loss_log_every", "torch_threads",
    ):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} debe ser un entero positivo.")
    if type(config["start_steps"]) is not int or config["start_steps"] < 0:
        raise ValueError("start_steps debe ser un entero no negativo.")
    if config["buffer_capacity"] < config["batch_size"]:
        raise ValueError("buffer_capacity debe ser al menos batch_size.")
    if config["learning_starts"] < config["batch_size"]:
        raise ValueError("learning_starts debe ser al menos batch_size.")
    if config["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device debe ser auto, cpu o cuda.")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch no detecta CUDA. Usa --device cpu para probar.")
    if config["exploration_noise"] < 0:
        raise ValueError("exploration_noise no puede ser negativo.")
    for key in ("validation_seeds", "test_seeds"):
        values = config[key]
        if not values or any(type(s) is not int or s < 0 for s in values):
            raise ValueError(f"{key} debe ser una lista de semillas no negativas.")
        if len(set(values)) != len(values):
            raise ValueError(f"{key} contiene semillas repetidas.")
    if set(config["validation_seeds"]) & set(config["test_seeds"]):
        raise ValueError("Las semillas de validación y test deben ser distintas.")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed debe ser un entero entre 0 y 2**32 - 1.")
    if config["seed"] in config["validation_seeds"] + config["test_seeds"]:
        raise ValueError("La semilla de entrenamiento debe ser distinta de las de evaluación.")
    return config


def open_csv(stack, path, columns):
    file = stack.enter_context(path.open("w", newline="", encoding="utf-8"))
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    file.flush()
    return file, writer


def main():
    config = read_config()
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["torch_threads"])
    # Fijar semillas ayuda a repetir resultados, pero no garantiza igualdad
    # bit a bit entre diferentes GPUs, versiones de librerías o plataformas.

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    reward_mode = "shaping" if config["shaping"].get("enabled", False) else "original"
    run_dir = ROOT / "results" / f"td3_review_{config['experiment']}_{reward_mode}_seed{seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    with ExitStack() as stack:
        train_env = make_env(config, training=True)
        stack.callback(train_env.close)
        eval_env = make_env(config)
        stack.callback(eval_env.close)
        state_dim = train_env.observation_space["observation"].shape[0]
        action_dim = train_env.action_space.shape[0]
        if not (np.allclose(train_env.action_space.low, -1)
                and np.allclose(train_env.action_space.high, 1)):
            raise ValueError("Este TD3 está preparado para acciones en [-1, 1].")
        agent = TD3(
            state_dim=state_dim, action_dim=action_dim, seed=seed,
            device=None if config["device"] == "auto" else config["device"],
            **config["td3"],
        )
        buffer = ReplayBuffer(capacity=config["buffer_capacity"], seed=seed)
        metadata = {
            "environment": "FrankaKitchen-v1", "task": "microwave",
            "training_reward": reward_mode, "evaluation_reward": "original_sparse",
            "shaping": config["shaping"], "state_dim": state_dim,
            "action_dim": action_dim, "device": str(agent.device),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "torch", "numpy", "gymnasium", "gymnasium-robotics", "mujoco", "PyYAML"
            )},
            "gpu": torch.cuda.get_device_name(agent.device)
            if agent.device.type == "cuda" else None,
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        train_file, train_writer = open_csv(stack, run_dir / "train.csv", [
            "seed", "episode", "training_step", "episode_steps", "return",
            "learning_return", "shaping_return", "min_distance_m", "max_opening_progress",
            "success", "terminated", "truncated", "complete", "training_seconds",
        ])
        eval_file, eval_writer = open_csv(stack, run_dir / "evaluation.csv", [
            "phase", "training_step", "episode", "seed", "return", "steps",
            "success", "terminated", "truncated", "min_distance_m", "max_opening_progress",
            "bilateral_contact_steps", "max_grip_placement",
        ])
        loss_file, loss_writer = open_csv(stack, run_dir / "losses.csv", [
            "training_step", "updates", "critic_loss", "actor_loss", "actor_loss_update",
        ])
        grip_columns = ["grip_center_distance_m", "left_pad_distance_m", "right_pad_distance_m",
                        "pad_separation_m", "grip_alignment", "handle_between_pads",
                        "grip_placement_score", "left_handle_contact", "right_handle_contact",
                        "bilateral_contact"]
        grasp_file, grasp_writer = open_csv(stack, run_dir / "grasp.csv", [
            "training_step", "episode", *grip_columns, "bilateral_contact_streak",
            "microwave_angle_rad", "opening_progress", "success",
        ])
        contact_streak = 0
        diag_file, diag_writer = open_csv(stack, run_dir / "diagnostics.csv", [
            "training_step", "q1_policy", "q2_policy", "q_gap",
            "action_limit_fraction", "buffer_size",
        ])
        last_actor_loss = None
        last_actor_loss_update = None
        best_key = None
        best_validation = None
        (run_dir / "checkpoints").mkdir()

        def save_validation_actor(step, stats):
            nonlocal best_key, best_validation
            # Guardamos cada política evaluada, aunque todas fallen la tarea.
            agent.save_actor(run_dir / "checkpoints" / f"actor_step_{step:09d}.pt")
            agent.save_actor(run_dir / "actor_latest.pt")
            key = selection_key(stats)
            if best_key is None or key > best_key:
                best_key = key
                agent.save_actor(run_dir / "actor_best.pt")
                best_validation = {
                    "training_step": step, "stats": stats,
                    "selection_order": ["success_rate", "mean_return",
                                        "mean_max_opening_progress", "-mean_min_distance_m"],
                    "note": "Progreso y distancia redondeados a 4 decimales antes de desempatar. "
                            "Los desempates geométricos no equivalen a resolver la tarea.",
                }
                (run_dir / "best_validation.json").write_text(
                    json.dumps(best_validation, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"Modelo seleccionado por validación: paso {step}", flush=True)

        print(f"Dispositivo: {agent.device} | Estado: {state_dim} | Acción: {action_dim}", flush=True)
        print(f"Resultados: {run_dir}", flush=True)
        print(f"Entrenamiento sin ventana; recompensa: {reward_mode}. Evaluación: original.", flush=True)
        if config["total_steps"] < config["learning_starts"]:
            print("AVISO: con este presupuesto no se llegará a actualizar las redes.", flush=True)

        def run_evaluation(step, phase, seeds):
            rows, stats = evaluate(agent, eval_env, seeds, step, phase)
            eval_writer.writerows(rows)
            eval_file.flush()
            print(
                f"[{phase}] Paso {step} | Retorno: {stats['mean_return']:.3f} "
                f"± {stats['std_return']:.3f} | Éxito: {100*stats['success_rate']:.1f}% | "
                f"Dist. mínima media: {100*stats['mean_min_distance_m']:.1f} cm | "
                f"Progreso máx. medio: {100*stats['mean_max_opening_progress']:.1f}% | "
                f"Episodios con contacto bilateral: {100*stats['bilateral_contact_episode_rate']:.1f}%",
                flush=True,
            )
            return stats

        start_time = time.perf_counter()
        training_seconds = 0.0
        step = 0
        episode = 1
        episode_steps = 0
        episode_return = 0.0
        learning_return = 0.0
        shaping_return = 0.0
        min_distance = max_opening = 0.0
        success = False
        terminated = truncated = False
        status = "completed"

        def record_training_episode(complete):
            train_writer.writerow({
                "seed": seed, "episode": episode, "training_step": step,
                "episode_steps": episode_steps, "return": episode_return,
                "learning_return": learning_return, "shaping_return": shaping_return,
                "min_distance_m": min_distance, "max_opening_progress": max_opening,
                "success": int(success), "terminated": int(terminated),
                "truncated": int(truncated), "complete": int(complete),
                "training_seconds": training_seconds,
            })
            train_file.flush()

        try:
            stats = run_evaluation(0, "validation", config["validation_seeds"])
            save_validation_actor(0, stats)
            observation, info = train_env.reset(seed=seed)
            min_distance = info["distance_to_handle_m"]
            max_opening = info["opening_progress"]
            train_env.action_space.seed(seed)
            state = get_state(observation)

            for step in range(1, config["total_steps"] + 1):
                step_start = time.perf_counter()
                # Primero recoger experiencias; después usar actor + ruido.
                if step <= config["start_steps"]:
                    action = train_env.action_space.sample()
                else:
                    action = agent.select_action(state, config["exploration_noise"])
                next_obs, reward, terminated, truncated, info = train_env.step(action)
                contact_streak = contact_streak + 1 if info["bilateral_contact"] else 0
                grasp_writer.writerow({
                    "training_step": step, "episode": episode,
                    **{k: info[k] for k in grip_columns},
                    "bilateral_contact_streak": contact_streak,
                    "microwave_angle_rad": info["microwave_angle_rad"],
                    "opening_progress": info["opening_progress"],
                    "success": int("microwave" in info["episode_task_completions"]),
                })
                if step % 100 == 0 or terminated or truncated:
                    grasp_file.flush()
                if terminated or truncated:
                    contact_streak = 0
                next_state = get_state(next_obs)
                buffer.push(state, action, reward, next_state, terminated, truncated)
                state = next_state
                episode_steps += 1
                episode_return += info["original_reward"]
                learning_return += float(reward)
                shaping_return += info["shaping_reward"]
                min_distance = min(min_distance, info["distance_to_handle_m"])
                max_opening = max(max_opening, info["opening_progress"])
                success = success or "microwave" in info["episode_task_completions"]

                if step >= config["learning_starts"]:
                    losses = agent.train(buffer, batch_size=config["batch_size"])
                    if losses is not None:
                        if not np.isfinite(losses["critic_loss"]) or (
                            losses["actor_loss"] is not None
                            and not np.isfinite(losses["actor_loss"])
                        ):
                            raise FloatingPointError("Las pérdidas contienen NaN o infinito.")
                        if losses["actor_loss"] is not None:
                            last_actor_loss = losses["actor_loss"]
                            last_actor_loss_update = losses["updates"]
                        if losses["updates"] == 1 or step % config["loss_log_every"] == 0:
                            # El actor se actualiza cada dos pasos. El muestreo
                            # del CSV no debe ocultar todas sus pérdidas.
                            loss_writer.writerow({
                                "training_step": step, **losses,
                                "actor_loss": last_actor_loss,
                                "actor_loss_update": last_actor_loss_update,
                            })
                            loss_file.flush()
                            with torch.no_grad():
                                probe = torch.as_tensor(state, dtype=torch.float32,
                                                        device=agent.device).unsqueeze(0)
                                policy_action = agent.actor(probe)
                                q1 = agent.critic_1(probe, policy_action).item()
                                q2 = agent.critic_2(probe, policy_action).item()
                                saturation = (policy_action.abs() >= 0.99).float().mean().item()
                            diag_writer.writerow({
                                "training_step": step, "q1_policy": q1, "q2_policy": q2,
                                "q_gap": abs(q1-q2), "action_limit_fraction": saturation,
                                "buffer_size": len(buffer),
                            })
                            diag_file.flush()

                training_seconds += time.perf_counter() - step_start
                if terminated or truncated:
                    record_training_episode(complete=True)
                    print(
                        f"Paso {step}/{config['total_steps']} | Episodio {episode} | "
                        f"Retorno original: {episode_return:.1f} | "
                        f"Retorno aprendizaje: {learning_return:.2f} | "
                        f"Éxito: {int(success)} | Dist. mín.: {100*min_distance:.1f} cm | "
                        f"Progreso máx.: {100*max_opening:.1f}% | "
                        f"Actualizaciones: {agent.total_updates}", flush=True,
                    )
                    episode += 1
                    episode_steps = 0
                    episode_return = 0.0
                    learning_return = 0.0
                    shaping_return = 0.0
                    success = False
                    if step < config["total_steps"]:
                        observation, info = train_env.reset()
                        min_distance = info["distance_to_handle_m"]
                        max_opening = info["opening_progress"]
                        state = get_state(observation)

                if step % config["eval_every"] == 0 or step == config["total_steps"]:
                    stats = run_evaluation(step, "validation", config["validation_seeds"])
                    save_validation_actor(step, stats)

            # Si se agota el presupuesto a mitad de episodio, registrarlo como
            # parcial. No inventamos una terminación o un truncamiento del entorno.
            if episode_steps:
                record_training_episode(complete=False)
                episode_steps = 0
            agent.save_actor(run_dir / "actor_final.pt")
            # El test queda reservado para después de escoger configuración.
            # Ejecutarlo explícitamente con ver_politica.py --split test --headless.
        except KeyboardInterrupt:
            status = "interrupted"
            if episode_steps:
                record_training_episode(complete=False)
            agent.save_actor(run_dir / "actor_interrupted.pt")
            print("Interrumpido: se han guardado los resultados y el actor.", flush=True)

        summary = {
            "status": status, "seed": seed, "training_steps": step,
            "training_reward": reward_mode, "evaluation_reward": "original_sparse",
            "gradient_updates": agent.total_updates,
            "training_seconds_excluding_evaluation": training_seconds,
            "wall_seconds": time.perf_counter() - start_time,
            "best_validation": best_validation,
            "test_performed": False,
            "note": "Los archivos .pt contienen solo el actor para evaluación; "
                    "no son checkpoints completos para reanudar entrenamiento.",
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Fin. Resultados y actor guardados en: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
