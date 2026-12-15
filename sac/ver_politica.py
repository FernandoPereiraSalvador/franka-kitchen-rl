"""Ver y evaluar un actor guardado, sin ruido ni actualizaciones.

python3 ver_politica.py --algo sac --run latest
python3 ver_politica.py --run results/CARPETA --checkpoint actor_final.pt
python3 ver_politica.py --run results/CARPETA --headless --split test
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from train import ROOT, algorithm, evaluate, make_agent, make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=["td3", "sac"], help="Para latest se usa TD3 por defecto.")
    parser.add_argument("--run", default="latest", help="Carpeta de resultados o latest.")
    parser.add_argument("--checkpoint", default="actor_best.pt",
                        help="Nombre relativo a la carpeta de resultados.")
    parser.add_argument("--headless", action="store_true", help="Evaluar sin ventana.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.run == "latest":
        candidates = [p for p in (ROOT / "results").glob(f"{args.algo or 'td3'}_review_*")
                      if (p / "config.yaml").is_file() and (p / args.checkpoint).is_file()]
        if not candidates:
            parser.error("No hay modelos nuevos. Para uno antiguo, indica --run results/CARPETA "
                         "--checkpoint actor_final.pt (o actor_latest.pt).")
        run_dir = max(candidates, key=lambda p: p.name.rsplit("_", 3)[-3:])
    else:
        run_dir = Path(args.run).expanduser().resolve()
    checkpoint = run_dir / args.checkpoint
    if not checkpoint.is_file():
        parser.error(f"No existe {checkpoint}. Indica el nombre de un actor guardado.")
    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        parser.error(f"No existe {config_path}; usa la carpeta de resultados del entrenamiento.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    name = algorithm(config)
    if args.algo and args.algo != name:
        parser.error(f"La carpeta corresponde a {name.upper()}.")
    seeds = config[f"{args.split}_seeds"]
    if set(config["validation_seeds"]) & set(config["test_seeds"]):
        parser.error("Las semillas de validación y test se solapan.")
    torch.set_num_threads(config.get("torch_threads", 1))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA no disponible. Usa --device cpu.")

    print(f"Modelo {name.upper()}: {checkpoint}", flush=True)
    print(f"Evaluación: {args.split} | Episodios: {len(seeds)} | Sin ruido", flush=True)
    env = make_env(config, render_mode=None if args.headless else "human")
    try:
        agent = make_agent(config, env, args.device)
        agent.load_actor(checkpoint)
        agent.actor.eval()
        # -1 significa que el paso de este archivo no se ha determinado.
        training_step = -1
        if checkpoint.name.startswith("actor_step_"):
            training_step = int(checkpoint.stem.removeprefix("actor_step_"))
        elif checkpoint.name == "actor_best.pt" and (run_dir / "best_validation.json").exists():
            training_step = json.loads((run_dir / "best_validation.json").read_text())["training_step"]
        elif checkpoint.name in ("actor_final.pt", "actor_interrupted.pt") and (run_dir / "summary.json").exists():
            training_step = json.loads((run_dir / "summary.json").read_text())["training_steps"]
        rows, stats = evaluate(agent, env, seeds, training_step, args.split)
    finally:
        env.close()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = run_dir / "evaluaciones" / f"{args.split}_{checkpoint.stem}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "algorithm": name, "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "split": args.split, "seeds": seeds, "stats": stats,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Éxito: {100*stats['success_rate']:.1f}% | "
          f"Retorno: {stats['mean_return']:.3f} ± {stats['std_return']:.3f} | "
          f"Distancia mínima media: {100*stats['mean_min_distance_m']:.1f} cm | "
          f"Progreso máximo medio: {100*stats['mean_max_opening_progress']:.1f}%")
    print(f"Resultados de evaluación: {output}")


if __name__ == "__main__":
    main()
