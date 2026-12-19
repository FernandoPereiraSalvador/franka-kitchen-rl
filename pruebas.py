import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import yaml
import plotly.graph_objects as go
from plotly.subplots import make_subplots

__source__ = "https://github.com/4rtur1t0/Intro2AI/tree/main/practice_qlearning_2/qlearning_2_partB"

root = Path(__file__).resolve().parent
out = root / "results" / "comparacion_luz"
dirs = {"td3": root, "sac": root / "sac"}
seeds = (43, 44, 45)
grid = {"gamma": [0.95, 0.97, 0.98, 0.99, 0.995], "exploration_noise": [0.05, 0.075, 0.10, 0.15, 0.20]}
colors = {"td3": "#006f73", "sac": "#bc501e"}


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def config(algo, seed, param=None, value=None):
    p = dirs[algo] / "configs" / f"{algo}_light.yaml"
    c = yaml.safe_load(p.read_text())
    c.update(seed=seed, total_steps=100000)
    if c["task"] != "light switch" or c["max_episode_steps"] != 300 or c["eval_every"] != 10000:
        raise ValueError(f"Revisa {p}")
    if param:
        d = c["td3"] if param == "gamma" else c
        if d[param] != value:
            d[param] = value
            c["experiment"] = f"luz_{param}_{value}".replace(".", "_")
    return c


def run(algo, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "td3"), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, *args], cwd=dirs[algo], env=env, check=True)


def find(algo, c):
    folder = dirs[algo] / "results" / "light_switch"
    for p in sorted(folder.glob(f"{algo}_*seed{c['seed']}_*"), reverse=True):
        if not all(
            (p / f).is_file()
            for f in ("config.yaml", "summary.json", "actor_best.pt", "train.csv", "evaluation.csv")
        ):
            continue
        saved = yaml.safe_load((p / "config.yaml").read_text())
        stats = json.loads((p / "summary.json").read_text())
        if (
            all(saved.get(k) == v for k, v in c.items())
            and stats.get("status") == "completed"
            and stats["training_steps"] == c["total_steps"]
        ):
            return p


def get(algo, c):
    p = find(algo, c)
    if p:
        print("Reutilizando", p, flush=True)
        return p
    f = out / f"{algo}_{c['experiment']}_{c['seed']}.yaml"
    f.write_text(yaml.safe_dump(c, sort_keys=False))
    run(algo, ["train.py", "--config", str(f), "--seed", str(c["seed"])])
    p = find(algo, c)
    if not p:
        raise RuntimeError(f"Revisa la configuración guardada en {dirs[algo]}/results/light_switch")
    return p


def baseline(c, split):
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    rows = []
    with gym.make(
        "FrankaKitchen-v1",
        tasks_to_complete=[c["task"]],
        max_episode_steps=300,
        remove_task_when_completed=True,
        terminate_on_tasks_completed=True,
    ) as env:
        for seed in c[split + "_seeds"]:
            env.reset(seed=seed)
            env.action_space.seed(seed)
            total = 0.0
            for step in range(1, 301):
                _, r, done, cut, info = env.step(env.action_space.sample())
                total += float(r)
                if done or cut:
                    break
            rows.append(
                {
                    "seed": seed,
                    "return": total,
                    "success": int(c["task"] in info["episode_task_completions"]),
                    "steps": step,
                }
            )
    write("azar_" + split + ".csv", rows)
    return rows


def test(algo, p):
    def reports():
        return set((p / "evaluaciones").glob("test_actor_best_*/episodes.csv"))

    prev = reports()
    if not prev:
        run(
            algo,
            ["ver_politica.py"]
            + (["--algo", "sac"] if algo == "sac" else [])
            + ["--run", str(p), "--checkpoint", "actor_best.pt", "--split", "test", "--headless"],
        )
    return read(sorted(reports())[-1])


def validation(p, cfg):
    rows = [r for r in read(p / "evaluation.csv") if r["phase"] == "validation"]
    scores = {}
    for step in range(0, cfg["total_steps"] + 1, cfg["eval_every"]):
        block = [r for r in rows if int(r["training_step"]) == step]
        if sorted(int(r["seed"]) for r in block) != sorted(cfg["validation_seeds"]):
            raise ValueError(f"Validación incompleta en {p.name}, paso {step}")
        scores[step] = float(np.mean([float(r["return"]) for r in block]))
    return scores


def save_results(results, params):
    rewards = [float(r["return"]) for r in results]
    if sorted(int(r["seed"]) for r in results) != sorted(params["test_seeds"]):
        raise ValueError("Semillas de test distintas")
    data = dict(
        params=params,
        rewards=rewards,
        mean_reward=float(np.mean(rewards)),
        std_reward=float(np.std(rewards, ddof=1)),
        success=100 * float(np.mean([float(r["success"]) for r in results])),
        steps=float(np.mean([int(r["steps"]) for r in results])),
    )
    folder = out / "test"
    folder.mkdir(exist_ok=True)
    file = folder / (params["run"] + ".json")
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def build_results_table(fig, headers, rows):
    fig.add_trace(
        go.Table(
            header=dict(
                values=[f"<b>{h}</b>" for h in headers], fill_color="paleturquoise", align="left", height=32
            ),
            cells=dict(values=list(zip(*rows)), fill_color="lavender", align="left", height=26),
        ),
        row=1,
        col=1,
    )


def build_results_graph(fig, x, rewards, name, color, row, markers=False):
    mean = np.mean(rewards, axis=0)
    if len(rewards) > 1:
        std = np.std(rewards, axis=0, ddof=1)
        rgb = tuple(bytes.fromhex(color[1:]))
        for sign in (-1, 1):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=mean + sign * std,
                    mode="lines",
                    line=dict(width=0),
                    legendgroup=name,
                    showlegend=False,
                    hoverinfo="skip",
                    fill="tonexty" if sign == 1 else None,
                    fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.15)",
                ),
                row=row,
                col=1,
            )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=mean,
            mode="lines+markers" if markers else "lines",
            name=name,
            legendgroup=name,
            showlegend=row == 2,
            line=dict(color=color, width=2),
            hovertemplate="Paso %{x:,}<br>Retorno %{y:.3f}<extra>%{fullData.name}</extra>",
        ),
        row=row,
        col=1,
    )


def build_results_html(results, graphs, random_rewards, n):
    fig = make_subplots(
        rows=3,
        cols=1,
        row_heights=[0.26, 0.37, 0.37],
        vertical_spacing=0.09,
        specs=[[{"type": "table"}], [{"type": "scatter"}], [{"type": "scatter"}]],
        subplot_titles=[
            "Test del actor seleccionado",
            "Entrenamiento · media móvil de 50 episodios",
            f"Validación · {len(random_rewards)} episodios por modelo",
        ],
    )
    headers = [
        "Método",
        "Semilla",
        "Paso elegido",
        "Retorno ± DT",
        "Éxito",
        "Pasos/episodio",
        "Minutos",
        "Primer ≥ 80 %",
    ]
    rows = [
        [
            r["metodo"],
            r["semilla"],
            r["paso_elegido"],
            f"{r['retorno']:.3f} ± {r['desv_episodios']:.3f}",
            f"{r['exito_pct']:.1f} %",
            f"{r['pasos_por_episodio']:.1f}",
            f"{r['segundos_entrenamiento'] / 60:.1f}",
            r["primer_80_pct"],
        ]
        for r in results
    ]
    build_results_table(fig, headers, rows)
    for algo, (steps, curves, checks, scores) in graphs.items():
        name = f"{algo.upper()} (n={n})"
        build_results_graph(fig, steps, curves, name, colors[algo], 2)
        build_results_graph(fig, checks, scores, name, colors[algo], 3, True)
    avg = np.mean([r["return"] for r in random_rewards])
    for row in (2, 3):
        fig.add_trace(
            go.Scatter(
                x=[0, 100000],
                y=[avg, avg],
                mode="lines",
                name=f"Azar ({len(random_rewards)} episodios)",
                legendgroup="azar",
                showlegend=row == 2,
                line=dict(color="#333333", dash="dash"),
            ),
            row=row,
            col=1,
        )
        fig.update_xaxes(title_text="Pasos de entrenamiento", row=row, col=1)
        fig.update_yaxes(title_text="Retorno original medio", row=row, col=1)
    filename = "curvas.html" if n > 1 else "curvas_43.html"
    export(fig, filename, "Franka Kitchen · Interruptor · TD3 y SAC")


def export(fig, filename, title):
    fig.update_layout(
        title=title,
        height=1260,
        font=dict(size=14),
        legend=dict(orientation="h", y=1.07, x=1, xanchor="right"),
        margin=dict(t=130, l=80, r=50, b=70),
    )
    fig.write_html(
        str(out / filename),
        include_plotlyjs=True,
        config=dict(
            displaylogo=False,
            responsive=True,
            toImageButtonOptions=dict(format="svg", filename=Path(filename).stem),
        ),
    )
    print(out / filename)


def sweep():
    data = []
    labels = {"gamma": "Factor de descuento γ", "exploration_noise": "Ruido de exploración σ"}
    fig = make_subplots(
        rows=3,
        cols=1,
        row_heights=[0.34, 0.33, 0.33],
        vertical_spacing=0.09,
        specs=[[{"type": "table"}], [{"type": "scatter"}], [{"type": "scatter"}]],
        subplot_titles=["Validación de TD3", *labels.values()],
    )
    for row, (key, values) in enumerate(grid.items(), 2):
        for value in values:
            cfg = config("td3", 43, key, value)
            p = get("td3", cfg)
            scores = validation(p, cfg)
            data.append(
                dict(
                    parametro=key,
                    valor=value,
                    retorno_final=scores[100000],
                    media_ultimas_tres=np.mean(list(scores.values())[-3:]),
                    ejecucion=p.name,
                )
            )
            write("barrido.csv", data)
        fig.add_trace(
            go.Scatter(
                x=values,
                y=[r["retorno_final"] for r in data if r["parametro"] == key],
                mode="lines+markers",
                name=labels[key],
                showlegend=False,
                hovertemplate="Valor %{x}<br>Retorno %{y:.3f}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.update_xaxes(title_text=labels[key], tickvals=values, row=row, col=1)
        fig.update_yaxes(title_text="Retorno medio final", range=[-0.06, 1.06], row=row, col=1)
    build_results_table(
        fig,
        ["Parámetro", "Valor", "Retorno a 100 000 pasos", "Media de los 3 últimos controles"],
        [
            [
                labels[r["parametro"]],
                r["valor"],
                f"{r['retorno_final']:.3f}",
                f"{r['media_ultimas_tres']:.3f}",
            ]
            for r in data
        ],
    )
    export(fig, "barrido.html", "Franka Kitchen · Interruptor · Barrido de TD3 · Semilla 43")


def training_curve(p, steps):
    rows = [r for r in read(p / "train.csv") if r.get("complete", "1").lower() not in ("0", "false", "0.0")]
    x = np.array([int(r["training_step"]) for r in rows])
    rewards = np.array([float(r["return"]) for r in rows])
    if not len(x) or x[0] > steps[0] or np.any(np.diff(x) <= 0):
        raise ValueError(f"Revisa {p}/train.csv")
    window = np.ones(50)
    totals = np.convolve(rewards, window, mode="full")[: len(x)]
    mean = totals / np.minimum(np.arange(1, len(x) + 1), 50)
    return mean[np.searchsorted(x, steps, side="right") - 1]


def compare(ss):
    c = config("td3", 43)
    rand = baseline(c, "validation")
    results = []
    graphs = {}
    steps = np.arange(300, 100001, 100)

    def add(a, seed, rows, cfg, step="", time=0, threshold="", folder="azar"):
        data = save_results(rows, dict(cfg, run=folder, model_step=step))
        results.append(
            dict(
                metodo=a,
                semilla=seed,
                paso_elegido=step,
                retorno=data["mean_reward"],
                desv_episodios=data["std_reward"],
                exito_pct=data["success"],
                pasos_por_episodio=data["steps"],
                segundos_entrenamiento=time,
                primer_80_pct=threshold,
                ejecucion=folder,
            )
        )

    base = {k: c[k] for k in ("task", "max_episode_steps", "test_seeds")}
    add("Azar", "", baseline(c, "test"), base)
    for algo in dirs:
        curves, scores = [], []
        for seed in ss:
            cfg = config(algo, seed)
            for k in ("validation_seeds", "test_seeds", "shaping"):
                if c[k] != cfg[k]:
                    raise ValueError("Diferencia entre algoritmos en " + k)
            p = get(algo, cfg)
            h = json.loads((p / "summary.json").read_text())
            v = validation(p, cfg)
            scores.append(list(v.values()))
            curves.append(training_curve(p, steps))
            add(
                algo.upper(),
                seed,
                test(algo, p),
                cfg,
                h["best_validation"]["training_step"],
                h["training_seconds_excluding_evaluation"],
                next((k for k, y in v.items() if y >= 0.8), "sin alcanzar"),
                p.name,
            )
        graphs[algo] = (steps, curves, list(v), scores)
    build_results_html(results, graphs, rand, len(ss))
    suffix = "_43" if len(ss) == 1 else ""
    write("test_por_semilla" + suffix + ".csv", results)
    summary = []
    for a in ("Azar", "TD3", "SAC"):
        rows = [r for r in results if r["metodo"] == a]
        d = dict(metodo=a, n_entrenamientos=0 if a == "Azar" else len(rows))
        for key in ("retorno", "exito_pct", "pasos_por_episodio", "segundos_entrenamiento"):
            vals = [r[key] for r in rows]
            d[key] = np.mean(vals)
            d[key + "_dt_entre_semillas"] = np.std(vals, ddof=1) if len(vals) > 1 else ""
        summary.append(d)
    write("resumen" + suffix + ".csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modo", choices=["rapido", "barrido", "semillas", "todo", "plan"])
    mode = parser.parse_args().modo
    out.mkdir(exist_ok=True, parents=True)
    if mode == "plan":
        for a in dirs:
            for s in seeds:
                print(a, s, find(a, config(a, s)) or "pendiente")
        extra = [config("td3", 43, k, v) for k, values in grid.items() for v in values]
        print(
            "Variantes adicionales pendientes:",
            len(
                {
                    c["experiment"]
                    for c in extra
                    if c["experiment"] != config("td3", 43)["experiment"] and not find("td3", c)
                }
            ),
        )
    if mode in ("rapido", "todo"):
        compare([43])
    if mode in ("barrido", "todo"):
        sweep()
    if mode in ("semillas", "todo"):
        compare(seeds)
    print(out)
