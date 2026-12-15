"""Gráficas de FrankaKitchen basadas en plot_results_html.py de Arturo Gil.
https://github.com/4rtur1t0/Intro2AI/blob/main/practice_qlearning_2/qlearning_2_partB/plot_results_html.py

python3 plot_results_html.py --algo sac
python3 plot_results_html.py --algo both --seeds 43 44 45 --steps 500000
python3 plot_results_html.py --runs results/CARPETA
"""

import argparse
import csv
import glob
import json
from datetime import datetime
from pathlib import Path
import webbrowser

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml

ROOT = Path(__file__).resolve().parent
COLORS = ['#1976D2', '#D84315', '#388E3C', '#7B1FA2', '#00796B', '#C2185B']
SOURCE = 'https://github.com/4rtur1t0/Intro2AI/blob/main/practice_qlearning_2/qlearning_2_partB/plot_results_html.py'


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def mean(values):
    return float(np.mean(values))


def std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def signature(config):
    # No combinar silenciosamente recompensas, presupuestos o parámetros distintos.
    return json.dumps({k: v for k, v in config.items() if k not in ('seed', 'experiment')},
                      sort_keys=True)


def load_run(path):
    path = path.resolve()
    config = yaml.safe_load((path / 'config.yaml').read_text(encoding='utf-8'))
    train = read_csv(path / 'train.csv')
    evaluations = read_csv(path / 'evaluation.csv')
    # Una última fila incompleta mientras el entrenamiento escribe se ignora.
    def valid(row, keys):
        try:
            return all(np.isfinite(float(row[k])) for k in keys)
        except (TypeError, ValueError, KeyError):
            return False
    train = [r for r in train if valid(r, ['training_step', 'episode', 'return'])
             and r.get('complete', '1') == '1']
    evaluations = [r for r in evaluations if r.get('phase') == 'validation'
                   and valid(r, ['training_step', 'seed', 'return', 'success',
                                 'min_distance_m', 'max_opening_progress'])]
    grouped = {}
    for r in evaluations:
        step = int(r['training_step'])
        grouped.setdefault(step, []).append(r)
    expected_seeds = set(config['validation_seeds'])
    validation = {}
    for step, rows in sorted(grouped.items()):
        if len(rows) != len(expected_seeds) or {int(r['seed']) for r in rows} != expected_seeds:
            print(f'AVISO: evaluación incompleta/duplicada en {path.name}, paso {step}; omitida.')
            continue
        validation[step] = {
            'return': mean([float(r['return']) for r in rows]),
            'return_episode_std': std([float(r['return']) for r in rows]),
            'success': 100*mean([float(r['success']) for r in rows]),
            'opening': mean([float(r['max_opening_progress']) for r in rows]),
            'distance': mean([float(r['min_distance_m']) for r in rows]),
        }
    if not validation:
        raise ValueError(f'{path}: no hay evaluaciones completas de validación.')
    # Misma regla del entrenador corregido; no interviene el test.
    best = max(validation, key=lambda step: (
        validation[step]['success'], validation[step]['return'],
        round(validation[step]['opening'], 4), -round(validation[step]['distance'], 4)))
    summary_path = path / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    last_step = max([max(validation)] + [int(r['training_step']) for r in train]
                    + [int(summary.get('training_steps', 0))])
    seconds = summary.get('training_seconds_excluding_evaluation')
    if seconds is None and train:
        seconds = float(train[-1].get('training_seconds') or 0)
    return dict(path=path, config=config, seed=int(config['seed']), train=train,
                validation=validation, best=best, last_step=last_step,
                seconds=seconds, status=summary.get('status', 'sin_resumen'))


def choose_runs(args, algo):
    if args.runs:
        paths = []
        for pattern in args.runs:
            matches = glob.glob(pattern)
            if not matches:
                raise ValueError(f'No existe la ruta: {pattern}')
            paths.extend(Path(p) for p in matches)
        paths = sorted(set(p.resolve() for p in paths))
        runs = [load_run(p) for p in paths]
        if algo and any(r['config'].get('algorithm', 'td3') != algo for r in runs):
            raise ValueError('Cada carpeta debe corresponder al algoritmo indicado.')
    else:
        # Solo carpetas directas con resultados completos; no subcarpetas de test.
        paths = [p for p in args.results.iterdir() if p.is_dir()
                 and all((p / f).is_file() for f in ('config.yaml', 'train.csv', 'evaluation.csv'))]
        if not paths:
            raise ValueError('No se encuentran carpetas con config.yaml, train.csv y evaluation.csv.')
        candidates = []
        for p in paths:
            c = yaml.safe_load((p / 'config.yaml').read_text())
            if c.get('algorithm', 'td3') != (algo or 'td3'):
                continue
            if args.steps is not None and c.get('total_steps') != args.steps:
                continue
            if args.seeds and c.get('seed') not in args.seeds:
                continue
            candidates.append((p, c))
        if not candidates:
            raise ValueError('No hay ejecuciones que coincidan con las semillas y presupuesto solicitados.')
        # Los nombres de nuestras ejecuciones terminan en fecha_hora_microsegundos.
        candidates.sort(key=lambda pc: pc[0].name.rsplit('_', 3)[-3:])
        reference = signature(candidates[-1][1])
        seeds = args.seeds or [candidates[-1][1]['seed']]
        runs = []
        for seed in seeds:
            matches = [p for p, c in candidates if c['seed'] == seed and signature(c) == reference]
            if not matches:
                raise ValueError(f'Falta la semilla {seed} con la misma configuración que la más reciente.')
            if len(matches) > 1:
                print(f'AVISO: varias ejecuciones para semilla {seed}; se usa la última, no la mejor.')
            runs.append(load_run(matches[-1]))
    if len({r['seed'] for r in runs}) != len(runs):
        raise ValueError('Hay semillas de entrenamiento repetidas. Selecciona una ejecución por semilla.')
    if len({signature(r['config']) for r in runs}) != 1:
        raise ValueError('Las configuraciones difieren: no se pueden tratar como repeticiones por semilla.')
    return sorted(runs, key=lambda r: r['seed'])


def build_results_table(fig, runs):
    # Tabla de hiperparámetros y resultados de cada ejecución.
    headers = ['Método', 'Semilla', 'Pasos observados / previstos', 'Gamma', 'Actor LR',
               'Buffer', 'Mejor paso (val.)', 'Éxito mejor val. (%)',
               'Éxito última val. (%)', 'Tiempo entreno (min)', 'Estado']
    rows = []
    for run in runs:
        c = run['config']; v = run['validation']
        algo = c.get('algorithm', 'td3')
        rows.append([algo.upper(), run['seed'], f"{run['last_step']} / {c['total_steps']}",
                     c[algo]['gamma'], c[algo]['actor_lr'], c['buffer_capacity'],
                     run['best'], round(v[run['best']]['success'], 1),
                     round(v[max(v)]['success'], 1),
                     round(run['seconds']/60, 2) if run['seconds'] is not None else 'ND',
                     run['status']])
    fig.add_trace(go.Table(
        header=dict(values=[f'<b>{h}</b>' for h in headers], fill_color='paleturquoise', align='left'),
        cells=dict(values=list(zip(*rows)), fill_color='lavender', align='left')),
        row=1, col=1)
    return headers, rows


def moving_average(values, window):
    # Media móvil real, equivalente a np.convolve usada en lunar_lander_train.py.
    window = min(window, len(values))
    if window == 0:
        return np.array([]), 0
    return np.convolve(values, np.ones(window)/window, mode='valid'), window


def aggregate_validation(runs):
    # Intersección exacta: no prolongar curvas cortas ni cambiar n al final.
    common = sorted(set.intersection(*(set(r['validation']) for r in runs)))
    rows = []
    for step in common:
        returns = [r['validation'][step]['return'] for r in runs]
        successes = [r['validation'][step]['success'] for r in runs]
        rows.append(dict(training_step=step, n_seeds=len(runs),
                         mean_return=mean(returns), std_return=std(returns),
                         mean_success=mean(successes), std_success=std(successes)))
    return rows


def build_results_graph(fig, runs, window, comparison):
    method = runs[0]['config'].get('algorithm', 'td3').upper()
    base = '#D84315' if method == 'SAC' else '#1976D2'
    band = 'rgba(216,67,21,0.15)' if method == 'SAC' else 'rgba(25,118,210,0.15)'
    for i, run in enumerate(runs):
        color = base if comparison else COLORS[i % len(COLORS)]
        name = f"{method} · semilla {run['seed']}"
        train = sorted(run['train'], key=lambda r: int(r['training_step']))
        returns = [float(r['return']) for r in train]
        averaged, used_window = moving_average(returns, window)
        steps = [int(r['training_step']) for r in train]
        if len(averaged):
            fig.add_trace(go.Scatter(x=steps[used_window-1:], y=averaged.tolist(),
                                    mode='lines', name=f'{name} · media {used_window} episodios', showlegend=False,
                                    line=dict(color=color), legendgroup=name), row=2, col=1)
        v = run['validation']; x = sorted(v)
        for row, key in [(3, 'return'), (4, 'success')]:
            fig.add_trace(go.Scatter(x=x, y=[v[t][key] for t in x], mode='lines+markers',
                                    name=name, legendgroup=name, showlegend=(row == 3),
                                    line=dict(color=color, width=1.5)), row=row, col=1)
        # El punto seleccionado está en la curva real, no en una envolvente de máximos.
        fig.add_trace(go.Scatter(x=[run['best']], y=[v[run['best']]['success']],
                                mode='markers', marker=dict(color=color, size=13, symbol='star'),
                                name=f'{name} · seleccionado por val.', showlegend=False, legendgroup=name), row=4, col=1)
    aggregate = aggregate_validation(runs)
    if len(runs) > 1 and aggregate:
        for row, key in [(3, 'return'), (4, 'success')]:
            x = [r['training_step'] for r in aggregate]
            m = np.array([r[f'mean_{key}'] for r in aggregate])
            sd = np.array([r[f'std_{key}'] for r in aggregate])
            fig.add_trace(go.Scatter(x=x, y=(m-sd).tolist(), mode='lines',
                                    line=dict(width=0), showlegend=False, hoverinfo='skip'), row=row, col=1)
            fig.add_trace(go.Scatter(x=x, y=(m+sd).tolist(), mode='lines',
                                    line=dict(width=0), fill='tonexty', fillcolor=band,
                                    name=f'{method} ±1 desv. típica', showlegend=(row == 3)), row=row, col=1)
            fig.add_trace(go.Scatter(x=x, y=m.tolist(), mode='lines', line=dict(color=base if comparison else 'black', width=3),
                                    name=f'{method} · media de {len(runs)} semillas', showlegend=(row == 3)), row=row, col=1)
    for row in (2, 3, 4):
        fig.update_xaxes(title_text='Pasos de interacción con el entorno', row=row, col=1)
    fig.update_yaxes(title_text='Retorno original · media móvil', row=2, col=1)
    fig.update_yaxes(title_text='Retorno original · validación', row=3, col=1)
    fig.update_yaxes(title_text='Éxito en validación (%)', row=4, col=1)
    return aggregate


def write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def build_results_html():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algo', choices=['td3', 'sac', 'both'], help='Por defecto TD3 o el método de --runs.')
    parser.add_argument('--baseline', action='store_true', help='Añadir la media de random_validation.csv.')
    parser.add_argument('--runs', nargs='+', help='Carpetas concretas; se admiten patrones entre comillas.')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--seeds', nargs='+', type=int, help='Semillas de entrenamiento, no de evaluación.')
    parser.add_argument('--steps', type=int, help='Filtra por total_steps del YAML guardado; no recorta curvas.')
    parser.add_argument('--window', type=int, default=50)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    if args.window < 1:
        parser.error('--window debe ser positivo.')
    if args.runs and (args.seeds or args.steps is not None):
        parser.error('Usa --runs o bien --seeds/--steps, no ambos.')
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error('Las semillas deben ser distintas.')
    try:
        if args.algo == 'both':
            if args.runs:
                parser.error('Para comparar usa --seeds y --steps.')
            groups = [choose_runs(args, method) for method in ('td3', 'sac')]
            a, b = groups
            if [r['seed'] for r in a] != [r['seed'] for r in b]:
                parser.error('Indica las mismas semillas para ambos métodos con --seeds.')
            for key in ('total_steps', 'max_episode_steps', 'validation_seeds', 'shaping'):
                if a[0]['config'][key] != b[0]['config'][key]:
                    parser.error(f'La comparación requiere el mismo valor de {key}.')
        else:
            groups = [choose_runs(args, args.algo)]
        runs = [run for group in groups for run in group]
        algo = 'td3_sac' if len(groups) == 2 else runs[0]['config'].get('algorithm', 'td3')
        if args.baseline:
            baseline = read_csv(args.results / 'random_validation.csv')
            if sorted(int(r['seed']) for r in baseline) != sorted(runs[0]['config']['validation_seeds']):
                parser.error('Las semillas de la referencia aleatoria no coinciden con la validación.')
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    for run in runs:
        print(run['path'])
        if run['last_step'] < run['config']['total_steps']:
            print('  AVISO: ejecución sin agotar presupuesto; se muestra toda la información disponible.')
    fig = make_subplots(rows=4, cols=1, vertical_spacing=0.07,
                        row_heights=[0.16, 0.28, 0.28, 0.28],
                        specs=[[{'type': 'table'}], [{'type': 'scatter'}],
                               [{'type': 'scatter'}], [{'type': 'scatter'}]],
                        subplot_titles=['Configuración y resultados de validación',
                                        'Entrenamiento: recompensa original',
                                        'Validación sin ruido: retorno', 'Validación sin ruido: éxito'])
    headers, table_rows = build_results_table(fig, runs)
    aggregate = []
    for group in groups:
        method = group[0]['config'].get('algorithm', 'td3')
        rows = build_results_graph(fig, group, args.window, len(groups) > 1)
        aggregate.extend(dict(algorithm=method, **row) for row in rows)
    if args.baseline:
        end = min(max(run['validation']) for run in runs)
        for row, key, factor in [(3, 'return', 1), (4, 'success', 100)]:
            value = factor * mean([float(r[key]) for r in baseline])
            fig.add_trace(go.Scatter(x=[0, end], y=[value, value], mode='lines',
                                    name=f'Aleatorio · {len(baseline)} episodios', legendgroup='baseline',
                                    line=dict(color='gray', dash='dash'), showlegend=row == 3), row=row, col=1)
    seeds = ', '.join(str(r['seed']) for r in groups[0])
    title = algo.upper().replace('_', ' y ')
    fig.update_layout(title=f'{title} · FrankaKitchen · Semillas de entrenamiento: {seeds}',
                      height=max(1500, 1100 + 160 * len(runs)), template='plotly_white', font=dict(size=13),
                      margin=dict(t=110, b=70), legend=dict(orientation='h', y=-0.07))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = args.results / 'graficas' / f'{algo}_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    html_path = output / f'{algo}_resultados.html'
    document = fig.to_html(full_html=True, include_plotlyjs=True,
                           config={'responsive': True, 'toImageButtonOptions':
                                   {'format': 'svg', 'filename': f'{algo}_resultados', 'scale': 1}})
    html_path.write_text(document, encoding='utf-8')
    # Tabla y agregados exportables, sin tocar los CSV originales.
    write_csv(output/'tabla_validacion.csv', [dict(zip(headers, row)) for row in table_rows], headers)
    write_csv(output/'curvas_validacion.csv', aggregate,
              ['algorithm', 'training_step', 'n_seeds', 'mean_return', 'std_return', 'mean_success', 'std_success'])
    manifest = {'source': SOURCE, 'baseline': baseline if args.baseline else None, 'window_episodes': args.window,
                'runs': [{'path': str(r['path']), 'config': r['config'],
                          'last_step': r['last_step'], 'status': r['status']} for r in runs],
                'aggregation': 'exact intersection; sample std across training seeds; no test data'}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'HTML: {html_path.resolve()}')
    print('La cámara del gráfico permite descargarlo como SVG.')
    if not args.no_open:
        webbrowser.open(html_path.resolve().as_uri())


if __name__ == '__main__':
    build_results_html()
