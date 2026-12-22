"""Regenera métricas, media ± s muestral y diferencias emparejadas desde CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from protocol import classification_metrics, read_predictions, sha256, write_json


def summarize(protocol, runs, output, allow_partial=False):
    cfg = json.loads(protocol.read_text(encoding='utf-8'))
    rows, missing, reference_code = [], [], None
    for model in cfg['final_models']:
        for seed in cfg['seeds']:
            directory = runs / model / f'seed_{seed}'
            if not (directory / 'metrics.json').exists():
                missing.append(f'{model}/seed_{seed}')
                continue
            run = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
            stored = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
            if run['seed'] != seed or run['model'] != model or run['protocol_sha256'] != sha256(protocol):
                raise ValueError(f'Protocolo/modelo/semilla incorrecto: {directory}')
            if reference_code is None:
                reference_code = run['source_sha256']
            if reference_code != run['source_sha256']:
                raise ValueError('Las corridas no utilizaron el mismo código')
            partition = cfg['partitions'][str(seed)]
            split_path = protocol.parent / partition['file']
            if sha256(split_path) != partition['sha256'] or sha256(directory / 'split.csv') != partition['sha256']:
                raise ValueError('Partición alterada')
            split = pd.read_csv(split_path)
            test = read_predictions(directory / 'test_predictions.csv', split[split.part.eq('test')])
            if sha256(directory / 'test_predictions.csv') != stored['test_predictions_sha256']:
                raise ValueError('Predicciones modificadas tras finalizar la corrida')
            metrics = classification_metrics(test.y_true, test.y_pred)
            for key, value in metrics.items():
                if not np.isclose(value, stored['test'][key], atol=1e-12, rtol=0):
                    raise ValueError(f'Métrica {key} no coincide con predicciones: {directory}')
            rows.append(dict(model=model, seed=seed, n_test=len(test), **metrics))
    if missing and not allow_partial:
        raise ValueError(f'Faltan {len(missing)} corridas; no se publica tabla final. Use --allow-partial para diagnóstico.\n' + '\n'.join(missing))
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'per_seed.csv', index=False)
    summary, paired = [], []
    if len(frame):
        for model, part in frame.groupby('model', sort=False):
            entry = dict(model=model, n_seeds=len(part))
            for metric in ['acc', 'precision', 'recall', 'f1']:
                entry[metric + '_mean'] = float(part[metric].mean())
                entry[metric + '_sd'] = float(part[metric].std(ddof=1)) if len(part) > 1 else None
            summary.append(entry)
        baseline = frame[frame.model.eq('resnet50_finetuned')].set_index('seed')
        for model, group in frame[~frame.model.eq('resnet50_finetuned')].groupby('model', sort=False):
            pair = group.set_index('seed').join(baseline, lsuffix='_method', rsuffix='_baseline', how='inner')
            if len(pair):
                for metric in ['acc', 'f1']:
                    delta = pair[metric + '_method'] - pair[metric + '_baseline']
                    paired.append(dict(model=model, baseline='resnet50_finetuned', metric=metric,
                        n_pairs=len(pair), mean_difference_pp=float(delta.mean()*100),
                        sd_difference_pp=float(delta.std(ddof=1)*100) if len(pair)>1 else None))
    pd.DataFrame(summary).to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(paired).to_csv(output / 'paired_differences.csv', index=False)
    write_json(output / 'summary.json', dict(status='partial' if missing else 'complete',
        missing=missing, protocol_sha256=sha256(protocol), summary=summary, paired=paired,
        uncertainty='Desviación muestral entre semillas (ddof=1). Incluye cambios de partición; mismo test compartido. No equivale a cinco datasets independientes.'))
    lines = ['# Resultados multisemilla (' + ('PARCIALES' if missing else 'COMPLETOS') + ')', '',
             'Porcentajes: media ± desviación estándar muestral (ddof=1). Recalculados desde predicciones por ID.', '',
             '| Método | n | Accuracy | Precisión macro | Recall macro | F1 macro |',
             '|---|---:|---:|---:|---:|---:|']
    for entry in summary:
        vals = []
        for metric in ['acc', 'precision', 'recall', 'f1']:
            sd = entry[metric + '_sd']
            vals.append(f"{100*entry[metric+'_mean']:.3f} ± {100*sd:.3f}" if sd is not None else f"{100*entry[metric+'_mean']:.3f} (sin dispersión)")
        lines.append(f"| {entry['model']} | {entry['n_seeds']} | " + ' | '.join(vals) + ' |')
    lines += ['', 'Las particiones train/val varían de forma emparejada. El test ya fue observado en el avance y contiene duplicados internos; la evaluación es una réplica corregida, no una prueba inédita.', '',
              'Diferencias emparejadas respecto de ResNet ajustada: ver `paired_differences.csv`.']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Resumen:', output, 'estado:', 'partial' if missing else 'complete')
    return frame


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    summarize(args.protocol, args.runs, args.output, args.allow_partial)
