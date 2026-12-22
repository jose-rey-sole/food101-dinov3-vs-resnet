"""Curvas, métricas por clase y confusiones desde las cinco corridas verificadas."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from protocol import read_predictions, sha256, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.protocol.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    selected = []
    for seed in cfg['seeds']:
        directory = args.runs / 'resnet50_finetuned' / f'seed_{seed}'
        h = json.loads((directory / 'history.json').read_text())
        axes[0].plot(h['epoch'], h['train_loss'], label=str(seed))
        axes[1].plot(h['epoch'], h['val_loss'])
        axes[2].plot(h['epoch'], np.array(h['val_acc'])*100)
        axes[2].scatter([h['best_epoch']], [h['best_val_acc']*100], s=25)
        selected.append(dict(seed=seed, selected_epoch=h['best_epoch'], selected_val_acc=h['best_val_acc']))
    for ax, title in zip(axes, ['Train: CE con label smoothing 0.2', 'Validación: CE sin suavizado', 'Validación: accuracy (%)']):
        ax.set_title(title, fontsize=10); ax.set_xlabel('Época'); ax.grid(alpha=.2)
    axes[0].legend(title='Semilla', fontsize=8)
    fig.tight_layout(); fig.savefig(args.output/'convergencia.pdf'); fig.savefig(args.output/'convergencia.png', dpi=170); plt.close(fig)
    pd.DataFrame(selected).to_csv(args.output/'selected_checkpoints.csv', index=False)
    names = json.loads((args.data_dir/'classes.json').read_text())
    rows, confusions = [], {}
    for model in ['resnet50_finetuned', 'dinov2_s_softmax', 'resnet50_softmax']:
        matrices = []
        for seed in cfg['seeds']:
            entry = cfg['partitions'][str(seed)]
            split_path = args.protocol.parent/entry['file']
            if sha256(split_path) != entry['sha256']:
                raise ValueError('Partición alterada')
            split = pd.read_csv(split_path)
            pred = read_predictions(args.runs/model/f'seed_{seed}'/'test_predictions.csv', split[split.part.eq('test')])
            pr, re, f1, support = precision_recall_fscore_support(pred.y_true, pred.y_pred, labels=range(101), zero_division=0)
            for c in range(101):
                rows.append(dict(model=model, seed=seed, class_id=c, class_name=names[c], precision=pr[c], recall=re[c], f1=f1[c], support=int(support[c])))
            matrices.append(confusion_matrix(pred.y_true, pred.y_pred, labels=range(101)))
        average = np.mean(matrices, axis=0)
        pd.DataFrame(average, index=names, columns=names).to_csv(args.output/f'confusion_mean_{model}.csv')
        np.fill_diagonal(average, 0)
        pairs = np.dstack(np.unravel_index(np.argsort(-average.ravel())[:10], average.shape))[0]
        confusions[model] = [dict(true_class=names[a], predicted_class=names[b], mean_count=float(average[a,b])) for a,b in pairs]
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output/'per_class_per_seed.csv', index=False)
    frame.groupby(['model', 'class_id', 'class_name'])[['precision','recall','f1']].agg(['mean','std']).to_csv(args.output/'per_class_summary.csv')
    write_json(args.output/'top_confusions.json', confusions)
    write_json(args.output/'manifest.json', dict(protocol_sha256=sha256(args.protocol), seeds=cfg['seeds'],
        note='Las pérdidas train/val usan objetivos distintos; no comparar directamente sus magnitudes. Confusión media por semilla; no son imágenes independientes adicionales.'))


if __name__ == '__main__':
    main()
