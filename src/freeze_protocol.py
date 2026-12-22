"""Congela configuraciones y cinco particiones antes de nuevas evaluaciones."""
import argparse
import json
from pathlib import Path
import pandas as pd
from protocol import SEEDS, sha256, split_meta, validate_meta, write_json


def freeze(root, data, audit, output):
    meta = pd.read_csv(data / 'meta.csv')
    validate_meta(meta)
    audit_info = json.loads((audit / 'audit.json').read_text(encoding='utf-8'))
    if audit_info['status'] != 'complete' or audit_info['meta_sha256'] != sha256(data / 'meta.csv'):
        raise ValueError('Auditoría ausente o metadatos modificados')
    if audit_info['hashes_sha256'] != sha256(audit / 'image_hashes.csv'):
        raise ValueError('Hashes de auditoría modificados')
    hashes = pd.read_csv(audit / 'image_hashes.csv')
    output.mkdir(parents=True, exist_ok=False)
    heads = json.loads((root / 'results/linear_heads.json').read_text())
    cfg = dict(schema_version=1, seeds=SEEDS, meta_sha256=sha256(data / 'meta.csv'),
               image_hashes_sha256=sha256(audit / 'image_hashes.csv'),
               test_previously_used=True, epochs=12, checkpoint_selection='highest_val_accuracy_first_tie',
               variability='paired_stratified_train_val_split_and_resnet_training_rng',
               duplicate_policy='remove_train_matching_test; remove_conflicting_train_groups; keep_lexicographic_first_train_duplicate',
               resnet=json.loads((root / 'results/ablation_base_config.json').read_text()),
               final_models=['resnet50_finetuned'] + [f'{b}_{h}' for b in ['dinov2_s', 'resnet50'] for h in ['softmax', 'hinge2', 'knn']],
               heads={}, partitions={}, selection_source='historical_validation_only; no new hyperparameter search')
    for backbone in ['dinov2_s', 'resnet50']:
        cfg['heads'][backbone] = {}
        for loss in ['softmax', 'hinge2']:
            candidates = {k: v for k, v in heads[backbone]['reg'].items() if k.startswith(loss + '|')}
            best = max(candidates, key=lambda k: candidates[k]['val']['acc'])
            cfg['heads'][backbone][loss] = {'lam': float(best.split('|')[1]), 'iters': 200}
        best_k = max(heads[backbone]['knn'], key=lambda k: heads[backbone]['knn'][k]['acc'])
        cfg['heads'][backbone]['knn'] = {'k': int(best_k), 'temperature': 0.05}
    for seed in SEEDS:
        m = split_meta(meta, hashes, seed)
        path = output / f'split_{seed}.csv'
        m.to_csv(path, index=False)
        cfg['partitions'][str(seed)] = dict(file=path.name, sha256=sha256(path), counts={str(k): int(v) for k, v in m.part.value_counts().items()})
    write_json(output / 'protocol.json', cfg)
    print('Protocolo congelado:', output / 'protocol.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    freeze(args.project, args.data_dir, args.audit, args.output)
