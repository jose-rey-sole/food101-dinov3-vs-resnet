"""Pipeline trazable. Subcomandos: extract, train, heads, all. Ver --help."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from protocol import environment, sha256, write_json, classification_metrics


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def predictions(path, subset, logits):
    p = logits.argmax(1)
    pd.DataFrame({'file': subset.file, 'y_true': subset.label, 'y_pred': p}).to_csv(path, index=False)
    return classification_metrics(subset.label, p)


def source_hashes():
    base = Path(__file__).parent
    return {name: sha256(base / name) for name in
            ['final_experiments.py', 'protocol.py', 'common.py', 'linear_heads.py', 'freeze_protocol.py']}


def runtime():
    import torch
    return dict(environment(), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), deterministic_algorithms=True)


def load_split(args, cfg, seed):
    entry = cfg['partitions'][str(seed)]
    path = args.protocol.parent / entry['file']
    if sha256(path) != entry['sha256']:
        raise ValueError('Partición modificada después de congelar protocolo')
    return pd.read_csv(path)


def begin_run(args, cfg, seed, model):
    path = args.output / model / f'seed_{seed}'
    if path.exists():
        if args.skip_complete and (path / 'metrics.json').exists():
            info = json.loads((path / 'run.json').read_text())
            if info['protocol_sha256'] != sha256(args.protocol) or info['source_sha256'] != source_hashes():
                raise ValueError(f'Corrida de otro protocolo/código: {path}')
            print('Corrida completa, conservada:', path)
            return None
        raise FileExistsError(f'No se sobrescribe {path}. Use otro --output para reiniciar.')
    path.mkdir(parents=True)
    write_json(path / 'run.json', dict(seed=seed, model=model, protocol=cfg,
        protocol_sha256=sha256(args.protocol), source_sha256=source_hashes(), runtime=runtime()))
    return path


def extract(args, cfg):
    import torch
    from common import build_model, load_images, normalize, to_gpu_float, seed_all
    meta = pd.read_csv(args.data_dir / 'meta.csv')
    args.features.mkdir(parents=True, exist_ok=True)
    for backbone in ['dinov2_s', 'resnet50']:
        directory = args.features / backbone
        if directory.exists():
            if args.skip_complete and (directory / 'manifest.json').exists():
                read_features(args, cfg, backbone)
                print('Embeddings completos, conservados:', directory)
                continue
            raise FileExistsError(f'No se sobrescribe {directory}')
        directory.mkdir()
        seed_all(42)
        model = build_model(backbone, num_classes=0).eval()
        torch.cuda.synchronize()
        start = time.perf_counter()
        gpu_s = 0.0
        batches = []
        for i in range(0, len(meta), 2000):
            images = load_images(meta.file.iloc[i:i+2000].tolist())
            for j in range(0, len(images), 250):
                x = normalize(to_gpu_float(images[j:j+250]))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    feats = model(x)
                torch.cuda.synchronize()
                gpu_s += time.perf_counter() - t0
                batches.append(feats.float().cpu().numpy().astype(np.float16))
            print(backbone, min(i+2000, len(meta)), '/', len(meta), flush=True)
        wall_s = time.perf_counter() - start
        np.save(directory / 'features.npy', np.concatenate(batches))
        meta[['file', 'label', 'split']].to_csv(directory / 'ids.csv', index=False)
        write_json(directory / 'manifest.json', dict(backbone=backbone, meta_sha256=cfg['meta_sha256'],
            features_sha256=sha256(directory / 'features.npy'), ids_sha256=sha256(directory / 'ids.csv'),
            extraction_wall_s=wall_s, extraction_forward_gpu_s=gpu_s, n_images=len(meta),
            runtime=runtime(), source_sha256=source_hashes(),
            preprocessing='existing_RGB_224_center_crop; ImageNet_mean_std; bf16; features_fp16'))
        del model, batches
        torch.cuda.empty_cache()


def read_features(args, cfg, backbone):
    directory = args.features / backbone
    info = json.loads((directory / 'manifest.json').read_text())
    if info['meta_sha256'] != cfg['meta_sha256'] or info['features_sha256'] != sha256(directory / 'features.npy') or info['ids_sha256'] != sha256(directory / 'ids.csv'):
        raise ValueError('Embeddings modificados o correspondientes a otros metadatos')
    meta = pd.read_csv(args.data_dir / 'meta.csv')
    ids = pd.read_csv(directory / 'ids.csv')
    if not ids.equals(meta[['file', 'label', 'split']]):
        raise ValueError('IDs de embeddings desalineados')
    feats = np.load(directory / 'features.npy', mmap_mode='r')
    if len(feats) != len(meta) or not np.isfinite(feats).all():
        raise ValueError('Embeddings incompletos o no finitos')
    return feats, info


def train(args, cfg, seed):
    import torch
    from common import build_model, load_images, predict, train_model, seed_all
    path = begin_run(args, cfg, seed, 'resnet50_finetuned')
    if path is None:
        return
    with (path / 'run.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        m = load_split(args, cfg, seed)
        m.to_csv(path / 'split.csv', index=False)
        tr, va, te = [m[m.part.eq(p)] for p in ['train', 'val', 'test']]
        start = time.perf_counter()
        Xtr, Xva = [load_images(d.file.tolist()) for d in [tr, va]]
        data_load_s = time.perf_counter() - start
        seed_all(seed)  # Antes de crear parámetros de la cabeza.
        model = build_model(cfg['resnet']['arch'], pretrained=cfg['resnet']['pretrained'])
        torch.cuda.reset_peak_memory_stats()
        kwargs = {k: v for k, v in cfg['resnet'].items() if k not in ['arch', 'pretrained']}
        history = train_model(model, Xtr, tr.label.values, Xva, va.label.values,
            epochs=cfg['epochs'], seed=seed, checkpoint_path=path / 'checkpoint.pt', **kwargs)
        val = predict(model, Xva).numpy()
        val_metrics = predictions(path / 'val_predictions.csv', va, val)
        if abs(val_metrics['acc'] - history['best_val_acc']) > 1e-10:
            raise ValueError('Métrica de checkpoint distinta de la selección por validación')
        del Xtr, Xva
        Xte = load_images(te.file.tolist())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        test = predict(model, Xte).numpy()
        torch.cuda.synchronize()
        test_s = time.perf_counter() - t0
        test_metrics = predictions(path / 'test_predictions.csv', te, test)
        np.savez_compressed(path / 'logits.npz', val=val, test=test, val_ids=va.file.values.astype(str), test_ids=te.file.values.astype(str))
        write_json(path / 'history.json', history)
        write_json(path / 'metrics.json', dict(val=val_metrics, test=test_metrics,
            checkpoint_sha256=sha256(path / 'checkpoint.pt'), selected_epoch=history['best_epoch'],
            train_time_s=history['train_time_s'], data_load_train_val_s=data_load_s,
            test_inference_s=test_s, test_images_per_s=len(te)/test_s,
            peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,
            test_predictions_sha256=sha256(path / 'test_predictions.csv')))
        print('Completo:', path)
        del model, Xte
        torch.cuda.empty_cache()


def heads(args, cfg, seed):
    import torch
    from common import seed_all
    from linear_heads import fit_linear, knn_predict
    m = load_split(args, cfg, seed)
    parts = {p: m[m.part.eq(p)] for p in ['train', 'val', 'test']}
    for backbone in ['dinov2_s', 'resnet50']:
        feat, extraction = read_features(args, cfg, backbone)
        for head in ['softmax', 'hinge2', 'knn']:
            path = begin_run(args, cfg, seed, f'{backbone}_{head}')
            if path is None:
                continue
            with (path / 'run.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
                seed_all(seed)
                m.to_csv(path / 'split.csv', index=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                Xtr = torch.tensor(feat[parts['train'].index], device='cuda', dtype=torch.float32)
                mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
                Xtr = (Xtr - mu) / sd
                parameters = cfg['heads'][backbone][head]
                if head != 'knn':
                    W, b = fit_linear(Xtr, parts['train'].label.values, 101, parameters['lam'], head, parameters['iters'])
                    torch.save(dict(mean=mu.cpu(), std=sd.cpu(), W=W.cpu(), b=b.cpu()), path / 'head.pt')
                else:
                    torch.save(dict(mean=mu.cpu(), std=sd.cpu(), train_ids=parts['train'].file.tolist(), feature_sha256=extraction['features_sha256'], parameters=parameters), path / 'head.pt')
                torch.cuda.synchronize()
                fit_s = time.perf_counter() - t0
                result = {}
                for part in ['val', 'test']:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    Xq = (torch.tensor(feat[parts[part].index], device='cuda', dtype=torch.float32) - mu)/sd
                    with torch.no_grad():
                        if head == 'knn':
                            _, scores = knn_predict(Xtr, parts['train'].label.values, Xq, parameters['k'], T=parameters['temperature'], bs=256)
                        else:
                            scores = Xq @ W + b
                        logits = scores.cpu().numpy()
                    torch.cuda.synchronize()
                    result[part + '_head_inference_s'] = time.perf_counter() - start
                    result[part] = predictions(path / f'{part}_predictions.csv', parts[part], logits)
                    if part == 'test':
                        np.save(path / 'test_scores.npy', logits)
                    del Xq, scores
                result.update(head_fit_including_standardization_and_save_s=fit_s,
                    extraction=extraction, extraction_plus_fit_s=extraction['extraction_wall_s']+fit_s,
                    cost_note='Extracción compartida entre cabezas y semillas; no sumar de nuevo por corrida al calcular el coste total del proyecto.',
                    head_sha256=sha256(path / 'head.pt'),
                    test_predictions_sha256=sha256(path / 'test_predictions.csv'))
                write_json(path / 'metrics.json', result)
                print(backbone, head, seed, result['test'], flush=True)
                del Xtr
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['extract', 'train', 'heads', 'all'])
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--skip-complete', action='store_true')
    args = parser.parse_args()
    # Se fija antes de importar torch/common.
    os.environ['PROYECTO_DATA_DIR'] = str(args.data_dir.resolve())
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Se requiere GPU CUDA compatible con bf16')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cfg = json.loads(args.protocol.read_text(encoding='utf-8'))
    if sha256(args.data_dir / 'meta.csv') != cfg['meta_sha256']:
        raise ValueError('Metadatos diferentes del protocolo')
    seeds = args.seeds or cfg['seeds']
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(cfg['seeds']):
        raise ValueError('Semillas duplicadas o ajenas al protocolo')
    if args.command in ['extract', 'all']:
        extract(args, cfg)
    for seed in seeds:
        if args.command in ['train', 'all']:
            train(args, cfg, seed)
        if args.command in ['heads', 'all']:
            heads(args, cfg, seed)


if __name__ == '__main__':
    main()
