"""UMAP y Grad-CAM trazables para semilla 42 fijada de antemano, sin elegir la mejor."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from protocol import sha256, read_predictions, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    os.environ['PROYECTO_DATA_DIR'] = str(args.data_dir.resolve())
    import torch
    import torch.nn.functional as F
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import umap
    from common import build_model, load_images, predict, normalize, to_gpu_float
    from final_experiments import read_features
    cfg = json.loads(args.protocol.read_text(encoding='utf-8'))
    seed = 42
    run = args.runs / 'resnet50_finetuned' / f'seed_{seed}'
    entry = cfg['partitions'][str(seed)]
    split_path = args.protocol.parent / entry['file']
    if sha256(split_path) != entry['sha256']:
        raise ValueError('Partición alterada')
    m = pd.read_csv(split_path)
    test = m[m.part.eq('test')]
    predictions = read_predictions(run / 'test_predictions.csv', test)
    stored = json.loads((run / 'metrics.json').read_text())
    if sha256(run / 'checkpoint.pt') != stored['checkpoint_sha256']:
        raise ValueError('Checkpoint alterado')
    args.output.mkdir(parents=True, exist_ok=False)
    names = json.loads((args.data_dir / 'classes.json').read_text())
    model = build_model('resnet50', pretrained=False)
    model.load_state_dict(torch.load(run / 'checkpoint.pt', map_location='cuda', weights_only=True))
    model.eval()
    rng = np.random.default_rng(seed)
    positions = np.concatenate([rng.choice(np.flatnonzero(test.label.values == c), 40, replace=False) for c in range(101)])
    sample = test.iloc[positions]
    sample[['file', 'label']].to_csv(args.output / 'umap_samples.csv', index=False)
    images = load_images(sample.file.tolist())
    _, feats = predict(model, images, feats=True)
    arrays = {'ResNet-50 ajustada': feats.numpy()}
    for backbone, label in [('dinov2_s', 'DINOv2-S congelado'), ('resnet50', 'ResNet-50 congelada')]:
        frozen, _ = read_features(args, cfg, backbone)
        arrays[label] = frozen[sample.index].astype(np.float32)
    params = dict(n_neighbors=30, min_dist=0.5, spread=1.5, metric='cosine', random_state=seed)
    selected_names = ['pizza', 'sushi', 'ramen', 'pho', 'steak', 'filet_mignon', 'prime_rib', 'tiramisu']
    selected_classes = [names.index(name) for name in selected_names]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, label in zip(axes, ['ResNet-50 congelada', 'ResNet-50 ajustada', 'DINOv2-S congelado']):
        z = umap.UMAP(**params).fit_transform(arrays[label])
        np.save(args.output / ('umap_' + label.split()[0] + ('_ajustada' if 'ajustada' in label else '_congelada') + '.npy'), z)
        ax.scatter(z[:, 0], z[:, 1], s=4, c='#cccccc', alpha=.6)
        for j, c in enumerate(selected_classes):
            mask = sample.label.values == c
            ax.scatter(z[mask, 0], z[mask, 1], s=13, color=plt.get_cmap('tab10')(j), label=names[c].replace('_', ' '))
        ax.set_title(label, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9)
    fig.suptitle('Mismos 4 040 ejemplos de test; proyecciones independientes', fontsize=12)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(args.output / 'umap.pdf'); fig.savefig(args.output / 'umap.png', dpi=170); plt.close(fig)
    del images, arrays, feats
    # Cuatro aciertos y cuatro errores de la corrida preseleccionada.
    rng = np.random.default_rng(seed)
    correct = predictions.y_true.values == predictions.y_pred.values
    positions = np.r_[rng.choice(np.flatnonzero(correct), 4, replace=False), rng.choice(np.flatnonzero(~correct), 4, replace=False)]
    sample = test.iloc[positions]
    chosen = predictions.iloc[positions].copy()
    chosen.to_csv(args.output / 'gradcam_samples.csv', index=False)
    images = load_images(sample.file.tolist())
    activations = {}
    def hook(module, inputs, output):
        activations['value'] = output
        output.register_hook(lambda gradient: activations.__setitem__('gradient', gradient))
    handle = model.layer4.register_forward_hook(hook)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10.6))
    for j, im in enumerate(images):
        x = normalize(to_gpu_float(im[None]))
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
        target = int(chosen.y_pred.iloc[j])
        if logits.argmax(1).item() != target:
            raise ValueError('Predicción de la figura distinta de la corrida guardada')
        logits[0, target].backward()
        weights = activations['gradient'].float().mean((2, 3), keepdim=True)
        cam = F.relu((weights * activations['value'].float()).sum(1, keepdim=True))
        cam = F.interpolate(cam, (224, 224), mode='bilinear', align_corners=False)[0, 0]
        cam = ((cam - cam.min())/(cam.max()-cam.min()+1e-8)).detach().cpu().numpy()
        row, col = (j//4)*2, j%4
        axes[row, col].imshow(im)
        axes[row, col].set_title('Real: '+names[int(chosen.y_true.iloc[j])].replace('_', ' '), fontsize=10)
        axes[row+1, col].imshow(im); axes[row+1, col].imshow(cam, cmap='jet', alpha=.45, vmin=0, vmax=1)
        axes[row+1, col].set_title('Pred.: '+names[target].replace('_', ' '), fontsize=10,
                                  color='#147d45' if target==int(chosen.y_true.iloc[j]) else '#b3261e')
    handle.remove()
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('Grad-CAM de layer4 para la clase predicha\nCuatro aciertos (arriba) y cuatro errores (abajo), semilla 42', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(args.output / 'gradcam.pdf'); fig.savefig(args.output / 'gradcam.png', dpi=170); plt.close(fig)
    write_json(args.output / 'manifest.json', dict(seed=seed, selection='seed_42_preselected_not_best_run',
        checkpoint_sha256=sha256(run / 'checkpoint.pt'), protocol_sha256=sha256(args.protocol),
        umap_parameters=params, umap_sample_sha256=sha256(args.output / 'umap_samples.csv'),
        gradcam_sample_sha256=sha256(args.output / 'gradcam_samples.csv'), gradcam_layer='layer4',
        gradcam_target='predicted_class', precision='bf16 forward; fp32 CAM',
        limitations='Proyecciones independientes: no comparar sus coordenadas ni distancias entre paneles. Grad-CAM es atribución local, no causalidad.'))


if __name__ == '__main__':
    main()
