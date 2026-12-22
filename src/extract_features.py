"""Extrae embeddings congelados (sin aumentos) de todo el dataset para el Método B
(clasificador clásico sobre representación preentrenada). Guarda results/feats_<modelo>.npy (fp16)
y mide el throughput de inferencia."""
import json, time
import numpy as np
import torch
import timm

from common import DEV, RES, load_images, load_meta, normalize, to_gpu_float, seed_all

seed_all()
m = load_meta()
files = m.file.tolist()
specs = {
    "dinov2_s": dict(name="vit_small_patch14_dinov2.lvd142m", kw=dict(img_size=224)),
    "resnet50": dict(name="resnet50.tv2_in1k", kw=dict()),
}
info = {}
for key, sp in specs.items():
    out = RES / f"feats_{key}.npy"
    model = timm.create_model(sp["name"], pretrained=True, num_classes=0, **sp["kw"]).to(DEV).eval()
    model = model.to(memory_format=torch.channels_last)
    feats, t_gpu = [], 0.0
    for i in range(0, len(files), 2000):
        X = load_images(files[i:i + 2000])
        for j in range(0, len(X), 250):
            x = normalize(to_gpu_float(X[j:j + 250]))
            torch.cuda.synchronize(); t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                f = model(x)
            torch.cuda.synchronize(); t_gpu += time.time() - t0
            feats.append(f.float().cpu().numpy().astype(np.float16))
        print(key, i + len(X), "/", len(files), flush=True)
    F = np.concatenate(feats)
    np.save(out, F)
    info[key] = dict(dim=int(F.shape[1]), params=int(sum(p.numel() for p in model.parameters())),
                     infer_img_per_s=float(len(files) / t_gpu))
    del model; torch.cuda.empty_cache()
(RES / "feature_extraction_info.json").write_text(json.dumps(info, indent=2))
print(info)
