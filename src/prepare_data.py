"""Descarga Food-101 (HuggingFace: ethz/food101) shard por shard, redimensiona a 224x224
(lado corto -> 224 + recorte central) y guarda JPEG + metadatos. Borra cada shard tras procesarlo
(el dataset crudo pesa ~5 GB y el disco es limitado).

Salida:  data/images/{train,test}/<id>.jpg   y   data/meta.csv
Split oficial: 'train' de HF (75 750 img, 750/clase, etiquetas ruidosas) y
               'validation' de HF (25 250 img, 250/clase) = conjunto de PRUEBA oficial de Food-101.
"""
import gc, io, json, os, shutil, sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TMP = DATA / "_raw"
SIZE = 224
REPO = "ethz/food101"
SHARDS = {
    "train": [f"data/train-{i:05d}-of-00008.parquet" for i in range(8)],
    "test": [f"data/validation-{i:05d}-of-00003.parquet" for i in range(3)],
}


def resize_center(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    l, t = (nw - size) // 2, (nh - size) // 2
    return img.crop((l, t, l + size, t + size))


def main():
    meta_path = DATA / "meta.csv"
    done = set(pd.read_csv(meta_path)["shard"]) if meta_path.exists() else set()
    rows = []
    class_names = None
    for split, files in SHARDS.items():
        out_dir = DATA / "images" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f in done:
                continue
            print(f"[{split}] {f}", flush=True)
            p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=TMP)
            pf = pq.ParquetFile(p)
            if class_names is None:
                hf_meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
                class_names = hf_meta["info"]["features"]["label"]["names"]
                (DATA / "classes.json").write_text(json.dumps(class_names))
            shard_rows = []
            for batch in pf.iter_batches(batch_size=256):
                d = batch.to_pydict()
                for im, lab in zip(d["image"], d["label"]):
                    raw = im["bytes"]
                    img = Image.open(io.BytesIO(raw))
                    ow, oh = img.size
                    img = resize_center(img.convert("RGB"), SIZE)
                    idx = len(shard_rows) + len(rows)
                    name = f"{split}_{Path(f).stem[-14:]}_{len(shard_rows):05d}.jpg"
                    img.save(out_dir / name, quality=92)
                    shard_rows.append(dict(split=split, file=f"{split}/{name}", label=lab,
                                           orig_w=ow, orig_h=oh, orig_bytes=len(raw), shard=f))
            rows.extend(shard_rows)
            pf.close(); del pf, batch, d
            gc.collect()
            os.remove(p)
            # persistir progreso tras cada shard
            old = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame(shard_rows)], ignore_index=True).to_csv(meta_path, index=False)
    shutil.rmtree(TMP, ignore_errors=True)
    print("OK", len(pd.read_csv(meta_path)), "imagenes")


if __name__ == "__main__":
    main()
