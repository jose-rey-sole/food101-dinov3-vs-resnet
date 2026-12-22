"""Audita todos los JPEG locales y publica hashes RGB reproducibles."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from protocol import environment, sha256, validate_meta, write_json


def audit(data, output, workers=8):
    meta = pd.read_csv(data / 'meta.csv')
    validate_meta(meta)
    output.mkdir(parents=True, exist_ok=False)

    def read(file):
        path = (data / 'images' / file).resolve()
        if not path.is_relative_to((data / 'images').resolve()):
            raise ValueError('Ruta de imagen fuera de data/images')
        with Image.open(path) as im:
            im.load()
            if im.size != (224, 224):
                raise ValueError(f'Tamaño incorrecto: {file}')
            digest = hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        return dict(file=file, pixel_sha256=digest)

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(read, meta.file), 1):
            rows.append(row)
            if i % 10000 == 0:
                print(f'Auditadas {i}/{len(meta)}', flush=True)
    hashes = pd.DataFrame(rows)
    hashes.to_csv(output / 'image_hashes.csv', index=False)
    joined = meta.join(hashes.drop(columns='file'))
    duplicates = joined[joined.duplicated('pixel_sha256', keep=False)].sort_values('pixel_sha256')
    duplicates.to_csv(output / 'duplicates.csv', index=False)
    test_hashes = set(joined.loc[joined.split.eq('test'), 'pixel_sha256'])
    write_json(output / 'audit.json', dict(
        status='complete', n_images=len(meta), meta_sha256=sha256(data / 'meta.csv'),
        hashes_sha256=sha256(output / 'image_hashes.csv'), environment=environment(),
        duplicate_groups=int(duplicates.pixel_sha256.nunique()),
        train_images_matching_test=int((joined.split.eq('train') & joined.pixel_sha256.isin(test_hashes)).sum()),
        test_images_matching_train=int((joined.split.eq('test') & joined.pixel_sha256.isin(set(joined.loc[joined.split.eq('train'), 'pixel_sha256']))).sum()),
        duplicate_test_excess=int(joined.loc[joined.split.eq('test')].pixel_sha256.duplicated().sum()),
        limitations='Solo duplicados exactos de RGB procesado; no detecta casi duplicados ni verifica los originales remotos.'
    ))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    audit(args.data_dir, args.output)
