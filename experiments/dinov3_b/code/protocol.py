"""Protocolo final: identidad de datos, particiones y trazabilidad (sin GPU)."""
import hashlib
import json
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SEEDS = [42, 43, 44, 45, 46]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def environment():
    result = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ['torch', 'torchvision', 'timm', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'pillow', 'umap-learn']:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def validate_meta(meta):
    if len(meta) != 101000 or meta.file.duplicated().any() or meta.isna().any().any():
        raise ValueError('Metadatos incompletos, IDs repetidos o nulos')
    if set(meta.split) != {'train', 'test'} or set(meta.label) != set(range(101)):
        raise ValueError('Particiones o etiquetas inesperadas')
    counts = meta.groupby(['split', 'label']).size()
    if not (counts['train'].eq(750).all() and counts['test'].eq(250).all()):
        raise ValueError('No coincide con el reparto oficial Food-101')


def split_meta(meta, hashes, seed):
    """Conserva test; excluye duplicados RGB de train/test y deduplica train.

    Grupos con etiquetas contradictorias se excluyen de entrenamiento.
    La política depende de contenido/etiquetas, nunca de predicciones.
    """
    if meta.file.tolist() != hashes.file.tolist():
        raise ValueError('Auditoría y metadatos no tienen los mismos IDs/orden')
    m = meta.copy()
    m['pixel_sha256'] = hashes.pixel_sha256.values
    m['part'] = 'excluded'
    m['exclusion_reason'] = ''
    official_train = m.split.eq('train')
    m.loc[~official_train, 'part'] = 'test'
    overlap = official_train & m.pixel_sha256.isin(m.loc[~official_train, 'pixel_sha256'])
    m.loc[overlap, 'exclusion_reason'] = 'duplicate_of_official_test'
    eligible = official_train & ~overlap
    nlabels = m.loc[eligible].groupby('pixel_sha256').label.nunique()
    conflict = eligible & m.pixel_sha256.isin(nlabels[nlabels > 1].index)
    m.loc[conflict, 'exclusion_reason'] = 'conflicting_train_labels'
    eligible &= ~conflict
    duplicated = m.loc[eligible].sort_values('file').duplicated('pixel_sha256', keep='first')
    dup_ids = duplicated[duplicated].index
    m.loc[dup_ids, 'exclusion_reason'] = 'duplicate_within_official_train'
    eligible &= m.exclusion_reason.eq('')
    indices = m.index[eligible]
    tr, va = train_test_split(indices, test_size=0.10, stratify=m.loc[indices, 'label'], random_state=seed)
    m.loc[tr, 'part'], m.loc[va, 'part'] = 'train', 'val'
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if set(m.loc[m.part.eq(a), 'pixel_sha256']) & set(m.loc[m.part.eq(b), 'pixel_sha256']):
            raise ValueError(f'Fuga de contenido entre {a}/{b}')
    return m


def classification_metrics(y, pred, classes=101):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=np.arange(classes), average='macro', zero_division=0)
    return dict(acc=float(accuracy_score(y, pred)), precision=float(p), recall=float(r), f1=float(f))


def read_predictions(path, expected):
    frame = pd.read_csv(path)
    if frame.file.duplicated().any() or set(frame.file) != set(expected.file):
        raise ValueError(f'IDs de predicciones incorrectos: {path}')
    frame = frame.set_index('file').loc[expected.file].reset_index()
    if not np.array_equal(frame.y_true, expected.label):
        raise ValueError(f'Etiquetas desalineadas: {path}')
    if not frame.y_pred.isin(range(101)).all():
        raise ValueError('Predicción fuera del espacio de clases')
    return frame
