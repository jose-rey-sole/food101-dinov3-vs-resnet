"""Prueba GPU sintética de inicialización, lote parcial y checkpoint; no experimento."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import tempfile
from pathlib import Path
import numpy as np
import torch
from common import seed_all, train_model, predict


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.fc = torch.nn.Linear(4, 2)

    def get_classifier(self):
        return self.fc

    def forward(self, x):
        return self.fc(self.conv(x).mean((2, 3)))


torch.use_deterministic_algorithms(True)
X = np.random.default_rng(42).integers(0, 256, (7, 16, 16, 3), dtype=np.uint8)
y = np.array([0, 1, 0, 1, 0, 1, 0])
outputs = []
with tempfile.TemporaryDirectory() as tmp:
    for attempt in range(2):
        seed_all(42)
        model = TinyModel().cuda()
        h = train_model(model, X, y, X, y, epochs=2, bs=4, aug='flip', seed=42,
                        num_classes=2, checkpoint_path=Path(tmp)/f'{attempt}.pt')
        logits = predict(model, X)
        assert abs((logits.argmax(1).numpy() == y).mean() - h['best_val_acc']) < 1e-12
        outputs.append(logits)
assert torch.equal(*outputs), 'Semilla no reproducible'
print('SMOKE GPU OK: último lote, checkpoint y repetición determinista')
