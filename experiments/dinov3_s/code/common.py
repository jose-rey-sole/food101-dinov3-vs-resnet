"""Utilidades comunes: datos en RAM, aumentos en GPU, modelos, bucle de entrenamiento y métricas."""
import json, math, os, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(os.environ.get("PROYECTO_DIR", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("PROYECTO_DATA_DIR", ROOT / "data"))
RES = ROOT / "results"
FIG = ROOT / "figures"
DEV = "cuda"
SEED = 42
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def class_names():
    return json.loads((DATA / "classes.json").read_text())


def load_meta(seed=SEED):
    """Devuelve meta con columna 'part' in {train, val, test}. val = 10 % estratificado del train oficial."""
    m = pd.read_csv(DATA / "meta.csv")
    tr = m[m.split == "train"]
    idx_tr, idx_val = train_test_split(tr.index.values, test_size=0.10, stratify=tr.label.values,
                                       random_state=seed)
    m["part"] = "test"
    m.loc[idx_tr, "part"] = "train"
    m.loc[idx_val, "part"] = "val"
    return m


def _read(p):
    with Image.open(DATA / "images" / p) as im:
        return np.asarray(im.convert("RGB"))


def load_images(files, workers=16):
    """Decodifica a un arreglo uint8 (N,224,224,3) en RAM."""
    out = np.empty((len(files), 224, 224, 3), dtype=np.uint8)
    with ThreadPoolExecutor(workers) as ex:
        for i, a in enumerate(ex.map(_read, files)):
            out[i] = a
    return out


# ------------------------------------------------------------------ aumentos en GPU
def to_gpu_float(xb_uint8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(xb_uint8).to(DEV, non_blocking=True).permute(0, 3, 1, 2).float()
    return x


def normalize(x):
    return ((x - MEAN.to(x.device)) / STD.to(x.device)).contiguous(memory_format=torch.channels_last)


def gpu_random_resized_crop_flip(x, out=224, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3), flip=True):
    """RandomResizedCrop + flip horizontal batcheado con affine_grid (x: B,3,H,W en [0,255])."""
    B = x.shape[0]
    area = torch.empty(B, device=x.device).uniform_(*scale)
    logr = torch.empty(B, device=x.device).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, device=x.device) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=x.device) * 2 - 1) * (1 - h)
    sx = w * (torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0) if flip else 1.0)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = sx; theta[:, 0, 2] = cx
    theta[:, 1, 1] = h; theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (B, 3, out, out), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def gpu_color_jitter(x, strength=0.3):
    """Brillo/contraste/saturación aleatorios por imagen (x en [0,255])."""
    B = x.shape[0]
    d = x.device
    b = 1 + (torch.rand(B, 1, 1, 1, device=d) * 2 - 1) * strength
    c = 1 + (torch.rand(B, 1, 1, 1, device=d) * 2 - 1) * strength
    s = 1 + (torch.rand(B, 1, 1, 1, device=d) * 2 - 1) * strength
    x = x * b
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * c + m
    g = x.mean(dim=1, keepdim=True)
    x = (x - g) * s + g
    return x.clamp(0, 255)


def augment(x, mode):
    if mode == "none":
        return x
    if mode == "flip":
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        return torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    if mode == "rrc":
        return gpu_random_resized_crop_flip(x)
    if mode == "rrc+color":
        return gpu_color_jitter(gpu_random_resized_crop_flip(x))
    raise ValueError(mode)


def mixup_cutmix(x, y, num_classes, alpha_mix=0.2, alpha_cut=1.0, p_cut=0.5):
    """Devuelve (x, y_soft). CutMix con prob. p_cut, si no MixUp."""
    B = x.shape[0]
    perm = torch.randperm(B, device=x.device)
    yo = F.one_hot(y, num_classes).float()
    if random.random() < p_cut:
        lam = np.random.beta(alpha_cut, alpha_cut)
        H, W = x.shape[2:]
        rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = random.randint(0, H - 1), random.randint(0, W - 1)
        y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone(); x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    else:
        lam = np.random.beta(alpha_mix, alpha_mix)
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * yo + (1 - lam) * yo[perm]


# ------------------------------------------------------------------ modelos
def build_model(name, num_classes=101, pretrained=True):
    import timm
    if name == "resnet50":
        m = timm.create_model("resnet50.tv2_in1k", pretrained=pretrained, num_classes=num_classes)
    elif name == "resnet18":
        m = timm.create_model("resnet18.tv_in1k", pretrained=pretrained, num_classes=num_classes)
    elif name == "efficientnet_b0":
        m = timm.create_model("efficientnet_b0.ra_in1k", pretrained=pretrained, num_classes=num_classes)
    elif name == "dinov2_s":
        m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                              num_classes=num_classes, img_size=224)
    else:
        raise ValueError(name)
    return m.to(DEV).to(memory_format=torch.channels_last)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ métricas
def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return dict(acc=float(accuracy_score(y_true, y_pred)), precision=float(p), recall=float(r), f1=float(f))


@torch.no_grad()
def predict(model, X, bs=256, feats=False):
    """Devuelve logits (N,C) [y opcionalmente features penúltima capa]."""
    model.eval()
    L, Fe = [], []
    for i in range(0, len(X), bs):
        x = normalize(to_gpu_float(X[i:i + bs]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if feats:
                f = model.forward_head(model.forward_features(x), pre_logits=True)
                Fe.append(f.float().cpu())
                L.append(model.get_classifier()(f).float().cpu())
            else:
                L.append(model(x).float().cpu())
    L = torch.cat(L)
    return (L, torch.cat(Fe)) if feats else L


def train_model(model, Xtr, ytr, Xva, yva, *, epochs, bs=64, lr=1e-3, wd=1e-4, opt="adamw",
                aug="rrc", label_smoothing=0.0, mix=False, warmup=1, head_only=False,
                log=print, tag="", num_classes=101, backbone_lr_mult=1.0, seed=SEED,
                checkpoint_path=None):
    """Entrena con cosine + warmup, bf16. Devuelve historial por época."""
    seed_all(seed)
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    if head_only:
        for p in model.parameters():
            p.requires_grad = id(p) in head_ids
    groups = [
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids],
         "lr": lr * backbone_lr_mult},
        {"params": list(head.parameters()), "lr": lr},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    for g in groups:
        g["base_lr"] = g["lr"]
    if opt == "adamw":
        optim = torch.optim.AdamW(groups, weight_decay=wd)
    elif opt == "sgd":
        optim = torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=wd)
    else:
        raise ValueError(opt)
    n = len(Xtr)
    steps_ep = math.ceil(n / bs)
    best_acc, best_epoch = -1.0, None
    total = epochs * steps_ep
    ytr_t = torch.from_numpy(ytr).long()
    hist = dict(epoch=[], train_loss=[], val_loss=[], val_acc=[], val_f1=[], time=[])
    step, t0 = 0, time.time()
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    for ep in range(epochs):
        model.train()
        if head_only:
            model.eval()
            head.train()
        perm = np.random.permutation(n)
        tl, tn = 0.0, 0
        for b in range(steps_ep):
            idx = np.sort(perm[b * bs:(b + 1) * bs])
            x = to_gpu_float(Xtr[idx]); y = ytr_t[idx].to(DEV)
            x = augment(x, aug)
            if mix:
                x, ys = mixup_cutmix(x, y, num_classes)
            x = normalize(x)
            # lr: warmup lineal (warmup épocas) + coseno
            frac = step / total
            wfrac = min(1.0, step / max(1, warmup * steps_ep))
            for g in optim.param_groups:
                g["lr"] = g["base_lr"] * wfrac * 0.5 * (1 + math.cos(math.pi * frac))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                loss = (-(ys * F.log_softmax(out.float(), 1)).sum(1).mean()) if mix else crit(out.float(), y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            tl += loss.item() * len(idx); tn += len(idx); step += 1
        # validación
        lg = predict(model, Xva)
        yv = torch.from_numpy(yva).long()
        vl = F.cross_entropy(lg, yv).item()
        mt = metrics(yva, lg.argmax(1).numpy())
        if checkpoint_path is not None and mt["acc"] > best_acc:
            best_acc, best_epoch = mt["acc"], ep + 1
            torch.save(model.state_dict(), checkpoint_path)
        for k, v in zip(hist.keys(), [ep + 1, tl / tn, vl, mt["acc"], mt["f1"], time.time() - t0]):
            hist[k].append(v)
        log(f"{tag} ep {ep + 1}/{epochs} train_loss {tl / tn:.4f} val_loss {vl:.4f} val_acc {mt['acc']:.4f} "
            f"f1 {mt['f1']:.4f} t {time.time() - t0:.0f}s")
    hist["train_time_s"] = time.time() - t0
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEV, weights_only=True))
        hist["best_epoch"] = best_epoch
        hist["best_val_acc"] = best_acc
    return hist
