"""Método B: clasificadores clásicos sobre embeddings congelados (DINOv2-S/14 y ResNet-50 ImageNet).
  - Regresión logística multinomial (softmax) con L2, optimizada con L-BFGS en GPU
  - SVM lineal OvR con pérdida bisagra cuadrada + L2, L-BFGS en GPU
  - kNN coseno con votación ponderada
Ablaciones: regularización, tipo de clasificador, dimensión PCA, tamaño del conjunto de entrenamiento.
Hiperparámetros se eligen en validación; el test oficial se evalúa una sola vez por configuración final."""
import json, time
import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, RES, SEED, load_meta, metrics, seed_all

def log(s):
    print(s, flush=True)


def prep(feat, idx_tr, pca_dim=None):
    Xtr = torch.tensor(feat[idx_tr], dtype=torch.float32, device=DEV)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    T = lambda i: (torch.tensor(feat[i], dtype=torch.float32, device=DEV) - mu) / sd
    Xtr = (Xtr - mu) / sd
    proj = None
    if pca_dim:
        U, S, V = torch.pca_lowrank(Xtr, q=pca_dim, center=False, niter=4)
        proj = V[:, :pca_dim]
    f = (lambda x: x @ proj) if proj is not None else (lambda x: x)
    return f(Xtr), T, f


def fit_linear(X, y, C, lam, loss="softmax", iters=200):
    n, d = X.shape
    W = torch.zeros(d, C, device=DEV, requires_grad=True)
    b = torch.zeros(C, device=DEV, requires_grad=True)
    yt = torch.as_tensor(y, device=DEV).long()
    Y = F.one_hot(yt, C).float() * 2 - 1
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        z = X @ W + b
        if loss == "softmax":
            l = F.cross_entropy(z, yt)
        else:  # bisagra cuadrada one-vs-rest
            l = torch.clamp(1 - Y * z, min=0).pow(2).sum(1).mean()
        l = l + 0.5 * lam * (W ** 2).sum()
        l.backward()
        return l

    opt.step(closure)
    return W.detach(), b.detach()


def evaluate(X, W, b, y):
    z = X @ W + b
    return metrics(y, z.argmax(1).cpu().numpy()), z


def knn_predict(Xtr, ytr, Xq, k, C=101, T=0.05, bs=2048):
    A = F.normalize(Xtr, dim=1)
    yt = torch.as_tensor(ytr, device=DEV).long()
    preds, scores = [], []
    for i in range(0, len(Xq), bs):
        s = F.normalize(Xq[i:i + bs], dim=1) @ A.T
        v, ix = s.topk(k, dim=1)
        w = torch.exp(v / T)
        sc = torch.zeros(len(s), C, device=DEV).scatter_add_(1, yt[ix], w)
        scores.append(sc)
    sc = torch.cat(scores)
    return sc.argmax(1).cpu().numpy(), sc


def main():
    seed_all()
    m = load_meta()
    ytr_all = m.label.values
    P = {k: np.where(m.part.values == k)[0] for k in ("train", "val", "test")}
    out = {}
    for fname in ("dinov2_s", "resnet50"):
        feat = np.load(RES / f"feats_{fname}.npy")
        R = out.setdefault(fname, {})
        Xtr, T, f = prep(feat, P["train"])
        Xva, Xte = T(P["val"]), T(P["test"])
        ytr, yva, yte = ytr_all[P["train"]], ytr_all[P["val"]], ytr_all[P["test"]]
        log(f"== {fname} dim {feat.shape[1]}")

        # --- regularización x tipo de clasificador
        R["reg"] = {}
        for loss in ("softmax", "hinge2"):
            for lam in (0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
                t0 = time.time()
                W, b = fit_linear(Xtr, ytr, 101, lam, loss)
                mv, _ = evaluate(Xva, W, b, yva)
                R["reg"][f"{loss}|{lam}"] = dict(val=mv, fit_s=time.time() - t0)
                log(f"{fname} {loss} lam={lam}: val_acc {mv['acc']:.4f} ({time.time() - t0:.1f}s)")
        best = {}
        for loss in ("softmax", "hinge2"):
            k = max([k for k in R["reg"] if k.startswith(loss)], key=lambda k: R["reg"][k]["val"]["acc"])
            best[loss] = (k, float(k.split("|")[1]))

        # --- kNN
        R["knn"] = {}
        for k in (1, 5, 10, 20, 50):
            p, _ = knn_predict(Xtr, ytr, Xva, k)
            R["knn"][k] = metrics(yva, p)
            log(f"{fname} kNN k={k}: val_acc {R['knn'][k]['acc']:.4f}")
        kb = max(R["knn"], key=lambda k: R["knn"][k]["acc"])

        # --- dimensión PCA (softmax con la mejor lambda)
        R["pca"] = {}
        for d in (16, 32, 64, 128, 256):
            if d >= feat.shape[1]:
                continue
            Xp, Tp, fp = prep(feat, P["train"], pca_dim=d)
            W, b = fit_linear(Xp, ytr, 101, best["softmax"][1], "softmax")
            mv, _ = evaluate(fp(Tp(P["val"])), W, b, yva)
            R["pca"][d] = mv
            log(f"{fname} PCA {d}: val_acc {mv['acc']:.4f}")
        R["pca"][feat.shape[1]] = R["reg"][best["softmax"][0]]["val"]

        # --- curva de aprendizaje respecto al tamaño de entrenamiento
        R["lc"] = {}
        rng = np.random.RandomState(SEED)
        for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            sel = np.concatenate([rng.permutation(np.where(ytr == c)[0])[: max(1, int(frac * (ytr == c).sum()))]
                                  for c in range(101)])
            Xs, Ts, fs = prep(feat, P["train"][sel])
            W, b = fit_linear(Xs, ytr[sel], 101, best["softmax"][1], "softmax")
            mv, _ = evaluate(fs(Ts(P["val"])), W, b, yva)
            R["lc"][frac] = dict(n=int(len(sel)), val=mv)
            log(f"{fname} frac {frac} (n={len(sel)}): val_acc {mv['acc']:.4f}")

        # --- evaluación FINAL en test (una vez), re-entrenando sobre train (val solo para elegir hiperparámetros)
        R["test"] = {}
        for loss in ("softmax", "hinge2"):
            t0 = time.time()
            W, b = fit_linear(Xtr, ytr, 101, best[loss][1], loss)
            ft = time.time() - t0
            mt, z = evaluate(Xte, W, b, yte)
            R["test"][loss] = dict(metrics=mt, lam=best[loss][1], fit_s=ft)
            log(f"{fname} TEST {loss}: {mt}")
            if loss == "softmax":
                np.savez_compressed(RES / f"test_logits_{fname}_softmax.npz", logits=z.cpu().numpy().astype(np.float32),
                                    y=yte)
        t0 = time.time()
        p, sc = knn_predict(Xtr, ytr, Xte, int(kb))
        R["test"]["knn"] = dict(metrics=metrics(yte, p), k=int(kb), fit_s=0.0, query_s=time.time() - t0)
        log(f"{fname} TEST kNN k={kb}: {R['test']['knn']['metrics']}")
        (RES / "linear_heads.json").write_text(json.dumps(out, indent=1, default=str))
    log("DONE")


if __name__ == "__main__":
    main()
