from __future__ import annotations
import argparse, copy, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, roc_auc_score, mean_squared_error, r2_score
import joblib

from . import data as D
from . import features as F
from . import models as M
from .config import MODELS, RESULTS, N_BITS


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(Y, P, task):
    if task == "regression":
        m = ~np.isnan(Y[:, 0])
        return {"rmse": mean_squared_error(Y[m, 0], P[m, 0]) ** 0.5,
                "r2": r2_score(Y[m, 0], P[m, 0]), "spearman": spearmanr(Y[m, 0], P[m, 0])[0]}
    aucs, aps, accs, prec = [], [], [], []
    for t in range(Y.shape[1]):
        m = ~np.isnan(Y[:, t])
        y, p = Y[m, t], P[m, t]
        if len(np.unique(y)) < 2:
            continue
        aucs.append(roc_auc_score(y, p))
        aps.append(average_precision_score(y, p))
        accs.append(float(((p >= 0.5) == y).mean()))
        k = max(1, int(0.10 * len(y)))
        prec.append(float(y[np.argsort(-p)[:k]].mean()))       # hit rate in the top 10%
    return {"roc_auc": np.mean(aucs), "pr_auc": np.mean(aps),
            "accuracy": np.mean(accs), "precision_top10pct": np.mean(prec)}

def _loss_fn(task, Ytr):
    if task == "regression":
        return lambda out, y, m: nn.functional.mse_loss(out[m], y[m])
    pos = np.nansum(Ytr, 0)
    neg = np.sum(~np.isnan(Ytr), 0) - pos
    w = torch.tensor(np.clip(neg / np.maximum(pos, 1), 0.2, 20.0), dtype=torch.float32)   # class imbalance
    return lambda out, y, m: nn.functional.binary_cross_entropy_with_logits(
        out, y, weight=None, pos_weight=w.to(out.device), reduction="none")[m].mean()

@torch.no_grad()
def predict_neural(kind, model, items, task, device, bs=256):
    model.eval()
    n = len(items)
    out = []
    for i in range(0, n, bs):
        chunk = M.take(items, np.arange(i, min(i + bs, n)))
        o = M.forward_batch(kind, model, chunk, device)
        out.append((o if task == "regression" else torch.sigmoid(o)).cpu().numpy())
    return np.concatenate(out)

def train_neural(kind, tr_items, Ytr, va_items, Yva, task, device, vocab=None,
                 epochs=40, patience=8, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = M.build_model(kind, Ytr.shape[1], vocab).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = _loss_fn(task, Ytr)
    bs = 128 if kind == "dnn" else 64
    Yt = torch.tensor(np.nan_to_num(Ytr), dtype=torch.float32)
    Mt = torch.tensor(~np.isnan(Ytr))
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(Ytr))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            if len(idx) < 2:
                continue
            out = M.forward_batch(kind, model, M.take(tr_items, idx), device)
            loss = loss_fn(out, Yt[idx].to(device), Mt[idx].to(device))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        met = evaluate(Yva, predict_neural(kind, model, va_items, task, device), task)
        score = met["rmse"] if task == "regression" else -met["roc_auc"]       # lower = better
        if score < best - 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model

def train_rf(Xtr, Ytr, task, seed=0):
    models = []
    for t in range(Ytr.shape[1]):
        m = ~np.isnan(Ytr[:, t])
        if task == "regression":
            rf = RandomForestRegressor(300, max_features="sqrt", n_jobs=-1, random_state=seed)
        else:
            rf = RandomForestClassifier(300, max_features="sqrt", class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=seed)
        models.append(rf.fit(Xtr[m], Ytr[m, t]) if len(np.unique(Ytr[m, t])) > 1 or task == "regression" else None)
    return models


def predict_rf(models, X, task):
    cols = []
    for rf in models:
        if rf is None:
            cols.append(np.full(len(X), 0.5))
        elif task == "regression":
            cols.append(rf.predict(X))
        else:
            cols.append(rf.predict_proba(X)[:, list(rf.classes_).index(1.0)] if 1.0 in rf.classes_ else np.zeros(len(X)))
    return np.stack(cols, 1)

def run_experiment(dataset, task="classification", model_kinds=("rf", "dnn", "gcn", "rnn"),
                   splits=("random", "scaffold"), seeds=1, epochs=40, save=True, log=print):
    ds = D.load_dataset(dataset, task)
    device = pick_device()
    log(f"== {ds.name}: {len(ds)} molecules, {len(ds.tasks)} task(s), task={task}, device={device}")
    vocab = F.build_vocab(ds.smiles)
    reps = {k: M.prepare_inputs("dnn" if k == "rf" else k, ds.smiles, vocab) for k in model_kinds}
    rows, roc_store, saved = [], {}, {}

    for split in splits:
        for seed in range(seeds):
            tr, va, te = D.make_split(ds, split, seed)
            D.check_no_overlap(ds, tr, va, te, split)
            Y = ds.Y.copy()
            mu = sd = 0.0
            if task == "regression":
                mu, sd = np.nanmean(Y[tr]), np.nanstd(Y[tr])
                Y = (Y - mu) / sd
            for kind in model_kinds:
                t0 = time.time()
                items = reps[kind]
                if kind == "rf":
                    mdl = train_rf(M.take(items, tr), Y[tr], task, seed)
                    P = predict_rf(mdl, M.take(items, te), task)
                else:
                    mdl = train_neural(kind, M.take(items, tr), Y[tr], M.take(items, va), Y[va],
                                       task, device, vocab, epochs=epochs, seed=seed)
                    P = predict_neural(kind, mdl, M.take(items, te), task, device)
                if task == "regression":
                    P = P * sd + mu
                met = evaluate(ds.Y[te], P, task)
                rows.append({"dataset": ds.name, "task": task, "split": split, "model": kind,
                             "seed": seed, "n_train": len(tr), "n_test": len(te),
                             "train_seconds": round(time.time() - t0, 1), **met})
                log(f"  [{split:8s} seed {seed}] {kind:4s} " +
                    " ".join(f"{k}={v:.3f}" for k, v in met.items()) + f"  ({rows[-1]['train_seconds']}s)")
                if split == "scaffold" and seed == 0:
                    roc_store[kind] = (ds.Y[te], P)
                    saved[kind] = (mdl, met, (tr, va, te), (mu, sd))

    res = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / f"{ds.name}_{task}_metrics.csv", index=False)
    if save and saved:
        save_deployable(ds, task, saved, vocab)
    return res, roc_store

def save_deployable(ds, task, saved, vocab):
    MODELS.mkdir(exist_ok=True)
    any_split = next(iter(saved.values()))[2]
    tr = any_split[0]
    meta = {"dataset": ds.name, "task": task, "tasks": ds.tasks, "kind": ds.kind,
            "vocab": vocab, "models": {}, "n_train": int(len(tr)), "source_file": ds.source, "n_molecules": len(ds),
            "trained_utc": time.strftime("%Y-%m-%d %H:%M")}
    for kind, (mdl, met, _, (mu, sd)) in saved.items():
        path = MODELS / f"{ds.name}_{task}_{kind}.{'joblib' if kind == 'rf' else 'pt'}"
        if kind == "rf":
            joblib.dump(mdl, path)
        else:
            torch.save(mdl.state_dict(), path)
        meta["models"][kind] = {"file": path.name, "scaffold_test": {k: float(v) for k, v in met.items()},
                                "mu": float(mu), "sd": float(sd)}
    fp = F.ecfp([ds.smiles[i] for i in tr])
    np.savez_compressed(MODELS / f"{ds.name}_{task}_ref.npz", fps=np.packbits(fp, axis=1),
                        Y=np.nan_to_num(ds.Y[tr], nan=-1.0))
    (MODELS / f"{ds.name}_{task}_meta.json").write_text(json.dumps(meta, indent=1))

def make_plots(res: pd.DataFrame, roc_store, ds_name, task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metric = "rmse" if task == "regression" else "roc_auc"
    colors = {"rf": "#5b6770", "dnn": "#0b6e7f", "gcn": "#c27c0e", "rnn": "#7a4e9c"}
    agg = res.groupby(["split", "model"])[metric].agg(["mean", "std"]).fillna(0).reset_index()
    splits = list(dict.fromkeys(res.split))
    kinds = [k for k in M.LABELS if k in set(res.model)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    w = 0.8 / len(kinds)
    for j, k in enumerate(kinds):
        sub = agg[agg.model == k].set_index("split").reindex(splits)
        ax.bar(np.arange(len(splits)) + j * w - 0.4 + w / 2, sub["mean"], w, yerr=sub["std"],
               color=colors[k], label=M.LABELS[k], capsize=2)
    ax.set_xticks(range(len(splits)), [s.capitalize() + " split" for s in splits])
    ax.set_ylabel("Test " + ("RMSE (lower is better)" if task == "regression" else "ROC-AUC"))
    if task != "regression":
        ax.axhline(0.5, color="k", lw=0.8, ls=":")
        ax.set_ylim(0.4, 1.0)
    ax.set_title(f"{ds_name}: performance drops when the test set is chemically different")
    ax.title.set_fontsize(10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{ds_name}_{task}_generalization_gap.png")
    plt.close(fig)

    if task == "classification" and roc_store:
        from sklearn.metrics import roc_curve
        fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=160)
        for k, (Y, P) in roc_store.items():
            m = ~np.isnan(Y)
            fpr, tpr, _ = roc_curve(Y[m], P[m])
            ax.plot(fpr, tpr, color=colors[k], label=M.LABELS[k])
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
        ax.set_title(f"{ds_name}: ROC curves (scaffold-split test set)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(RESULTS / f"{ds_name}_{task}_roc.png")
        plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", default="classification", choices=["classification", "regression"])
    ap.add_argument("--models", nargs="+", default=["rf", "dnn", "gcn", "rnn"])
    ap.add_argument("--splits", nargs="+", default=["random", "scaffold"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--fast", action="store_true", help="12 epochs, for a quick demo")
    a = ap.parse_args()
    res, roc = run_experiment(a.dataset, a.task, a.models, a.splits, a.seeds,
                              12 if a.fast else a.epochs)
    make_plots(res, roc, a.dataset.upper(), a.task)
    print("\nSaved results to results/ and deployable models to models/")

if __name__ == "__main__":
    main()
