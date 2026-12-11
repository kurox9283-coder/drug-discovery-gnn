"""Inference, screening and candidate ranking (used by the web app and by scripts)."""
from __future__ import annotations
import json
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski
from rdkit.Chem.MolStandardize import rdMolStandardize

from . import features as F
from . import models as M
from . import train as T
from .config import MODELS, N_BITS, ACTIVE_THRESHOLD_PCHEMBL

_chooser, _uncharger = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()


def standardize(smiles: str):
    """Same cleaning as training: largest fragment, neutralised, canonical SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        return Chem.MolToSmiles(_uncharger.uncharge(_chooser.choose(mol)))
    except Exception:
        return None


def list_bundles():
    """Datasets with trained models available in models/."""
    out = {}
    for p in sorted(MODELS.glob("*_meta.json")):
        meta = json.loads(p.read_text())
        out[f"{meta['dataset']}_{meta['task']}"] = meta
    return out


class Bundle:
    def __init__(self, key: str):
        self.meta = list_bundles()[key]
        self.key = key
        self.task = self.meta["task"]
        self.tasks = self.meta["tasks"]
        ref = np.load(MODELS / f"{key}_ref.npz")
        self.ref_fps = np.unpackbits(ref["fps"], axis=1)[:, :N_BITS]
        Y = ref["Y"]
        if self.meta["kind"] == "chembl":
            act = (Y[:, 0] >= ACTIVE_THRESHOLD_PCHEMBL) if self.task == "regression" else (Y[:, 0] == 1)
            self.ref_fps = self.ref_fps[act] if act.sum() > 0 else self.ref_fps
        self._cache = {}

    @property
    def model_kinds(self):
        return list(self.meta["models"])

    def _load(self, kind):
        if kind in self._cache:
            return self._cache[kind]
        info = self.meta["models"][kind]
        path = MODELS / info["file"]
        if kind == "rf":
            mdl = joblib.load(path)
        else:
            mdl = M.build_model(kind, len(self.tasks), self.meta["vocab"])
            mdl.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            mdl.eval()
        self._cache[kind] = mdl
        return mdl

    def predict(self, kind, smiles):
        """Returns (n, n_tasks): P(active)/P(toxic) for classification, pChEMBL for regression."""
        info = self.meta["models"][kind]
        mdl = self._load(kind)
        items = M.prepare_inputs("dnn" if kind == "rf" else kind, smiles, self.meta["vocab"])
        if kind == "rf":
            return T.predict_rf(mdl, items, self.task) * (info["sd"] if self.task == "regression" else 1) \
                + (info["mu"] if self.task == "regression" else 0)
        P = T.predict_neural(kind, mdl, items, self.task, torch.device("cpu"))
        return P * info["sd"] + info["mu"] if self.task == "regression" else P

    def similarity(self, smiles):
        """Max Tanimoto similarity to the reference set (training actives, or the whole
        training set for Tox21). Low similarity = the model is extrapolating."""
        return F.tanimoto_matrix(F.ecfp(smiles), self.ref_fps).max(1)


def properties(smiles: str) -> dict:
    m = Chem.MolFromSmiles(smiles)
    mw, logp = Descriptors.MolWt(m), Crippen.MolLogP(m)
    hbd, hba = Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m)
    viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    return {"MW": round(mw, 1), "logP": round(logp, 2), "HBD": hbd, "HBA": hba, "Ro5 violations": viol}


def domain_label(sim: float) -> str:
    return "In domain" if sim >= 0.40 else ("Borderline" if sim >= 0.30 else "Outside domain")


def screen(raw_smiles, names=None, bio_key=None, bio_model="rf", tox_key=None, tox_model="rf"):
    """Rank candidates.
    - bioactivity bundle: rank by predicted probability of being active (or predicted pChEMBL).
    - toxicity bundle (optional): adds a toxicity-risk score (max probability over the Tox21 assays)
      and a combined score = P(active) x (1 - toxicity risk). The combined score is a transparent
      heuristic for prioritisation, not a validated safety model.
    Returns (ranked DataFrame, list of invalid inputs)."""
    names = names or [f"cand_{i + 1}" for i in range(len(raw_smiles))]
    rows, invalid = [], []
    for nm, raw in zip(names, raw_smiles):
        std = standardize(raw)
        (rows if std else invalid).append((nm, std) if std else (nm, raw))
    if not rows:
        return pd.DataFrame(), invalid
    nm_list, smi = zip(*rows)
    smi = list(smi)
    df = pd.DataFrame({"name": nm_list, "smiles": smi})

    score = None
    if bio_key:
        b = Bundle(bio_key)
        P = b.predict(bio_model, smi)[:, 0]
        if b.task == "regression":
            df["predicted_pChEMBL"] = P.round(2)
            score = (P - P.min()) / (np.ptp(P) + 1e-9)
        else:
            df["P(active)"] = P.round(3)
            score = P
        sim = b.similarity(smi)
        df["similarity_to_actives"] = sim.round(2)
        df["domain"] = [domain_label(s) for s in sim]
    if tox_key:
        tb = Bundle(tox_key)
        PT = tb.predict(tox_model, smi)
        df["toxicity_risk"] = PT.max(1).round(3)
        df["top_tox_assay"] = [tb.tasks[i] for i in PT.argmax(1)]
        if score is None:
            score = 1 - PT.max(1)
        else:
            df["combined_score"] = (score * (1 - PT.max(1))).round(3)
            score = score * (1 - PT.max(1))
    props = pd.DataFrame([properties(s) for s in smi])
    df = pd.concat([df, props], axis=1)
    df["_score"] = score if score is not None else 0.0
    df = df.sort_values("_score", ascending=False).drop(columns="_score").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df, invalid
