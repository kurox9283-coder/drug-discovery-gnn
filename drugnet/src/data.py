"""Dataset loading and train/validation/test splitting.

Datasets
  * ChEMBL targets  (data/chembl/<TARGET>_clean.csv): one row per unique molecule with
    median pChEMBL, earliest publication year and a binary `active` label.
  * Tox21           (data/tox21/tox21.csv[.gz]): 12 binary toxicity assays (multi-task,
    labels may be missing). A 500-molecule sample is bundled for testing the pipeline.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from .config import DATA, TOX21_TASKS

RDLogger.DisableLog("rdApp.*")


@dataclass
class Dataset:
    name: str
    kind: str                  # "chembl" or "tox21"
    smiles: list
    Y: np.ndarray              # (n, n_tasks); NaN = missing label
    tasks: list
    years: np.ndarray | None = None
    pchembl: np.ndarray | None = None
    source: str = ""

    def __len__(self):
        return len(self.smiles)

def available_datasets():
    names = sorted(p.stem.replace("_clean", "") for p in (DATA / "chembl").glob("*_clean.csv"))
    if list((DATA / "tox21").glob("*.csv*")):
        names.append("TOX21")
    return names


def _valid_mask(smiles):
    return np.array([Chem.MolFromSmiles(s) is not None for s in smiles])


def load_dataset(name: str, task: str = "classification") -> Dataset:
    name = name.upper()
    if name == "TOX21":
        if task != "classification":
            raise ValueError("Tox21 is a classification dataset")
        files = sorted((DATA / "tox21").glob("tox21.csv*")) or sorted((DATA / "tox21").glob("*.csv*"))
        if not files:
            raise FileNotFoundError("No Tox21 file in data/tox21. Run: python -m src.download_tox21")
        df = pd.read_csv(files[0])
        scol = next(c for c in df.columns if c.lower() == "smiles")
        tasks = [t for t in TOX21_TASKS if t in df.columns]
        keep = _valid_mask(df[scol])
        df = df[keep].reset_index(drop=True)
        return Dataset("TOX21", "tox21", df[scol].tolist(), df[tasks].to_numpy(float), tasks, source=files[0].name)

    path = DATA / "chembl" / f"{name}_clean.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Available: {available_datasets()}")
    df = pd.read_csv(path)
    keep = _valid_mask(df.std_smiles)
    df = df[keep].reset_index(drop=True)
    if task == "classification":
        Y, tasks = df[["active"]].to_numpy(float), [f"{name}_active"]
    else:
        Y, tasks = df[["pchembl"]].to_numpy(float), [f"{name}_pChEMBL"]
    return Dataset(name, "chembl", df.std_smiles.tolist(), Y, tasks,
                   years=df.year.to_numpy(float), pchembl=df.pchembl.to_numpy(float), source=path.name)


# ---------------------------------------------------------------- splits ----
def murcko(smiles: str) -> str:
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smiles))
    except Exception:
        sc = ""
    return sc or "acyclic"


def random_split(n, seed=0, frac=(0.8, 0.1, 0.1)):
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


def scaffold_split(smiles, frac=(0.8, 0.1, 0.1)):
    """Bemis-Murcko scaffold split: no scaffold is shared between train/val/test.
    Largest scaffold groups go to train, rare ones to test (a harder, realistic test)."""
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko(s)].append(i)
    ordered = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n = len(smiles)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    tr, va, te = [], [], []
    for g in ordered:
        if len(tr) + len(g) <= n_tr:
            tr += g
        elif len(va) + len(g) <= n_va:
            va += g
        else:
            te += g
    return np.array(tr), np.array(va), np.array(te)


def temporal_split(years, frac=(0.8, 0.1, 0.1)):
    """Train on earlier compounds, test on the most recent ones (ChEMBL only)."""
    order = np.argsort(years, kind="stable")
    n = len(order)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return order[:a], order[a:b], order[b:]


def make_split(ds: Dataset, kind: str, seed: int = 0):
    if kind == "random":
        return random_split(len(ds), seed)
    if kind == "scaffold":
        return scaffold_split(ds.smiles)
    if kind == "temporal":
        if ds.years is None:
            raise ValueError("temporal split needs publication years (ChEMBL datasets only)")
        return temporal_split(ds.years)
    raise ValueError(kind)


def check_no_overlap(ds, tr, va, te, kind):
    """Sanity check used by the trainer: split indices must be disjoint, and
    scaffold splits must not share a scaffold between train and test."""
    assert not (set(tr) & set(te)) and not (set(tr) & set(va)) and not (set(va) & set(te))
    if kind == "scaffold":
        s_tr = {murcko(ds.smiles[i]) for i in tr}
        s_te = {murcko(ds.smiles[i]) for i in te}
        assert not (s_tr & s_te), "scaffold leakage between train and test"
