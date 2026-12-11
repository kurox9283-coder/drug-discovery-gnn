"""Molecular representations: ECFP fingerprints, molecular graphs, SMILES tokens."""
from __future__ import annotations
import re
import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .config import N_BITS, RADIUS, MAX_SMILES_LEN

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)

# ---- 1. fingerprints --------------------------------------------------------
def ecfp(smiles) -> np.ndarray:
    return np.stack([_GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]).astype(np.uint8)


def tanimoto_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A, B = A.astype(np.float32), B.astype(np.float32)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1.0)


# ---- 2. molecular graphs ----------------------------------------------------
_ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53]
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
ATOM_DIM = 33


def _onehot(x, choices):
    v = [0.0] * (len(choices) + 1)
    v[choices.index(x) if x in choices else len(choices)] = 1.0
    return v


def _atom_features(a):
    return (_onehot(a.GetAtomicNum(), _ATOMS) + _onehot(a.GetDegree(), list(range(6)))
            + _onehot(a.GetFormalCharge(), [-1, 0, 1]) + _onehot(a.GetTotalNumHs(), list(range(5)))
            + _onehot(a.GetHybridization(), _HYB)
            + [float(a.GetIsAromatic()), float(a.IsInRing())])


def mol_graph(smiles: str):
    """Atoms -> nodes (33 features), bonds -> directed edges (both directions)."""
    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    src, dst = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    ei = torch.tensor([src, dst], dtype=torch.long).reshape(2, -1)
    return x, ei


def collate_graphs(graphs, device):
    xs, eis, batch, off = [], [], [], 0
    for g, (x, ei) in enumerate(graphs):
        xs.append(x)
        eis.append(ei + off)
        batch.append(torch.full((x.shape[0],), g, dtype=torch.long))
        off += x.shape[0]
    return (torch.cat(xs).to(device), torch.cat(eis, 1).to(device),
            torch.cat(batch).to(device), len(graphs))


# ---- 3. SMILES tokens -------------------------------------------------------
_TOKEN_RE = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")


def tokenize(smiles: str):
    return _TOKEN_RE.findall(smiles)[:MAX_SMILES_LEN]


def build_vocab(smiles_list):
    toks = sorted({t for s in smiles_list for t in tokenize(s)})
    return {"<pad>": 0, "<unk>": 1, **{t: i + 2 for i, t in enumerate(toks)}}


def encode(smiles: str, vocab: dict) -> np.ndarray:
    ids = [vocab.get(t, 1) for t in tokenize(smiles)] or [1]
    return np.array(ids, dtype=np.int64)


def collate_tokens(seqs, device):
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    out = torch.zeros(len(seqs), int(lens.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.from_numpy(s)
    return out.to(device), lens
