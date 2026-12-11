"""Neural architectures from the project synopsis: DNN (fingerprints), GCN (graphs),
GRU/RNN (SMILES). Plus the factory that pairs each model with its input representation."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from . import features as F


class FingerprintDNN(nn.Module):
    def __init__(self, n_tasks, n_bits=F.N_BITS, hidden=(512, 128), dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_bits, hidden[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden[1], n_tasks))

    def forward(self, x):
        return self.net(x)


class GCN(nn.Module):
    """Graph convolution (Kipf & Welling style symmetric normalisation) with residual
    connections, followed by mean+max readout."""
    def __init__(self, n_tasks, in_dim=F.ATOM_DIM, hidden=128, depth=3, dropout=0.2):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_tasks))

    def forward(self, x, ei, batch, n_graphs):
        h = torch.relu(self.inp(x))
        src, dst = ei[0], ei[1]
        deg = torch.ones(x.shape[0], device=x.device).index_add_(
            0, dst, torch.ones(dst.shape[0], device=x.device))          # +1 = self loop
        norm = (deg[src] * deg[dst]).rsqrt()[:, None]
        for lin, ln in zip(self.lins, self.norms):
            agg = torch.zeros_like(h).index_add_(0, dst, h[src] * norm) + h / deg[:, None]
            h = h + self.drop(torch.relu(ln(lin(agg))))
        cnt = torch.zeros(n_graphs, device=x.device).index_add_(
            0, batch, torch.ones(batch.shape[0], device=x.device)).clamp(min=1)
        mean = torch.zeros(n_graphs, h.shape[1], device=x.device).index_add_(0, batch, h) / cnt[:, None]
        mx = torch.full((n_graphs, h.shape[1]), -1e9, device=x.device).scatter_reduce(
            0, batch[:, None].expand(-1, h.shape[1]), h, reduce="amax", include_self=False)
        return self.head(torch.cat([mean, mx], dim=1))


class SmilesGRU(nn.Module):
    def __init__(self, n_tasks, vocab_size, emb=64, hidden=128, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_tasks))

    def forward(self, tokens, lens):
        packed = pack_padded_sequence(self.emb(tokens), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        return self.head(torch.cat([h_n[-2], h_n[-1]], dim=1))


NEURAL = ("dnn", "gcn", "rnn")
LABELS = {"rf": "Random forest (ECFP4)", "dnn": "DNN (ECFP4)", "gcn": "GCN (graph)", "rnn": "GRU (SMILES)"}

def build_model(kind, n_tasks, vocab=None):
    if kind == "dnn":
        return FingerprintDNN(n_tasks)
    if kind == "gcn":
        return GCN(n_tasks)
    if kind == "rnn":
        return SmilesGRU(n_tasks, len(vocab))
    raise ValueError(kind)


def prepare_inputs(kind, smiles, vocab=None):
    """Pre-compute the representation each model consumes (done once per dataset)."""
    if kind in ("dnn", "rf"):
        return F.ecfp(smiles)
    if kind == "gcn":
        return [F.mol_graph(s) for s in smiles]
    if kind == "rnn":
        return [F.encode(s, vocab) for s in smiles]
    raise ValueError(kind)


def take(items, idx):
    return items[idx] if isinstance(items, np.ndarray) else [items[i] for i in idx]


def forward_batch(kind, model, items, device):
    if kind == "dnn":
        return model(torch.from_numpy(items.astype(np.float32)).to(device))
    if kind == "gcn":
        return model(*F.collate_graphs(items, device))
    if kind == "rnn":
        return model(*F.collate_tokens(items, device))
    raise ValueError(kind)
