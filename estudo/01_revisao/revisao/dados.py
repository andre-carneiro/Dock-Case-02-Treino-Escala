"""A mesma interface por lote para a leitura original e a leitura em memória."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DistributedSampler, default_collate

from treino import DS


class Dados:
    def __init__(self, pasta: Path, split: str, blocos: bool):
        self.original = None
        if not blocos:
            self.original = DS(pasta, split)
            self.ix = self.original.ix
            return

        indice = pd.read_csv(pasta / "indice.csv")
        self.ix = indice.loc[indice.split == split].reset_index(drop=True)
        linhas = self.ix.i.to_numpy()
        # Copiar só o split usado neste processo. Nada é modificado no bloco mapeado.
        self.x = torch.from_numpy(np.load(pasta / "X.npy", mmap_mode="r")[linhas])
        self.lengths = torch.from_numpy(np.load(pasta / "lengths.npy", mmap_mode="r")[linhas])
        self.y = torch.tensor(self.ix.y.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.ix)

    def lote(self, indices):
        if self.original is not None:
            return default_collate([self.original[i] for i in indices])
        # index_select evita construir e empilhar um tensor por amostra.
        ids = torch.as_tensor(indices, dtype=torch.long)
        return tuple(t.index_select(0, ids) for t in (self.x, self.lengths, self.y))


def lotes(dados, rank, nproc, seed, epoca, tamanho, *, particionar=True):
    """A mesma permutação global em todos os ranks; R1 simula o shuffle independente."""
    sampler = DistributedSampler(
        dados, num_replicas=nproc if particionar else 1, rank=rank if particionar else 0,
        seed=seed if particionar else seed + rank * 1_000_000, drop_last=False,
    )
    sampler.set_epoch(epoca)
    return BatchSampler(sampler, batch_size=tamanho, drop_last=False)
