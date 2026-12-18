"""Treino distribuido em CPU (gloo) sobre os shards.

Uso: python treino.py --dados shards --nproc 2 --passos 300
A implementacao inicial preserva oportunidades intencionais de melhoria ligadas a
I/O, distribuicao do dataset, profiling e recuperacao de falhas.
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader


class DS(Dataset):
    def __init__(self, pasta, split):
        ix = pd.read_csv(f"{pasta}/indice.csv")
        self.pasta = pasta
        self.ix = ix.loc[ix.split == split].reset_index(drop=True)

    def __len__(self):
        return len(self.ix)

    def __getitem__(self, k):
        with np.load(f"{self.pasta}/s{self.ix.i[k]}.npz") as d:
            x = torch.from_numpy(d["X"].copy())
            length = torch.tensor(int(d["length"]), dtype=torch.long)
            y = torch.tensor(float(d["y"]), dtype=torch.float32)
        return x, length, y


class Modelo(nn.Module):
    def __init__(self, f=5, h=64):
        super().__init__()
        self.rnn = nn.GRU(f, h, batch_first=True)
        self.out = nn.Linear(h, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        return self.out(h[-1]).squeeze(-1)


def avaliar(modelo, dataset, batch_size=256):
    modelo.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            batch = [dataset[k] for k in range(i, min(i + batch_size, len(dataset)))]
            x = torch.stack([b[0] for b in batch])
            lengths = torch.stack([b[1] for b in batch])
            scores.append(modelo(x, lengths))
    return torch.cat(scores).cpu().numpy()


def worker(rank, args):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    dist.init_process_group("gloo", rank=rank, world_size=args.nproc)
    model = nn.parallel.DistributedDataParallel(Modelo())
    opt = torch.optim.Adam(model.parameters(), 1e-2)

    # Deliberadamente simples: parte do case e diagnosticar distribuicao e I/O.
    dl = DataLoader(DS(args.dados, "treino"), batch_size=64, shuffle=True, num_workers=0)
    passo, perdas = 0, []
    while passo < args.passos:
        for x, lengths, y in dl:
            loss = nn.functional.binary_cross_entropy_with_logits(model(x, lengths), y)
            loss.backward()
            opt.step()
            opt.zero_grad()
            perdas.append(loss.item())
            passo += 1
            if passo % 50 == 0 and rank == 0:
                # Checkpoint propositalmente minimo; recuperacao robusta faz parte do case.
                torch.save(model.module.state_dict(), "ckpt.pt")
                print("passo", passo, "perda", np.mean(perdas[-50:]), flush=True)
            if passo >= args.passos:
                break

    dist.barrier()
    if rank == 0:
        teste = DS(args.dados, "teste")
        scores = avaliar(model.module, teste)
        from sklearn.metrics import average_precision_score
        print("PR-AUC teste", average_precision_score(teste.ix.y, scores))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dados", default="shards")
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--passos", type=int, default=300)
    a = p.parse_args()
    mp.spawn(worker, args=(a,), nprocs=a.nproc)
