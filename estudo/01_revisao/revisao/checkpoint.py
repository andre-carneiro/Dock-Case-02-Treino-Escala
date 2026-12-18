"""Checkpoint completo para a mesma topologia de CPU, sem serializar objetos de modelo."""
import hashlib
import random

import numpy as np
import torch
import torch.distributed as dist


def identidade(args):
    """Impede que uma retomada combine blocos ou configurações incompatíveis."""
    digest = hashlib.sha256()
    for nome in ("indice.csv", "preparo.json", "X.npy", "lengths.npy"):
        with (args.dados / nome).open("rb") as arquivo:
            for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
                digest.update(bloco)
    return {"sha256": digest.hexdigest(), "nproc": args.nproc, "lote": args.lote,
            "seed": args.seed, "threads": args.threads, "versao": args.versao}


def salvar(destino, modelo, opt, passo, contexto, percurso):
    # Representar o array NumPy por uma lista permite carregar com weights_only=True.
    nome, chaves, pos, gauss, cache = np.random.get_state()
    estado = {"torch": torch.get_rng_state(), "python": random.getstate(),
              "numpy": (nome, chaves.tolist(), pos, gauss, cache), "percurso": percurso}
    estados = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(estado, estados, dst=0)
    if dist.get_rank() == 0:
        temporario = destino.with_suffix(".tmp")
        torch.save({"modelo": modelo.state_dict(), "adam": opt.state_dict(),
                    "passo": passo, "config": contexto, "ranks": estados}, temporario)
        temporario.replace(destino)
    dist.barrier()


def restaurar(arquivo, modelo, opt, contexto):
    ckpt = torch.load(arquivo, map_location="cpu", weights_only=True)
    if contexto != ckpt["config"]:
        raise ValueError("Dados ou configuração incompatíveis com o checkpoint")
    modelo.load_state_dict(ckpt["modelo"])
    opt.load_state_dict(ckpt["adam"])
    estado = ckpt["ranks"][dist.get_rank()]
    random.setstate(estado["python"])
    np.random.set_state(estado["numpy"])
    torch.set_rng_state(estado["torch"])
    return ckpt["passo"], estado["percurso"]
