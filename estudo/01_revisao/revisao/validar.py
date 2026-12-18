"""Verificações de integração sobre os arquivos reais, fora dos tempos de treino."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def validar_dados(base):
    referencia, novo = base / "shards", base / "blocos"
    indice = pd.read_csv(novo / "indice.csv")
    pd.testing.assert_frame_equal(indice, pd.read_csv(referencia / "indice.csv"))
    x = np.load(novo / "X.npy", mmap_mode="r")
    lengths = np.load(novo / "lengths.npy")
    if len(x) != len(indice) or len(lengths) != len(indice):
        raise ValueError("Tamanhos inconsistentes")
    for linha in indice.itertuples(index=False):
        i = linha.i
        with np.load(referencia / f"s{i}.npz") as antigo:
            np.testing.assert_array_equal(x[i], antigo["X"], err_msg=f"amostra {i}")
            np.testing.assert_equal(lengths[i], antigo["length"].item())
            np.testing.assert_equal(linha.y, antigo["y"].item())
            np.testing.assert_array_equal(np.arange(x.shape[1]) < lengths[i], antigo["mask"])
    return {"amostras_identicas": len(indice), "campos": ["indice", "X", "length", "y", "mask"]}


def validar_treinos(base, sufixo):
    """Tolerância zero para esta versão, no mesmo ambiente CPU e topologia."""
    nomes = [f"{v}{sufixo}" for v in ("R2", "R3", "R4")]
    if not sufixo:
        nomes.append("retomado")
    referencia = base / nomes[0]
    pesos = torch.load(referencia / "ckpt.pt", weights_only=True)
    pred = pd.read_csv(referencia / "previsoes.csv")

    def trajetorias(pasta):
        ranks = json.loads((pasta / "treino.json").read_text())["ranks"]
        return [r["percurso_sha256"] for r in ranks]

    for nome in nomes[1:]:
        pasta = base / nome
        ckpt = torch.load(pasta / "ckpt.pt", weights_only=True)
        torch.testing.assert_close(pesos, ckpt.get("modelo", ckpt), rtol=0, atol=0)
        pd.testing.assert_frame_equal(pred, pd.read_csv(pasta / "previsoes.csv"), check_exact=True)
        if trajetorias(pasta) != trajetorias(referencia):
            raise ValueError(f"Ordem dos lotes divergente em {nome}")
    if not sufixo:
        continuo = torch.load(base / "R4" / "ckpt.pt", weights_only=True)
        torch.testing.assert_close(continuo["adam"], ckpt["adam"], rtol=0, atol=0)
        if continuo["passo"] != ckpt["passo"]:
            raise ValueError("Passo final divergente")
    return {"iguais": nomes, "comparados": ["pesos", "previsoes", "percurso"],
            "adam_retomado_identico": True if not sufixo else None}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("etapa", choices=["dados", "treinos"])
    cli.add_argument("--base", type=Path, default=Path(".."))
    cli.add_argument("--sufixo", default="")
    args = cli.parse_args()
    if args.etapa == "dados":
        resultado = validar_dados(args.base)
    else:
        resultado = validar_treinos(args.base, args.sufixo)
    print(json.dumps(resultado, ensure_ascii=False))
