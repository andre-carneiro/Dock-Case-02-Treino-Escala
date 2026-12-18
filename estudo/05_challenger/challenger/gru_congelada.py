"""Score the day-150 GRU (trained on cuts 60/90 only) on both test cuts, 150 and 180.

Scenario B of the comparison: the model that could exist on day 150 is frozen and used
until day 180. No training happens here. The script
1. rebuilds the sequences with the same preparation as revisao.preparo for day 150
   (training cuts 60/90, value normalisation fitted up to day 90), adding cut 180 to the test;
2. checks that the cut-150 rows are identical to the published day-150 blocks;
3. loads the saved T150 weights and scores both cuts;
4. checks that the cut-150 scores reproduce the published T150 predictions.
Writes a new folder and never touches existing runs.
"""
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
import caminho
caminho.ativar()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from comum import carregar
from experimentos import RAIZ
from revisao import preparo
from treino import Modelo

TREINO, TESTE = [60, 90], [150, 180]


def sequencias_150_180(dados):
    original = preparo.cortes
    # Same rule as day 150 (only mature labels in training), with cut 180 added to the test.
    preparo.cortes = lambda dia: (TREINO, TESTE)
    try:
        return preparo.sequencias(*carregar(dados), dia=150)
    finally:
        preparo.cortes = original


@torch.inference_mode()
def pontuar(pesos, x, lengths):
    modelo = Modelo()
    modelo.load_state_dict(torch.load(pesos, map_location="cpu", weights_only=True)["modelo"])
    modelo.eval()
    scores = [modelo(x[i:i + 256], lengths[i:i + 256]) for i in range(0, len(x), 256)]
    return torch.cat(scores).numpy()


def main(base, saida):
    if saida.exists():
        raise FileExistsError(f"{saida} já existe; use uma pasta nova")
    torch.set_num_threads(1)
    indice, x, lengths, meta = sequencias_150_180(base / "dados")
    ref_meta = json.loads((base / "blocos_150/preparo.json").read_text())
    for chave in ("media_log_valor_treino", "desvio_log_valor_treino", "train_cuts"):
        if meta[chave] != ref_meta[chave]:
            raise ValueError(f"Preparo diferente do T150 em {chave}")

    # Cut-150 rows must match the blocks the T150 model was evaluated on.
    ref_ix = pd.read_csv(base / "blocos_150/indice.csv")
    ref_x = np.load(base / "blocos_150/X.npy")
    ref_len = np.load(base / "blocos_150/lengths.npy")
    novo = indice.loc[indice.corte == 150, ["i", "entity_id"]]
    antigo = ref_ix.loc[ref_ix.corte == 150, ["i", "entity_id"]]
    if not (novo.entity_id.to_numpy() == antigo.entity_id.to_numpy()).all():
        raise ValueError("Ordem dos pares do corte 150 mudou")
    if not (np.array_equal(x[novo.i], ref_x[antigo.i]) and np.array_equal(lengths[novo.i], ref_len[antigo.i])):
        raise ValueError("Sequências do corte 150 diferem dos blocos publicados")

    teste = indice.loc[indice.split == "teste"].reset_index(drop=True)
    linhas = teste.i.to_numpy()
    teste["score"] = pontuar(base / "T150/ckpt.pt", torch.from_numpy(x[linhas]),
                             torch.from_numpy(lengths[linhas]))

    ref = pd.read_csv(base / "T150/previsoes.csv")
    junto = teste.loc[teste.corte == 150].merge(ref, on=["entity_id", "corte", "y"], suffixes=("", "_ref"))
    if len(junto) != len(ref) or not np.allclose(junto.score, junto.score_ref, atol=1e-5):
        raise ValueError("Escores do corte 150 não reproduzem o T150 publicado")

    resumo = {"treino": TREINO, "teste": TESTE, "pesos": "T150/ckpt.pt",
              "normalizacao": {k: meta[k] for k in ("media_log_valor_treino", "desvio_log_valor_treino")},
              "diferenca_max_150": float((junto.score - junto.score_ref).abs().max()),
              "ap": float(average_precision_score(teste.y, teste.score)), "cortes": {}}
    for c, g in teste.groupby("corte"):
        resumo["cortes"][int(c)] = {"n": len(g), "positivos": int(g.y.sum()), "prevalencia": float(g.y.mean()),
                                    "ap": float(average_precision_score(g.y, g.score))}
    saida.mkdir(parents=True)
    teste.drop(columns="i").to_csv(saida / "previsoes.csv", index=False)
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/v1")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/gru_t150_150_180")
    args = cli.parse_args()
    main(args.base.resolve(), args.saida.resolve())
