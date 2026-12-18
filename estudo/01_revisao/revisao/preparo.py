"""Constrói blocos por (entidade, corte), mantendo a semântica de prep_pipeline.py."""
import argparse
import json
from pathlib import Path

import numpy as np

from comum import ATRASO_MAX, JANELA, amostras, carregar
from prep_pipeline import L, TEST_CUTS, TRAIN_CUTS


def cortes(dia):
    """Sem dia: reprodução retrospectiva. Com dia: somente rótulos maduros."""
    if dia is None:
        return sorted(TRAIN_CUTS), sorted(TEST_CUTS)
    treino = sorted(c for c in TRAIN_CUTS if c + JANELA + ATRASO_MAX <= dia)
    if dia not in TEST_CUTS or not treino:
        raise ValueError(f"Dia de avaliação inválido: {dia}")
    return treino, [dia]


def sequencias(eventos, rotulos, dia=None):
    treino, teste = cortes(dia)
    indice = amostras(eventos, rotulos, treino + teste)
    indice = indice.sort_values(["corte", "entity_id"]).reset_index(drop=True)
    indice.insert(0, "i", np.arange(len(indice)))
    indice["split"] = np.where(indice.corte.isin(treino), "treino", "teste")
    if dia is not None and (indice.loc[indice.split == "treino", "rotulo_disponivel_em"] > dia).any():
        raise ValueError("Treino com rótulos imaturos")

    ev = eventos.merge(rotulos, on=["event_id", "entity_id"], how="left", validate="one_to_one")
    lv = np.log(ev.valor.clip(lower=1e-8))
    referencia = lv[ev.ts <= max(treino)]
    media, desvio = float(referencia.mean()), float(referencia.std())
    if not np.isfinite(desvio) or desvio <= 0:
        desvio = 1.0
    ev["lv"] = (lv - media) / desvio
    ev = ev.sort_values(["entity_id", "ts"])
    ts = ev.ts.to_numpy()
    atributos = np.column_stack((ev.lv, ev.canal, ev.mcc / 60)).astype(np.float32)
    confirmacao = np.where(ev.is_fraud == 1, ev.ts_confirmacao, np.inf)

    # Uma ordenação, uma busca binária por amostra; sem filtrar DataFrames no laço.
    limites = {}
    inicio = 0
    for entidade, tamanho in ev.groupby("entity_id", sort=False).size().items():
        limites[entidade] = (inicio, inicio + tamanho)
        inicio += tamanho

    x = np.zeros((len(indice), L, 5), dtype=np.float32)
    lengths = np.empty(len(indice), dtype=np.int64)
    for linha in indice.itertuples(index=False):
        i, c = linha.i, linha.corte
        primeiro, ultimo = limites[linha.entity_id]
        fim = primeiro + ts[primeiro:ultimo].searchsorted(c, side="right")
        ini = max(primeiro, fim - L)
        n = fim - ini
        if not n:
            raise ValueError(f"Amostra sem histórico: {i}")
        lengths[i] = n
        x[i, :n, :3] = atributos[ini:fim]
        # O delta do primeiro evento visível é zero, inclusive após truncar.
        x[i, 1:n, 3] = np.log1p(np.diff(ts[ini:fim]))
        x[i, :n, 4] = confirmacao[ini:fim] <= c

    if not np.isfinite(x).all() or indice.duplicated(["entity_id", "corte"]).any():
        raise ValueError("Bloco inválido: valores não finitos ou chaves duplicadas")
    meta = {"train_cuts": treino, "test_cuts": teste,
            "media_log_valor_treino": media, "desvio_log_valor_treino": desvio}
    return indice, x, lengths, meta


def preparar(dados, saida, dia=None):
    indice, x, lengths, meta = sequencias(*carregar(dados), dia)
    saida.mkdir(parents=True, exist_ok=False)
    indice.to_csv(saida / "indice.csv", index=False)
    np.save(saida / "X.npy", x)
    np.save(saida / "lengths.npy", lengths)
    (saida / "preparo.json").write_text(json.dumps(meta, indent=2))
    print(indice.groupby(["split", "corte"]).y.agg(["size", "sum", "mean"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dados", type=Path, required=True)
    cli.add_argument("--saida", type=Path, required=True)
    cli.add_argument("--dia", type=int, choices=sorted(TEST_CUTS))
    args = cli.parse_args()
    preparar(args.dados, args.saida, args.dia)
