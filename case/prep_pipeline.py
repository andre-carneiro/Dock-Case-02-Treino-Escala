"""Prepara sequencias point-in-time para o case."""
import argparse
import json
import os
import numpy as np
import pandas as pd
from comum import carregar, amostras

L = 64
TRAIN_CUTS = {60, 90, 120}
TEST_CUTS = {150, 180}


def estatisticas_treino(eventos):
    # Parametros globais de preprocessing sao fitados apenas no periodo de treino.
    lv = np.log(eventos.loc[eventos.ts <= max(TRAIN_CUTS), "valor"].clip(lower=1e-8))
    return float(lv.mean()), float(lv.std())


def main(dados, saida):
    eventos, rotulos = carregar(dados)
    a = amostras(eventos, rotulos)
    ev = eventos.merge(rotulos, on=["event_id", "entity_id"], how="left", validate="one_to_one")
    media_lv, desvio_lv = estatisticas_treino(ev)
    if not np.isfinite(desvio_lv) or desvio_lv <= 0:
        desvio_lv = 1.0

    os.makedirs(saida, exist_ok=True)
    indice = []
    por_entidade = {e: g.sort_values("ts") for e, g in ev.groupby("entity_id")}

    for i, row in a.sort_values(["corte", "entity_id"]).reset_index(drop=True).iterrows():
        g = por_entidade[row.entity_id]
        g = g.loc[g.ts <= row.corte].tail(L).copy()
        n = len(g)
        if n == 0:
            raise RuntimeError("Amostra sem eventos ate o corte; contrato de amostras foi violado.")

        lv = (np.log(g.valor.clip(lower=1e-8)) - media_lv) / desvio_lv
        fraude_conhecida = ((g.is_fraud == 1) & (g.ts_confirmacao <= row.corte)).astype(np.float32)
        tempos = g.ts.to_numpy()
        delta = np.diff(tempos, prepend=tempos[0])

        x = np.zeros((L, 5), dtype=np.float32)
        mask = np.zeros(L, dtype=np.float32)
        x[:n, 0] = lv.to_numpy(dtype=np.float32)
        x[:n, 1] = g.canal.to_numpy(dtype=np.float32)
        x[:n, 2] = (g.mcc / 60.0).to_numpy(dtype=np.float32)
        x[:n, 3] = np.log1p(delta).astype(np.float32)
        x[:n, 4] = fraude_conhecida.to_numpy(dtype=np.float32)
        mask[:n] = 1.0

        if row.corte in TRAIN_CUTS:
            split = "treino"
        elif row.corte in TEST_CUTS:
            split = "teste"
        else:
            raise ValueError(f"Corte sem split definido: {row.corte}")

        np.savez(f"{saida}/s{i}.npz", X=x, mask=mask, length=np.int64(n), y=np.float32(row.y))
        indice.append((i, row.entity_id, row.corte, row.y, row.rotulo_disponivel_em, split))

    idx = pd.DataFrame(indice, columns=["i", "entity_id", "corte", "y", "rotulo_disponivel_em", "split"])
    idx.to_csv(f"{saida}/indice.csv", index=False)
    with open(f"{saida}/preparo.json", "w", encoding="utf-8") as f:
        json.dump({
            "media_log_valor_treino": media_lv,
            "desvio_log_valor_treino": desvio_lv,
            "train_cuts": sorted(TRAIN_CUTS),
            "test_cuts": sorted(TEST_CUTS),
        }, f, indent=2)
    print(idx.groupby(["split", "corte"]).size())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dados", default="dados")
    p.add_argument("--saida", default="shards")
    args = p.parse_args()
    main(args.dados, args.saida)
