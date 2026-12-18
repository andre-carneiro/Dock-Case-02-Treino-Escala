"""Controles de preparo: cópia da lógica de prep_pipeline.main com uma mudança por vez."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from comum import amostras, carregar
from prep_pipeline import L, TEST_CUTS, TRAIN_CUTS, estatisticas_treino


def preparar(dados, saida, variante):
    eventos, rotulos = carregar(dados)
    a = amostras(eventos, rotulos)
    ev = eventos.merge(rotulos, on=["event_id", "entity_id"], how="left", validate="one_to_one")
    media_lv, desvio_lv = estatisticas_treino(ev)
    if not np.isfinite(desvio_lv) or desvio_lv <= 0:
        desvio_lv = 1.0

    saida.mkdir(parents=True, exist_ok=False)
    indice = []
    if variante == "PA":
        # Reutilizar as colunas existentes para não alargar o DataFrame filtrado.
        ev["valor"] = (np.log(ev.valor.clip(lower=1e-8)) - media_lv) / desvio_lv
        ev["mcc"] = ev.mcc / 60.0
        for coluna in ("valor", "canal", "mcc"):
            ev[coluna] = ev[coluna].astype(np.float32)
    por_entidade = {e: g.sort_values("ts") for e, g in ev.groupby("entity_id")}
    if variante == "PB":
        tempos_por_entidade = {e: g.ts.to_numpy() for e, g in por_entidade.items()}
    if variante == "PC":
        # Manter as máscaras e os .npz; apenas mudar o momento das alocações.
        xs = np.zeros((len(a), L, 5), dtype=np.float32)
        masks = np.zeros((len(a), L), dtype=np.float32)
    if variante == "PD":
        # Escrever as linhas no arquivo mapeado, sem o tensor denso de PC em RAM.
        xs = open_memmap(saida / "X.npy", mode="w+", dtype=np.float32, shape=(len(a), L, 5))
        lengths = open_memmap(saida / "lengths.npy", mode="w+", dtype=np.int64, shape=(len(a),))

    for i, row in a.sort_values(["corte", "entity_id"]).reset_index(drop=True).iterrows():
        g = por_entidade[row.entity_id]
        if variante == "PB":
            fim = tempos_por_entidade[row.entity_id].searchsorted(row.corte, side="right")
            g = g.iloc[max(0, fim - L):fim].copy()
        else:
            g = g.loc[g.ts <= row.corte].tail(L).copy()
        n = len(g)
        if not n:
            raise ValueError("Amostra sem histórico")
        if variante == "PA":
            lv, mcc = g.valor, g.mcc
        else:
            lv = (np.log(g.valor.clip(lower=1e-8)) - media_lv) / desvio_lv
            mcc = g.mcc / 60.0
        fraude_conhecida = ((g.is_fraud == 1) & (g.ts_confirmacao <= row.corte)).astype(np.float32)
        tempos = g.ts.to_numpy()
        delta = np.diff(tempos, prepend=tempos[0])

        if variante == "PC":
            x, mask = xs[i], masks[i]
        else:
            x = np.zeros((L, 5), dtype=np.float32)
            mask = np.zeros(L, dtype=np.float32)
        x[:n, 0] = lv.to_numpy(dtype=np.float32)
        x[:n, 1] = g.canal.to_numpy(dtype=np.float32)
        x[:n, 2] = mcc.to_numpy(dtype=np.float32)
        x[:n, 3] = np.log1p(delta).astype(np.float32)
        x[:n, 4] = fraude_conhecida.to_numpy(dtype=np.float32)
        mask[:n] = 1.0
        if row.corte in TRAIN_CUTS:
            split = "treino"
        elif row.corte in TEST_CUTS:
            split = "teste"
        else:
            raise ValueError(f"Corte sem split definido: {row.corte}")
        if variante == "PD":
            xs[i], lengths[i] = x, n
        else:
            np.savez(f"{saida}/s{i}.npz", X=x, mask=mask, length=np.int64(n), y=np.float32(row.y))
        indice.append((i, row.entity_id, row.corte, row.y, row.rotulo_disponivel_em, split))

    if variante == "PD":
        del xs, lengths
    idx = pd.DataFrame(indice, columns=["i", "entity_id", "corte", "y", "rotulo_disponivel_em", "split"])
    idx.to_csv(saida / "indice.csv", index=False)
    meta = {"media_log_valor_treino": media_lv, "desvio_log_valor_treino": desvio_lv,
            "train_cuts": sorted(TRAIN_CUTS), "test_cuts": sorted(TEST_CUTS)}
    (saida / "preparo.json").write_text(json.dumps(meta, indent=2))
    print(idx.groupby(["split", "corte"]).size())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dados", type=Path, required=True)
    cli.add_argument("--saida", type=Path, required=True)
    cli.add_argument("--variante", choices=["PA", "PB", "PC", "PD"], required=True)
    preparar(**vars(cli.parse_args()))
