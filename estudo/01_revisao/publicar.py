"""Empacota evidências de uma bateria completa, sem levar shards ou checkpoints."""
import argparse
import json
from pathlib import Path
import shutil
from statistics import median

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experimentos import consolidar


def bootstrap(base, repeticoes=2000, seed=2026):
    """Diferença R4 - R1, condicional aos dois modelos treinados com seed 11."""
    def ler(nome):
        df = pd.read_csv(base / nome / "previsoes.csv")
        df = df.set_index(["entity_id", "corte"]).sort_index()
        if not df.index.is_unique:
            raise ValueError(f"Pares entidade/corte duplicados em {nome}")
        return df

    a, b = ler("R1"), ler("R4")
    pd.testing.assert_series_equal(a.y, b.y)
    entidades = a.index.get_level_values("entity_id")
    grupos, ids = pd.factorize(entidades)
    rng = np.random.default_rng(seed)
    y = a.y.to_numpy()
    antes, depois = a.score.to_numpy(), b.score.to_numpy()
    deltas = []
    for _ in range(repeticoes):
        # Peso de cada linha = quantas vezes a entidade foi sorteada, em ambos os cortes.
        sorteio = rng.integers(len(ids), size=len(ids))
        pesos = np.bincount(sorteio, minlength=len(ids))[grupos]
        if not np.dot(y, pesos):
            continue
        deltas.append(average_precision_score(y, depois, sample_weight=pesos)
                      - average_precision_score(y, antes, sample_weight=pesos))
    return {"contraste": "R4 - R1", "seed_treino": 11, "seed_bootstrap": seed,
            "entidades": len(ids), "repeticoes": repeticoes, "validas": len(deltas),
            "delta_ap": float(average_precision_score(y, depois) - average_precision_score(y, antes)),
            "ic95": np.percentile(deltas, [2.5, 97.5]).tolist()}


def resumo(m):
    def total(preparo, treino):
        return sum(m[k]["tempo_s"] for k in ("geracao", preparo, treino))

    antes = total("preparo_original", "R0")
    depois = total("preparo", "R4")
    escala = m["um_processo"]["treino_s"] / m["R4"]["treino_s"]
    resultado = {"original_s": antes, "revisado_s": depois, "aceleracao_total": antes / depois,
                 "aceleracao_2_processos": escala, "eficiencia_2_processos": escala / 2}
    for nome in ("R1", "R2", "R3", "R4"):
        execucoes = [m[nome + s] for s in ("", "_22", "_33")]
        resultado[nome] = {}
        for chave in ("tempo_s", "treino_s", "exemplos_s", "ap", "rss_pico_mib", "cpu_media_pct"):
            valores = [r[chave] for r in execucoes]
            resultado[nome][chave] = {"mediana": median(valores), "min": min(valores), "max": max(valores)}
    return resultado


def publicar(base, destino):
    consolidar(base)
    metricas = json.loads((base / "metricas.json").read_text())
    validacoes = {}
    for nome in ("equivalencia", "validacao", "validacao_22", "validacao_33"):
        if nome not in metricas:
            raise ValueError(f"Falta a etapa {nome}")
        validacoes[nome] = json.loads((base / nome / "execucao.log").read_text())
    pacote = {"ambiente": json.loads((base / "ambiente.json").read_text()),
              "resumo": resumo(metricas), "validacoes": validacoes,
              "bootstrap": bootstrap(base), "execucoes": metricas}
    destino.mkdir(exist_ok=True, parents=True)
    (destino / "metricas.json").write_text(json.dumps(pacote, ensure_ascii=False, indent=2))
    shutil.copyfile(base / "requirements.lock", destino / "requirements.lock")
    print(json.dumps({k: pacote[k] for k in ("resumo", "validacoes", "bootstrap")}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path("runs/v1"))
    cli.add_argument("--destino", type=Path, default=Path("entrega"))
    args = cli.parse_args()
    publicar(args.base, args.destino)
