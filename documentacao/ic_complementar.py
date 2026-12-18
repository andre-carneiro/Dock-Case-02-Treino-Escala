"""Confidence intervals for the 400 training runs, the 900 scaling runs and the tabular challenger.

Time contrasts reuse the circular block bootstrap of ablacao/analisar.py on paired ratios
(whole rounds are resampled). AP contrasts resample entities, as in publicar.py.
Reads only published files and writes a new folder.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caminho
caminho.ativar()

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ablacao.analisar import intervalos

RAIZ = Path(__file__).resolve().parents[1]
REPETICOES, SEED_TEMPO, SEED_AP, REPETICOES_AP = 10_000, 42, 2026, 2000


def contrastes_tempo(df, coluna, rotulo, pares, bloco):
    resultado = {}
    for metrica in ("treino_s", "tempo_s"):
        t = df.pivot(index="rodada", columns=coluna, values=metrica).sort_index()
        razoes = {f"{a}->{b}": (t[a] / t[b]).to_numpy() for a, b in pares}
        reducoes = {k: 100 * (1 - 1 / s) for k, s in razoes.items()}
        ic = intervalos(razoes, bloco, REPETICOES, SEED_TEMPO)
        ic_iid = intervalos(razoes, 1, REPETICOES, SEED_TEMPO)
        ic_red = intervalos(reducoes, bloco, REPETICOES, SEED_TEMPO)
        resultado[metrica] = {
            k: {"ganho_mediano": float(np.median(s)), "ic95": ic[k], "ic95_iid": ic_iid[k],
                "reducao_mediana_pct": float(np.median(reducoes[k])), "reducao_ic95": ic_red[k],
                "mais_rapida": int((s > 1).sum()), "n": len(s)}
            for k, s in razoes.items()}
    resultado["bloco"] = bloco
    resultado["rotulo"] = rotulo
    return resultado


def diferenca_ap_rodadas(df, a, b, bloco):
    ap = df.pivot(index="rodada", columns="versao", values="ap").sort_index()
    d = (ap[b] - ap[a]).to_numpy()
    rng = np.random.default_rng(SEED_TEMPO)
    n = len(d)
    blocos = (n + bloco - 1) // bloco
    inicio = rng.integers(n, size=(REPETICOES, blocos, 1))
    ids = ((inicio + np.arange(bloco)) % n).reshape(REPETICOES, -1)[:, :n]
    medias = d[ids].mean(axis=1)
    return {"contraste": f"{b} - {a}", "media": float(d.mean()), "ic95": np.percentile(medias, [2.5, 97.5]).tolist(),
            "aumentos": int((d > 0).sum()), "quedas": int((d < 0).sum()), "empates": int((d == 0).sum()), "bloco": bloco}


def ap_entidades(caminho, modelos, referencia="gru"):
    df = pd.read_csv(caminho).set_index(["entity_id", "corte"]).sort_index()
    if not df.index.is_unique:
        raise ValueError(f"Pares entidade/corte duplicados em {caminho}")
    y = df.y.to_numpy()
    grupos, ids = pd.factorize(df.index.get_level_values("entity_id"))
    rng = np.random.default_rng(SEED_AP)
    amostras = {m: [] for m in modelos}
    for _ in range(REPETICOES_AP):
        pesos = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[grupos]
        if not np.dot(y, pesos):
            continue
        for m in modelos:
            amostras[m].append(average_precision_score(y, df[m], sample_weight=pesos))
    amostras = {m: np.array(v) for m, v in amostras.items()}
    saida = {"arquivo": str(caminho.relative_to(RAIZ)), "entidades": len(ids), "pares": len(df),
             "positivos": int(y.sum()), "prevalencia": float(y.mean()), "validas": len(amostras[referencia]),
             "seed_bootstrap": SEED_AP, "modelos": {}}
    for m in modelos:
        r = {"ap": float(average_precision_score(y, df[m])),
             "ic95": np.percentile(amostras[m], [2.5, 97.5]).tolist()}
        if m != referencia:
            delta = amostras[m] - amostras[referencia]
            r["delta_vs_" + referencia] = r["ap"] - float(average_precision_score(y, df[referencia]))
            r["delta_ic95"] = np.percentile(delta, [2.5, 97.5]).tolist()
        saida["modelos"][m] = r
    return saida


def main(saida):
    if saida.exists():
        raise FileExistsError(f"{saida} já existe; use uma pasta nova")
    treino = pd.read_csv(RAIZ / "estudo/03_treino/resultados/medicoes.csv")
    escala = pd.read_csv(RAIZ / "estudo/04_escala/resultados/medicoes.csv")
    modelos = ["gru", "dock12", "completo", "boruta"]
    resultado = {
        "treino_400": contrastes_tempo(
            treino, "versao", "tempo antes / tempo depois, pareado por semente",
            [("R1", "R2"), ("R2", "R3"), ("R3", "R4"), ("R1", "R4")], bloco=4),
        "treino_400_ap": diferenca_ap_rodadas(treino, "R1", "R4", bloco=4),
        "escala_900": contrastes_tempo(
            escala, "configuracao", "tempo antes / tempo depois, pareado por rodada",
            [("P1T1", "P4T1"), ("P2T1", "P4T1"), ("P1T2", "P2T1"), ("P4T4", "P4T1"), ("P4T1", "P4T4")], bloco=18),
        "challenger_oficial": ap_entidades(RAIZ / "runs/challenger/oficial/previsoes.csv", modelos),
        "challenger_operacional150": ap_entidades(RAIZ / "runs/challenger/operacional150/previsoes.csv", modelos),
        "metodo": {"repeticoes_tempo": REPETICOES, "seed_tempo": SEED_TEMPO,
                   "repeticoes_ap": REPETICOES_AP, "seed_ap": SEED_AP,
                   "bloco_treino": "4 rodadas, um ciclo de Williams", "bloco_escala": "18 rodadas, um ciclo de Williams"},
    }
    saida.mkdir(parents=True)
    (saida / "resumo.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(json.dumps(resultado, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/ic_complementar")
    main(cli.parse_args().saida)
