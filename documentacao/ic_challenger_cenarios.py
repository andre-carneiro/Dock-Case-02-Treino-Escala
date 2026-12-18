"""Entity-bootstrap CIs for the two-scenario challenger (A: cuts 60/90/120, B: cuts 60/90).

Both scenarios score the same 4,000 (client, cut) pairs, so one bootstrap draw of clients is
applied to all eight models at once. Reported per model: pooled AP and per-cut AP with CIs,
the difference to the GRU of the same scenario, and the difference A minus B of the same model.
Same seed and number of resamples as ic_complementar. Writes a new folder.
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

from ic_complementar import RAIZ, REPETICOES_AP, SEED_AP

MODELOS = ["gru", "dock12", "completo", "boruta"]
CHAVE = ["entity_id", "corte"]


def juntar(entrada):
    partes = []
    for c in ("A", "B"):
        df = pd.read_csv(entrada / c / "previsoes.csv").set_index(CHAVE).sort_index()
        partes.append(df[MODELOS].add_suffix(f"_{c}"))
        if c == "A":
            y = df.y
        elif not y.equals(df.y):
            raise ValueError("Cenários com pares ou alvos diferentes")
    return pd.concat([y, *partes], axis=1, verify_integrity=True)


def ic(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def main(entrada, saida):
    if saida.exists():
        raise FileExistsError(f"{saida} já existe; use uma pasta nova")
    df = juntar(entrada)
    if df.isna().any().any() or len(df) != 4000:
        raise ValueError("Previsões incompletas")
    colunas = [f"{m}_{c}" for c in ("A", "B") for m in MODELOS]
    y = df.y.to_numpy()
    corte = df.index.get_level_values("corte").to_numpy()
    grupos, ids = pd.factorize(df.index.get_level_values("entity_id"))
    rng = np.random.default_rng(SEED_AP)
    filtros = {"conjunta": np.ones(len(df), bool), "150": corte == 150, "180": corte == 180}
    amostras = {f: {k: [] for k in colunas} for f in filtros}
    for _ in range(REPETICOES_AP):
        pesos = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[grupos]
        for f, sel in filtros.items():
            for k in colunas:
                amostras[f][k].append(average_precision_score(y[sel], df[k].to_numpy()[sel],
                                                              sample_weight=pesos[sel]))
    amostras = {f: {k: np.array(v) for k, v in d.items()} for f, d in amostras.items()}

    resultado = {"pares": len(df), "entidades": len(ids), "positivos": int(y.sum()),
                 "repeticoes": REPETICOES_AP, "seed_bootstrap": SEED_AP, "cenarios": {}}
    for c in ("A", "B"):
        r = {}
        for m in MODELOS:
            k, ref = f"{m}_{c}", f"gru_{c}"
            item = {}
            for f, sel in filtros.items():
                ap = float(average_precision_score(y[sel], df[k].to_numpy()[sel]))
                item[f] = {"ap": ap, "ic95": ic(amostras[f][k])}
                if m != "gru":
                    ap_ref = float(average_precision_score(y[sel], df[ref].to_numpy()[sel]))
                    item[f]["delta_vs_gru"] = ap - ap_ref
                    item[f]["delta_ic95"] = ic(amostras[f][k] - amostras[f][ref])
            r[m] = item
        resultado["cenarios"][c] = r
    resultado["a_menos_b"] = {}
    for m in MODELOS:
        a, b = df[f"{m}_A"].to_numpy(), df[f"{m}_B"].to_numpy()
        resultado["a_menos_b"][m] = {
            "delta": float(average_precision_score(y, a) - average_precision_score(y, b)),
            "ic95": ic(amostras["conjunta"][f"{m}_A"] - amostras["conjunta"][f"{m}_B"])}
    saida.mkdir(parents=True)
    (saida / "resumo.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    for c, r in resultado["cenarios"].items():
        for m, item in r.items():
            x = item["conjunta"]
            print(c, m, round(x["ap"], 4), [round(v, 3) for v in x["ic95"]],
                  round(x.get("delta_vs_gru", 0), 4), [round(v, 3) for v in x.get("delta_ic95", [])],
                  "| 150", round(item["150"]["ap"], 4), "| 180", round(item["180"]["ap"], 4))
    for m, x in resultado["a_menos_b"].items():
        print("A-B", m, round(x["delta"], 4), [round(v, 3) for v in x["ic95"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--entrada", type=Path, default=RAIZ / "runs/challenger_cenarios_ajuste")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/ic_challenger_cenarios_ajuste")
    args = cli.parse_args()
    main(args.entrada, args.saida)
