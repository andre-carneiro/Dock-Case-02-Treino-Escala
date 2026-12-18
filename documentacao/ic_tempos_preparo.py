"""Confidence intervals for the median preparation time of each version in the 600-run ablation.

The ablation summary reports CIs only for paired gains over P0, so P0 itself has none.
This script adds a CI for each version's median time, using the same circular block
bootstrap (blocks of 6 rounds, one Williams cycle) and the same seed as ablacao/analisar.py.
Reads only published files and writes a new folder.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caminho
caminho.ativar()

import argparse
import json

import pandas as pd

from ablacao.analisar import intervalos

RAIZ = Path(__file__).resolve().parents[1]
REPETICOES, SEED, BLOCO = 10_000, 42, 6
VERSOES = ["P0", "PA", "PB", "PC", "PD", "PALL"]


def main(saida):
    if saida.exists():
        raise FileExistsError(f"{saida} já existe; use uma pasta nova")
    df = pd.read_csv(RAIZ / "estudo/02_preparo/resultados/medicoes.csv")
    tempos = df.pivot(index="rodada", columns="variante", values="tempo_s").sort_index()
    # All versions share the same resampled rounds, as in the gain CIs.
    ic = intervalos({v: tempos[v].to_numpy() for v in VERSOES}, BLOCO, REPETICOES, SEED)
    resultado = {
        "tempo_mediano_s": {v: {"mediana": float(tempos[v].median()), "ic95": ic[v],
                                "n": int(tempos[v].notna().sum())} for v in VERSOES},
        "metodo": {"repeticoes": REPETICOES, "seed": SEED,
                   "bloco": f"{BLOCO} rodadas, um ciclo de Williams",
                   "estatistica": "mediana dos tempos de cada versão"},
    }
    saida.mkdir(parents=True)
    (saida / "resumo.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(json.dumps(resultado, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/ic_tempos_preparo")
    main(cli.parse_args().saida)
