"""Entity-bootstrap CIs for the challenger rerun in which every LightGBM model was tuned with Optuna.

Reuses ic_complementar.ap_entidades unchanged (same seed and 2000 resamples of entities),
so the intervals are comparable with runs/ic_complementar. Writes a new folder.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import caminho
caminho.ativar()

import argparse
import json

from ic_complementar import RAIZ, ap_entidades

MODELOS = ["gru", "dock12", "completo", "boruta"]


def main(entrada, saida):
    if saida.exists():
        raise FileExistsError(f"{saida} já existe; use uma pasta nova")
    resultado = {c: ap_entidades(entrada / c / "previsoes.csv", MODELOS)
                 for c in ("oficial", "operacional150")}
    saida.mkdir(parents=True)
    (saida / "resumo.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    for c, r in resultado.items():
        for m, v in r["modelos"].items():
            print(c, m, round(v["ap"], 4), [round(x, 4) for x in v["ic95"]],
                  round(v.get("delta_vs_gru", 0), 4), [round(x, 4) for x in v.get("delta_ic95", [])])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--entrada", type=Path, default=RAIZ / "runs/challenger_ajustado")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/ic_challenger_ajustado")
    args = cli.parse_args()
    main(args.entrada, args.saida)
