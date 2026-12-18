"""Publish the confidence intervals and the two-scenario challenger into estudo/*/resultados.

runs/ stays local; these compact copies are what the report and the repository use.
Refuses to overwrite a file that already exists with different content.
"""
import argparse
import json
from pathlib import Path
import shutil

RAIZ = Path(__file__).resolve().parents[1]


def gravar(destino, conteudo):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.read_bytes() != conteudo:
        raise FileExistsError(f"{destino} já existe com outro conteúdo")
    destino.write_bytes(conteudo)


def copiar(origem, destino):
    gravar(destino, origem.read_bytes())


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def consolidar(runs, cenarios, ic_cenarios):
    est = RAIZ / "estudo"
    copiar(runs / "ic_tempos_preparo/resumo.json", est / "02_preparo/resultados/ic_tempos.json")
    ic = json.loads((runs / "ic_complementar/resumo.json").read_text())
    gravar(est / "03_treino/resultados/ic.json",
           json_bytes({k: ic[k] for k in ("treino_400", "treino_400_ap", "metodo")}))
    gravar(est / "04_escala/resultados/ic.json", json_bytes({k: ic[k] for k in ("escala_900", "metodo")}))

    destino = est / "05_challenger/resultados_cenarios"
    cen = runs / cenarios
    copiar(cen / "resumo.json", destino / "resumo.json")
    copiar(runs / ic_cenarios / "resumo.json", destino / "ic.json")
    for c in ("A", "B"):
        for arq in ("previsoes.csv", "boruta.csv", "optuna_dock12.csv", "optuna_completo.csv",
                    "optuna_boruta.csv", "shap_completo.csv", "shap_boruta.csv"):
            copiar(cen / c / arq, destino / c / arq)
    for arq in ("resumo.json", "previsoes.csv"):
        copiar(runs / "gru_t150_150_180" / arq, destino / "gru_B" / arq)
    print("publicado em", destino.relative_to(RAIZ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=RAIZ / "runs")
    # Final tuning protocol: fit on the earlier training cuts, validate on the latest one.
    cli.add_argument("--cenarios", default="challenger_cenarios_ajuste")
    cli.add_argument("--ic-cenarios", default="ic_challenger_cenarios_ajuste")
    args = cli.parse_args()
    consolidar(args.runs, args.cenarios, args.ic_cenarios)
