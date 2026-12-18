"""Final challenger design: four models, two training scenarios, one common test.

Scenario A (official, as in the case statement): training cuts 60/90/120. The cut-120 label
is only complete on day 171, inside the test period, so this scenario is retrospective.
Scenario B (mature labels only): training cuts 60/90, whose labels are complete by day 141.
The day-150 model is frozen and scores both test cuts.

Both scenarios score the same 4,000 (client, cut) pairs of cuts 150 and 180, so every model is
compared with the GRU pair by pair, and A minus B isolates the effect of training on cut 120.
LightGBM models (M1 dock12, M2 completo, M3 boruta) follow executar_ajustado: a 40-trial Optuna
search per model and scenario, fitted on the earlier training cuts and validated on the latest one
(A: fit 60/90, validate 120; B: fit 60, validate 90), then a final fit on all training cuts. The GRU keeps the original hyperparameters; its scenario-B scores
come from gru_congelada.py. Writes a new folder.
"""
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
import caminho
caminho.ativar()

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from ablacao.executar import hash_arquivos, salvar
from challenger.atributos import construir, METADADOS
from challenger.executar import CHAVE, SEED
from challenger.executar_ajustado import comparar
from comum import carregar, amostras
from experimentos import RAIZ
from features_tabulares import FEATURE_COLS, features


def executar(base, gru_b, saida):
    if json.loads((base / "ambiente.json").read_text())["seed_dados"] != 0:
        raise ValueError("Base da V1 esperada")
    saida.mkdir(parents=True, exist_ok=False)
    arquivos = [base / "dados" / f for f in ("eventos.csv", "rotulos_eventos.csv")]
    fontes = [Path(__file__), Path(__file__).with_name("executar_ajustado.py"),
              Path(__file__).with_name("executar.py"), Path(__file__).with_name("atributos.py"),
              RAIZ / "case/comum.py", RAIZ / "case/features_tabulares.py"]
    dados = dict(seed=SEED, seed_dados=0, dados_sha256=hash_arquivos(arquivos),
                 codigo_sha256=hash_arquivos(fontes),
                 protocolo="cenários A (60/90/120) e B (60/90), teste comum em 150 e 180; optuna ajusta nos cortes anteriores e valida no último corte de treino",
                 versoes={k: version(k) for k in ("lightgbm", "optuna", "Boruta", "pandas",
                                                  "numpy", "scikit-learn", "scipy")})
    ev, rotulos = carregar(base / "dados")
    a = amostras(ev, rotulos).sort_values(["corte", "entity_id"]).reset_index(drop=True)
    df = construir(ev, rotulos, a)
    np.testing.assert_allclose(df[FEATURE_COLS], features(ev, rotulos, a)[FEATURE_COLS], atol=1e-9)
    cols = [c for c in df if c not in METADADOS]
    if len(df) != 10000 or df.duplicated(CHAVE).any() or np.isinf(df[cols].to_numpy()).any():
        raise ValueError("Base inconsistente")
    teste = df.loc[df.corte.isin([150, 180])]
    # oficial=True only switches on SHAP and allows immature training labels (scenario A).
    dados["A"] = comparar(df.loc[df.corte.isin([60, 90, 120])], teste, cols,
                          base / "R4/previsoes.csv", saida / "A", True, (60, 90), 120)
    treino_b = df.loc[df.corte.isin([60, 90])]
    if treino_b.rotulo_disponivel_em.max() > 150:
        raise ValueError("Cenário B com rótulos imaturos no dia 150")
    dados["B"] = comparar(treino_b, teste, cols, gru_b, saida / "B", True, 60, 90)
    if hash_arquivos(arquivos) != dados["dados_sha256"] or hash_arquivos(fontes) != dados["codigo_sha256"]:
        raise ValueError("Os dados ou os fontes mudaram durante o ajuste")
    salvar(saida / "resumo.json", dados)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/v1")
    cli.add_argument("--gru-b", type=Path, default=RAIZ / "runs/gru_t150_150_180/previsoes.csv")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/challenger_cenarios_ajuste")
    args = cli.parse_args()
    executar(args.base.resolve(), args.gru_b.resolve(), args.saida.resolve())
