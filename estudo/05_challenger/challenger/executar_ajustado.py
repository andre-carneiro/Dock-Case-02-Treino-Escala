"""Challenger rerun with the same Optuna search applied to every LightGBM model and scenario.

Protocol change from executar.py (requested after the first run):
- M1 (dock12), M2 (completo) and M3 (boruta) each get their own 40-trial Optuna study,
  with the same search space, seed and enqueued fixed configuration as executar.ajustar.
- Official test: tune on cut 60, validate on cut 120 (labels mature by 171), as before.
- Day-150 simulation: tune on cut 60, validate on cut 90 (labels mature by 141 <= 150),
  so no information after day 150 is used.
- M3: Boruta selects features on the scenario's training data first; Optuna then tunes
  on the selected features.
The GRU is kept as delivered. Reads published inputs and writes a new folder.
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
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from ablacao.executar import hash_arquivos, salvar
from challenger.atributos import construir, METADADOS
from challenger.executar import (CHAVE, FIXO, SEED, elegiveis, explicar, metricas, modelo,
                                 selecionar)
from comum import carregar, amostras
from experimentos import RAIZ
from features_tabulares import FEATURE_COLS, features

TENTATIVAS = 40


def ajustar(ajuste, valid, cols, pasta, nome):
    """Same objective and search space as executar.ajustar, for any feature set."""
    def objetivo(trial):
        params = dict(n_estimators=trial.suggest_int("n_estimators", 40, 320, step=20),
                      learning_rate=trial.suggest_float("learning_rate", .015, .15, log=True),
                      num_leaves=trial.suggest_int("num_leaves", 4, 31),
                      min_child_samples=trial.suggest_int("min_child_samples", 20, 160, step=10),
                      reg_lambda=trial.suggest_float("reg_lambda", .01, 30., log=True),
                      colsample_bytree=trial.suggest_float("colsample_bytree", .4, 1.),
                      subsample=trial.suggest_float("subsample", .65, 1.), subsample_freq=1)
        m = modelo(params).fit(ajuste[cols], ajuste.y)
        return float(average_precision_score(valid.y, m.predict_proba(valid[cols])[:, 1]))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    estudo.enqueue_trial({k: v for k, v in FIXO.items() if k != "subsample_freq"})
    estudo.optimize(objetivo, n_trials=TENTATIVAS, n_jobs=1)
    estudo.trials_dataframe().to_csv(pasta / f"optuna_{nome}.csv", index=False)
    p = dict(estudo.best_params, subsample_freq=1)
    return p, dict(ap_validacao=estudo.best_value, ap_validacao_fixo=estudo.trials[0].value,
                   tentativa=estudo.best_trial.number, n=TENTATIVAS, seed=SEED)


def comparar(treino, teste, todas, gru, pasta, oficial, corte_ajuste, corte_valid):
    pasta.mkdir()
    if not oficial and treino.rotulo_disponivel_em.max() > teste.corte.min():
        raise ValueError("Treino operacional com rótulos imaturos")
    if not set(treino.corte).isdisjoint(teste.corte):
        raise ValueError("Cortes sobrepostos")
    # corte_ajuste may be one cut or several (e.g. 60 and 90, validated on 120).
    cortes_ajuste = [int(c) for c in np.atleast_1d(corte_ajuste)]
    ajuste = treino.loc[treino.corte.isin(cortes_ajuste)]
    valid = treino.loc[treino.corte == corte_valid]
    # Tuning must only see labels mature by the validation cut (and, operationally, by the test day).
    if (not len(ajuste) or not len(valid) or ajuste.rotulo_disponivel_em.max() > corte_valid + 51
            or (not oficial and valid.rotulo_disponivel_em.max() > teste.corte.min())):
        raise ValueError("Divisão temporal de validação inesperada")
    ref = pd.read_csv(gru)
    ref = ref.loc[ref.corte.isin(teste.corte.unique())]
    pred = teste[list(METADADOS)].merge(ref[CHAVE + ["y", "score"]], on=CHAVE + ["y"],
                                       how="left", validate="one_to_one").rename(columns={"score": "gru"})
    if len(ref) != len(teste) or pred.gru.isna().any():
        raise ValueError("GRU e LightGBM não compartilham os mesmos pares e alvos")
    info = {"gru": metricas(pred, "gru"),
            "validacao": dict(corte_ajuste=cortes_ajuste[0] if len(cortes_ajuste) == 1 else cortes_ajuste,
                                  corte_valid=corte_valid)}
    for nome in ("dock12", "completo", "boruta"):
        inicio = perf_counter()
        atributos = FEATURE_COLS if nome == "dock12" else todas
        if nome == "boruta":
            atributos = selecionar(treino, todas, pasta)
        selecao = perf_counter() - inicio
        inicio = perf_counter()
        p, ajuste_info = ajustar(ajuste, valid, atributos, pasta, nome)
        busca = perf_counter() - inicio
        inicio = perf_counter()
        m = modelo(p).fit(treino[atributos], treino.y)
        duracao = perf_counter() - inicio
        m.booster_.save_model(str(pasta / f"{nome}.txt"))
        x = teste[atributos]
        pred[nome] = m.predict_proba(x)[:, 1]
        info[nome] = dict(**metricas(pred, nome), n_atributos=len(atributos), params=p,
                          ajuste=ajuste_info, treino_s=duracao, selecao_s=selecao, busca_s=busca)
        if oficial and nome != "dock12":
            info[nome]["shap"] = explicar(m, x, teste, pasta, nome)
        print(pasta.name, nome, len(atributos), "AP valid", round(ajuste_info["ap_validacao"], 4),
              "AP teste", round(info[nome]["ap"], 4), flush=True)
    pred.to_csv(pasta / "previsoes.csv", index=False)
    return info


def executar(base, saida):
    if json.loads((base / "ambiente.json").read_text())["seed_dados"] != 0:
        raise ValueError("Base da V1 esperada")
    saida.mkdir(parents=True, exist_ok=False)
    arquivos = [base / "dados" / f for f in ("eventos.csv", "rotulos_eventos.csv")]
    fontes = [Path(__file__), Path(__file__).with_name("executar.py"),
              Path(__file__).with_name("atributos.py"), RAIZ / "case/comum.py",
              RAIZ / "case/features_tabulares.py"]
    dados = dict(seed=SEED, seed_dados=0, dados_sha256=hash_arquivos(arquivos),
                 codigo_sha256=hash_arquivos(fontes), protocolo="optuna em todos os LightGBM",
                 versoes={k: version(k) for k in ("lightgbm", "optuna", "Boruta", "pandas",
                                                  "numpy", "scikit-learn", "scipy")})
    ev, rotulos = carregar(base / "dados")
    a = amostras(ev, rotulos).sort_values(["corte", "entity_id"]).reset_index(drop=True)
    df = construir(ev, rotulos, a)
    pd.testing.assert_frame_equal(df[list(METADADOS)], a)
    np.testing.assert_allclose(df[FEATURE_COLS], features(ev, rotulos, a)[FEATURE_COLS], atol=1e-9)
    cols = [c for c in df if c not in METADADOS]
    if len(df) != 10000 or df.duplicated(CHAVE).any() or np.isinf(df[cols].to_numpy()).any():
        raise ValueError("Base inconsistente")
    treino = df.loc[df.corte.isin([60, 90, 120])]
    teste = df.loc[df.corte.isin([150, 180])]
    dados["oficial"] = comparar(treino, teste, cols, base / "R4/previsoes.csv",
                                 saida / "oficial", True, 60, 120)
    dados["operacional150"] = comparar(elegiveis(treino, 150), teste.loc[teste.corte == 150],
                                       cols, base / "T150/previsoes.csv",
                                       saida / "operacional150", False, 60, 90)
    if hash_arquivos(arquivos) != dados["dados_sha256"] or hash_arquivos(fontes) != dados["codigo_sha256"]:
        raise ValueError("Os dados ou os fontes mudaram durante o ajuste")
    salvar(saida / "resumo.json", dados)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/v1")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/challenger_ajustado")
    args = cli.parse_args()
    executar(args.base.resolve(), args.saida.resolve())
