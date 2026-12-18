"""Comparação temporal pareada da GRU com LightGBM, Boruta e TreeSHAP."""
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

from boruta import BorutaPy
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from ablacao.executar import hash_arquivos, salvar
from challenger.atributos import construir, METADADOS
from comum import carregar, amostras
from experimentos import RAIZ
from features_tabulares import FEATURE_COLS, features

SEED = 11
FIXO = dict(n_estimators=100, learning_rate=.04, num_leaves=9, min_child_samples=60,
            reg_lambda=2., colsample_bytree=.8, subsample=.85, subsample_freq=1)
CHAVE = ["entity_id", "corte"]


def modelo(params):
    return lgb.LGBMClassifier(objective="binary", verbosity=-1, random_state=SEED,
                              n_jobs=2, deterministic=True, force_col_wise=True, **params)


def elegiveis(df, dia):
    return df.loc[(df.corte < dia) & (df.rotulo_disponivel_em <= dia)]


def ajustar(treino, cols, pasta):
    ajuste = elegiveis(treino, 120)
    valid = treino.loc[treino.corte == 120]
    if set(ajuste.corte) != {60} or not len(valid):
        raise ValueError("Divisão temporal de validação inesperada")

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
    estudo.optimize(objetivo, n_trials=40, n_jobs=1)
    estudo.trials_dataframe().to_csv(pasta / "optuna.csv", index=False)
    p = dict(estudo.best_params, subsample_freq=1)
    salvar(pasta / "ajuste.json", dict(params=p, ap_validacao=estudo.best_value,
                                       tentativa=estudo.best_trial.number, n=40, seed=SEED))
    return p


def selecionar(treino, cols, pasta):
    x = treino[cols]
    seletor = BorutaPy(RandomForestClassifier(max_depth=6, n_jobs=2, class_weight="balanced"),
                       n_estimators=200, perc=100, alpha=.05, max_iter=50, random_state=SEED)
    seletor.fit(x.fillna(x.median()).fillna(0).to_numpy(), treino.y.to_numpy())
    situacao = np.select([seletor.support_, seletor.support_weak_],
                         ["confirmada", "tentativa"], default="rejeitada")
    ranking = pd.DataFrame(dict(atributo=cols, status=situacao, rank=seletor.ranking_))
    ranking.sort_values(["rank", "atributo"]).to_csv(pasta / "boruta.csv", index=False)
    confirmadas = ranking.loc[ranking.status == "confirmada", "atributo"].tolist()
    if not confirmadas:
        raise ValueError("Boruta não confirmou variáveis. Não usar tentativas silenciosamente.")
    return confirmadas


def explicar(m, x, meta, pasta, nome):
    # TreeSHAP nativo do booster binário: a última coluna é o valor de base.
    contrib = m.booster_.predict(x, pred_contrib=True, num_threads=2)
    bruto = m.booster_.predict(x, raw_score=True, num_threads=2)
    erro = float(np.abs(contrib.sum(axis=1) - bruto).max())
    np.testing.assert_allclose(contrib.sum(axis=1), bruto, rtol=1e-7, atol=1e-7)
    phi = pd.DataFrame(contrib[:, :-1], columns=x.columns, index=x.index)
    local = meta[CHAVE + ["y"]].assign(base=contrib[:, -1], logit=bruto)
    pd.concat([local, phi], axis=1).to_csv(pasta / f"shap_local_{nome}.csv.gz", index=False)
    global_ = pd.DataFrame({"media_abs": phi.abs().mean(), "media_assinada": phi.mean()})
    for c in (150, 180):
        global_[f"media_abs_{c}"] = phi.loc[meta.corte == c].abs().mean()
    global_ = global_.sort_values("media_abs", ascending=False)
    global_.rename_axis("atributo").to_csv(pasta / f"shap_{nome}.csv")
    return dict(erro_max=erro, base=float(contrib[0, -1]),
                top=global_.media_abs.iloc[:10].to_dict())


def metricas(df, coluna):
    if not np.isfinite(df[coluna]).all():
        raise ValueError("Previsões não finitas")
    r = dict(ap=float(average_precision_score(df.y, df[coluna])))
    for c, grupo in df.groupby("corte"):
        k = int(np.ceil(.05 * len(grupo)))
        fila = grupo.sort_values([coluna, "entity_id"], ascending=[False, True]).iloc[:k]
        n = int(fila.y.sum())
        r[str(c)] = dict(ap=float(average_precision_score(grupo.y, grupo[coluna])),
                         n=len(grupo), positivos=int(grupo.y.sum()), prevalencia=float(grupo.y.mean()),
                         fila=k, positivos_fila=n, precisao=n/k, recall=n/int(grupo.y.sum()),
                         empate_limite=int((grupo[coluna] == fila[coluna].iloc[-1]).sum()))
    return r


def comparar(treino, teste, cols, params, gru, pasta, oficial):
    pasta.mkdir()
    if not oficial and treino.rotulo_disponivel_em.max() > teste.corte.min():
        raise ValueError("Treino operacional com rótulos imaturos")
    if not set(treino.corte).isdisjoint(teste.corte):
        raise ValueError("Cortes sobrepostos")
    ref = pd.read_csv(gru)
    ref = ref.loc[ref.corte.isin(teste.corte.unique())]
    pred = teste[list(METADADOS)].merge(ref[CHAVE + ["y", "score"]], on=CHAVE + ["y"],
                                       how="left", validate="one_to_one").rename(columns={"score": "gru"})
    if len(ref) != len(teste) or pred.gru.isna().any():
        raise ValueError("GRU e LightGBM não compartilham os mesmos pares e alvos")
    info = {"gru": metricas(pred, "gru")}
    for nome in ("dock12", "completo", "boruta"):
        inicio = perf_counter()
        atributos = FEATURE_COLS if nome == "dock12" else cols
        if nome == "boruta":
            atributos = selecionar(treino, cols, pasta)
        selecao = perf_counter() - inicio
        p = FIXO if nome == "dock12" else params
        inicio = perf_counter()
        m = modelo(p).fit(treino[atributos], treino.y)
        duracao = perf_counter() - inicio
        m.booster_.save_model(str(pasta / f"{nome}.txt"))
        x = teste[atributos]
        pred[nome] = m.predict_proba(x)[:, 1]
        info[nome] = dict(**metricas(pred, nome), n_atributos=len(atributos), params=p,
                          treino_s=duracao, selecao_s=selecao)
        if oficial and nome != "dock12":
            info[nome]["shap"] = explicar(m, x, teste, pasta, nome)
        print(pasta.name, nome, len(atributos), "AP", info[nome]["ap"], flush=True)
    pred.to_csv(pasta / "previsoes.csv", index=False)
    return info


def executar(base, saida):
    if json.loads((base / "ambiente.json").read_text())["seed_dados"] != 0:
        raise ValueError("Base da V1 esperada")
    saida.mkdir(parents=True, exist_ok=False)
    arquivos = [base / "dados" / f for f in ("eventos.csv", "rotulos_eventos.csv")]
    fontes = [Path(__file__), Path(__file__).with_name("atributos.py"), RAIZ / "case/comum.py",
              RAIZ / "case/features_tabulares.py"]
    dados = dict(seed=SEED, seed_dados=0, dados_sha256=hash_arquivos(arquivos),
                 codigo_sha256=hash_arquivos(fontes),
                 versoes={k: version(k) for k in ("lightgbm", "optuna", "Boruta", "pandas",
                                                  "numpy", "scikit-learn", "scipy")})
    ev, rotulos = carregar(base / "dados")
    a = amostras(ev, rotulos).sort_values(["corte", "entity_id"]).reset_index(drop=True)
    inicio = perf_counter()
    df = construir(ev, rotulos, a)
    dados["preparo_s"] = perf_counter() - inicio
    pd.testing.assert_frame_equal(df[list(METADADOS)], a)
    fornecidas = features(ev, rotulos, a)
    np.testing.assert_allclose(df[FEATURE_COLS], fornecidas[FEATURE_COLS], atol=1e-9)
    cols = [c for c in df if c not in METADADOS]
    if (len(df) != 10000 or df.duplicated(CHAVE).any() or not df.columns.is_unique
            or np.isinf(df[cols].to_numpy()).any()):
        raise ValueError("Base inconsistente")
    print(len(df), "amostras,", len(cols), "variáveis; 12 colunas originais conferidas", flush=True)
    df.to_csv(saida / "atributos.csv.gz", index=False)
    treino = df.loc[df.corte.isin([60, 90, 120])]
    teste = df.loc[df.corte.isin([150, 180])]
    inicio = perf_counter()
    params = ajustar(treino, cols, saida)
    dados["ajuste_s"] = perf_counter() - inicio
    print("Optuna concluído", params, flush=True)
    dados["oficial"] = comparar(treino, teste, cols, params, base / "R4/previsoes.csv",
                                 saida / "oficial", True)
    dados["operacional150"] = comparar(elegiveis(treino, 150), teste.loc[teste.corte == 150],
                                       cols, FIXO, base / "T150/previsoes.csv",
                                       saida / "operacional150", False)
    if hash_arquivos(arquivos) != dados["dados_sha256"] or hash_arquivos(fontes) != dados["codigo_sha256"]:
        raise ValueError("Os dados ou os fontes mudaram durante o ajuste")
    salvar(saida / "resumo.json", dados)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/v1")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/challenger")
    args = cli.parse_args()
    executar(args.base.resolve(), args.saida.resolve())
