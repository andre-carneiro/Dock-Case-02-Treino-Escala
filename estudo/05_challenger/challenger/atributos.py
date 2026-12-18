"""Atributos tabulares por entidade, disponíveis no instante de cada corte."""
import numpy as np
import pandas as pd

from comum import ATRASO_MAX
from features_tabulares import FEATURE_COLS


JANELAS = (5, 10, 20, 30, 50, 60)
PERCENTIS = (1, 5, 25, 50, 75, 95, 99)
METADADOS = ("entity_id", "corte", "y", "rotulo_disponivel_em")


def _razao(num, den):
    return num.div(den.where(den.ne(0)))


def _por_entidade(df):
    return df.groupby("entity_id", sort=False, observed=True)


def _categorias(eventos, campo, n):
    """Concentração por participação no número de transações."""
    contagem = eventos.groupby(["entity_id", campo], sort=False, observed=True).size()
    grupos = contagem.groupby(level=0, sort=False)
    return {
        f"{campo}_n": grupos.size(),
        f"{campo}_top": _razao(grupos.max(), n),
        f"{campo}_hhi": _razao(contagem.pow(2).groupby(level=0, sort=False).sum(), n.pow(2)),
    }


def _janela(hist, conf, entidades, c, w):
    atual = hist.loc[hist.ts > c - w]
    anterior = hist.loc[(hist.ts > c - 2 * w) & (hist.ts <= c - w)]
    g, ant = _por_entidade(atual), _por_entidade(anterior)
    n = g.size().reindex(entidades, fill_value=0)
    soma = g.valor.sum().reindex(entidades, fill_value=0)
    canal = g.canal.mean()

    # O primeiro evento de cada entidade na janela não tem intervalo interno.
    gap = g.ts.diff()
    intervalos = gap.groupby(atual.entity_id, sort=False)
    probs = [p / 100 for p in PERCENTIS]
    quantis = g.valor.quantile(probs).unstack().reindex(columns=probs)
    por_dia = atual.groupby(["entity_id", "dia"], sort=False, observed=True).size()
    dias = por_dia.groupby(level=0, sort=False)
    merchants = _categorias(atual, "merchant", n)
    novos = g.primeira.sum()
    dados = {
        "n": n,
        "v_min": g.valor.min(),
        **{f"v_p{p:02d}": quantis[p / 100] for p in PERCENTIS},
        "v_max": g.valor.max(),
        "v_soma": soma,
        "v_media": g.valor.mean(),
        "v_dp": g.valor.std(),
        "gap_min": intervalos.min(),
        "gap_med": intervalos.mean(),
        "gap_max": intervalos.max(),
        "gap_dp": intervalos.std(),
        "rec": c - g.ts.max(),
        "vel": n / w,
        "dias": dias.size(),
        "pico_dia": dias.max(),
        "canal": canal,
        "canal_troca": g.canal.diff().abs().groupby(atual.entity_id, sort=False).mean(),
        **merchants,
        **_categorias(atual, "mcc", n),
        "novos": novos,
        "frac_novos": _razao(novos, merchants["merchant_n"]),
        "conf": _por_entidade(conf.loc[conf.ts_confirmacao > c - w]).size(),
        "r_n": _razao(n, ant.size()),
        "r_soma": _razao(soma, ant.valor.sum()),
        "d_lv": g.lv.mean() - ant.lv.mean(),
        "d_canal": canal - ant.canal.mean(),
    }
    if w == 30:  # n_30 e canal_30 já saem desta janela.
        dados.update(lv_med=g.lv.mean(), lv_max=g.lv.max())
    bloco = pd.DataFrame(dados, index=entidades)
    contagens = ["dias", "pico_dia", "merchant_n", "mcc_n", "novos", "conf"]
    bloco[contagens] = bloco[contagens].fillna(0)
    return bloco.add_suffix(f"_{w}")


def _no_corte(eventos, rotulos, entidades, c):
    hist = eventos.loc[eventos.ts <= c].copy()
    # Uma única primeira ocorrência por par, mesmo com empates ou repetições.
    hist["primeira"] = ~hist.duplicated(["entity_id", "merchant"])
    disponiveis = rotulos.loc[rotulos.ts_confirmacao <= c]
    positivas = disponiveis.loc[disponiveis.is_fraud == 1,
                                ["entity_id", "event_id", "ts_confirmacao"]]
    conf = positivas.merge(hist[["entity_id", "event_id", "ts"]],
                           on=["entity_id", "event_id"], how="inner", validate="one_to_one")
    maduras = _por_entidade(hist.loc[hist.ts <= c - ATRASO_MAX]).size()
    fr_maduras = _por_entidade(conf.loc[conf.ts <= c - ATRASO_MAX]).size()

    g = _por_entidade(hist)
    g90 = _por_entidade(hist.loc[hist.ts > c - 90])
    fraudes = _por_entidade(conf)
    geral = pd.DataFrame({
        "n_90": g90.size(),
        "lv_med_90": g90.lv.mean(),
        "lv_max_90": g90.lv.max(),
        "canal_90": g90.canal.mean(),
        "n_tot": g.size(),
        "mcc_distintos": g.mcc.nunique(),
        "lv_med_tot": g.lv.mean(),
        "fraudes_confirmadas": fraudes.size(),
        "lv_dp_tot": g.lv.std(),
        "canal_tot": g.canal.mean(),
        "rec_tot": c - g.ts.max(),
        "rec_conf": c - fraudes.ts_confirmacao.max(),
        "taxa_madura": _razao(fr_maduras.reindex(maduras.index, fill_value=0), maduras),
    }, index=entidades)
    blocos = [_janela(hist, conf, entidades, c, w) for w in JANELAS]
    dados = pd.concat([geral, *blocos], axis=1, verify_integrity=True)
    dados[FEATURE_COLS] = dados[FEATURE_COLS].fillna(0)
    extras = [nome for nome in dados if nome not in FEATURE_COLS]
    return dados[FEATURE_COLS + extras].astype(float)


def construir(eventos, rotulos, amostras):
    """Preserva índice e ordem das amostras; somente as colunas após METADADOS são X."""
    meta = amostras.loc[:, list(METADADOS)]
    colunas = ["entity_id", "event_id", "ts", "valor", "canal", "merchant", "mcc"]
    ev = eventos.loc[:, colunas].astype({"ts": float, "valor": float, "canal": float})
    ev = ev.sort_values(["entity_id", "ts", "event_id"]).reset_index(drop=True)
    ev["lv"] = np.log(ev.valor.clip(lower=1e-8))
    ev["dia"] = np.floor(ev.ts)

    # Agrupar por posição evita expandir chaves repetidas ou perder índices duplicados.
    partes = []
    for c, grupo in meta.reset_index(drop=True).groupby("corte", sort=False):
        entidades = pd.Index(grupo.entity_id.unique(), name="entity_id")
        bloco = _no_corte(ev, rotulos, entidades, c)
        partes.append(bloco.reindex(grupo.entity_id).set_axis(grupo.index))
    if not partes:
        entidades = pd.Index(meta.entity_id, name="entity_id")
        partes.append(_no_corte(ev.iloc[:0], rotulos.iloc[:0], entidades, 0))
    x = pd.concat(partes).sort_index().set_axis(meta.index)
    return pd.concat([meta, x], axis=1, verify_integrity=True)
