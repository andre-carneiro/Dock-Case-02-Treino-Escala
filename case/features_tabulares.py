"""Features tabulares point-in-time por (entidade, corte)."""
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "n_30", "lv_med_30", "lv_max_30", "canal_30",
    "n_90", "lv_med_90", "lv_max_90", "canal_90",
    "n_tot", "mcc_distintos", "lv_med_tot", "fraudes_confirmadas",
]


def features(eventos, rotulos, amostras):
    out = []
    fr = rotulos.loc[rotulos.is_fraud == 1, ["entity_id", "ts_confirmacao"]]
    for c, a in amostras.groupby("corte"):
        e = eventos.loc[eventos.ts <= c].copy()
        e["lv"] = np.log(e.valor.clip(lower=1e-8))
        f = pd.DataFrame(index=a.entity_id.values)
        for janela in (30, 90):
            g = e.loc[e.ts > c - janela].groupby("entity_id")
            f[f"n_{janela}"] = g.size()
            f[f"lv_med_{janela}"] = g.lv.mean()
            f[f"lv_max_{janela}"] = g.lv.max()
            f[f"canal_{janela}"] = g.canal.mean()
        g = e.groupby("entity_id")
        f["n_tot"] = g.size()
        f["mcc_distintos"] = g.mcc.nunique()
        f["lv_med_tot"] = g.lv.mean()
        conf = fr.loc[fr.ts_confirmacao <= c].groupby("entity_id").size()
        f["fraudes_confirmadas"] = conf.reindex(f.index).fillna(0).values
        f = f.fillna(0)
        f["entity_id"] = f.index
        f["corte"] = c
        out.append(f.reset_index(drop=True))
    return amostras.merge(pd.concat(out, ignore_index=True), on=["entity_id", "corte"], how="left")
