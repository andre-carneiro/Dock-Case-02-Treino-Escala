"""Gera dados sinteticos para o case.

Uso: python gerar_dados.py --seed 0 --saida dados
Saidas: eventos.csv e rotulos_eventos.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd

DIAS, ATRASO_MAX = 240, 21


def gerar(seed=0, n_ent=2000, k=4):
    r = np.random.default_rng(seed)
    n_mcc, n_merch = 60, 4000
    pref_mcc = r.dirichlet(np.ones(n_mcc) * 0.3, k)
    pref_merch = r.dirichlet(np.ones(n_merch) * 0.05, k)
    mu = np.array([3.0, 3.6, 4.2, 3.3])
    taxa = np.array([0.35, 0.5, 0.8, 0.45])
    base = np.array([-7.2, -6.5, -5.2, -6.8])
    prof = r.integers(0, k, n_ent)
    frag = r.normal(0, 0.7, n_ent)
    ev, lab, eid = [], [], 0

    for e in range(n_ent):
        p = prof[e]
        n = r.poisson(taxa[p] * DIAS)
        ts = np.sort(r.uniform(0, DIAS, n))
        mcc = r.choice(n_mcc, n, p=pref_mcc[p])
        merch = r.choice(n_merch, n, p=pref_merch[p])
        valor = np.exp(r.normal(mu[p], 0.7, n))
        canal = (r.random(n) < 0.3 + 0.1 * p).astype(int)
        shift = np.where(ts >= 120, 0.9 if p == 1 else 0.0, 0.0)
        z = base[p] + frag[e] + shift + 0.8 * (np.log(valor) - mu[p]) + 0.6 * canal
        fr = r.random(n) < 1 / (1 + np.exp(-z))
        valor = np.where(fr, valor * np.exp(r.normal(0.5, 0.3, n)), valor)
        conf = np.where(fr, ts + r.uniform(3, ATRASO_MAX, n), np.nan)
        ids = np.arange(eid, eid + n)
        eid += n
        ev.append(pd.DataFrame({"entity_id": e, "event_id": ids, "ts": ts, "mcc": mcc,
                                "merchant": merch, "valor": valor, "canal": canal}))
        lab.append(pd.DataFrame({"event_id": ids, "entity_id": e,
                                 "is_fraud": fr.astype(int), "ts_confirmacao": conf}))

    return pd.concat(ev, ignore_index=True), pd.concat(lab, ignore_index=True), prof


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--saida", default="dados")
    a = p.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    eventos, rotulos, _ = gerar(a.seed)
    eventos.to_csv(f"{a.saida}/eventos.csv", index=False)
    rotulos.to_csv(f"{a.saida}/rotulos_eventos.csv", index=False)
    print(len(eventos), "eventos;", eventos.entity_id.nunique(), "entidades; fraude por evento =",
          round(rotulos.is_fraud.mean(), 5))
