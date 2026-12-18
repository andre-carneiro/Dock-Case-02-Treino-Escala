"""Contrato de dados comum para o case."""
import pandas as pd

CORTES = [60, 90, 120, 150, 180]
JANELA = 30
ATRASO_MAX = 21


def carregar(pasta):
    return pd.read_csv(f"{pasta}/eventos.csv"), pd.read_csv(f"{pasta}/rotulos_eventos.csv")


def amostras(eventos, rotulos, cortes=CORTES):
    """Uma linha por (entidade, corte), com target nos 30 dias seguintes."""
    fraudes = rotulos.loc[rotulos.is_fraud == 1, ["event_id", "entity_id"]].merge(
        eventos[["event_id", "entity_id", "ts"]],
        on=["event_id", "entity_id"],
        how="inner",
        validate="one_to_one",
    )
    linhas = []
    for c in cortes:
        ativos = eventos.loc[eventos.ts <= c, "entity_id"].drop_duplicates()
        positivos = set(fraudes.loc[(fraudes.ts > c) & (fraudes.ts <= c + JANELA), "entity_id"])
        linhas.append(pd.DataFrame({
            "entity_id": ativos.to_numpy(),
            "corte": c,
            "y": [int(e in positivos) for e in ativos],
            "rotulo_disponivel_em": c + JANELA + ATRASO_MAX,
        }))
    return pd.concat(linhas, ignore_index=True)
