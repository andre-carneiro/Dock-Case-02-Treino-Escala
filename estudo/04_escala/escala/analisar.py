"""Análise descritiva por rodada: python -m escala.analisar."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ablacao.executar import salvar
from experimentos import RAIZ


def resumir(pasta):
    plano = json.loads((pasta / "protocolo.json").read_text())
    status = json.loads((pasta / "status.json").read_text())
    dados = pd.read_csv(pasta / "medicoes.csv")
    ordens = [(i, j, c) for i, ordem in enumerate(plano["ordens"], 1)
              for j, c in enumerate(ordem, 1)]
    if (status["estado"] != "concluido" or len(dados) != 900 or
            list(dados[["rodada", "posicao", "configuracao"]].itertuples(index=False, name=None)) != ordens
            or not np.isfinite(dados.select_dtypes("number")).all().all()
            or not dados.exemplos.eq(38304).all()
            or not (dados.nproc * dados.lote_local).eq(128).all()
            or not (dados.nproc * dados.threads_por_processo).eq(dados.threads_totais).all()):
        raise ValueError("Medições incompletas ou incompatíveis com o protocolo")
    for p in (1, 2, 4):
        for t in (1, 2, 4):
            grupo = dados[(dados.nproc == p) & (dados.threads_por_processo == t)]
            if (len(grupo) != 100 or grupo.rodada.nunique() != 100 or
                    not grupo.configuracao.eq(f"P{p}T{t}").all()):
                raise ValueError(f"Repetições incorretas: P{p}T{t}")

    campos = ["treino_s", "tempo_s", "exemplos_s", "rss_pico_mib", "cpu_media_pct",
              "avaliacao_s", "max_backward_ddp_s", "max_leitura_s", "max_checkpoint_s"]
    grupos = dados.groupby("configuracao")
    resumo = grupos[campos].median()
    resumo["ap_min"] = grupos.ap.min()
    resumo["ap_max"] = grupos.ap.max()
    saida = {"rodadas": 100, "seed_treino": plano["seed_treino"],
             "medianas_e_extremos_ap": resumo.to_dict(orient="index")}
    for campo in ("treino_s", "tempo_s"):
        tempos = dados.pivot(index="rodada", columns="configuracao", values=campo)
        vitorias = tempos.eq(tempos.min(axis=1), axis=0).sum()
        pares = {}
        for a in tempos:
            for b in tempos:
                if a == b:
                    continue
                ganho = tempos[a] / tempos[b]
                pares[f"{a}_para_{b}"] = {
                    "ganho_mediano": float(ganho.median()),
                    "p25": float(ganho.quantile(.25)), "p75": float(ganho.quantile(.75)),
                    "reducao_mediana_pct": float((100 * (1 - 1 / ganho)).median()),
                    "economia_mediana_s": float((tempos[a] - tempos[b]).median()),
                    "mais_rapido": int((ganho > 1).sum())}
        # Contraste de interação em segundos: quanto muda o efeito de adicionar
        # threads quando também variamos a quantidade de processos?
        interacoes = {}
        for p in (2, 4):
            for t in (2, 4):
                dif = ((tempos[f"P{p}T{t}"] - tempos[f"P{p}T1"])
                       - (tempos[f"P1T{t}"] - tempos["P1T1"]))
                interacoes[f"P1_P{p}_T1_T{t}"] = {
                    "mediana_s": float(dif.median()), "positivas": int((dif > 0).sum())}
        saida[campo] = {"menor_mediana": tempos.median().idxmin(),
                        "vitorias_por_rodada": vitorias.to_dict(),
                        "pares": pares, "interacoes": interacoes}
    return saida


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/escala_900")
    pasta = cli.parse_args().base
    resultado = resumir(pasta)
    salvar(pasta / "resumo.json", resultado)
    print(pd.DataFrame.from_dict(resultado["medianas_e_extremos_ap"], orient="index").round(7).to_string())
    for campo in ("treino_s", "tempo_s"):
        r = resultado[campo]
        print(campo, r["menor_mediana"], r["vitorias_por_rodada"], r["interacoes"])
        for chave in ("P1T2_para_P2T1", "P1T1_para_P4T1", "P2T1_para_P4T1",
                      "P1T4_para_P4T1", "P2T2_para_P4T1", "P1T1_para_P1T4",
                      "P4T1_para_P4T4", "P4T2_para_P4T4"):
            print(chave, {k: round(v, 5) for k, v in r["pares"][chave].items()})
