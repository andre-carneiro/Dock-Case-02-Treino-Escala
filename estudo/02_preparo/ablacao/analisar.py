"""Consolida apenas rodadas completas e compara tempos dentro da mesma rodada."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ablacao.executar import DESTINO, VERSOES, salvar


def ler(base):
    def carregar(nome):
        return json.loads((base / nome).read_text())

    if carregar("status.json") != {"estado": "concluido", "medicoes_concluidas": 600}:
        raise ValueError("A bateria não terminou")
    plano = carregar("protocolo.json")
    piloto = {r["variante"]: r for r in carregar("logs/piloto.json")}
    if len(plano["ordens"]) != 100 or set(piloto) != set(VERSOES):
        raise ValueError("Protocolo ou piloto incompleto")
    registros = []
    for numero, ordem in enumerate(plano["ordens"], 1):
        rodada = carregar(f"logs/rodada_{numero:03d}.json")
        if sorted(ordem) != sorted(VERSOES) or [r["variante"] for r in rodada] != ordem:
            raise ValueError(f"Rodada {numero}: ordem ou variantes incorretas")
        for pos, r in enumerate(rodada, 1):
            ref = piloto[r["variante"]]
            if (r["rodada"], r["posicao"]) != (numero, pos):
                raise ValueError(f"Rodada {numero}: registro fora de posição")
            if ref["amostras_validadas"] != 10000 or r["saida_sha256"] != ref["saida_sha256"]:
                raise ValueError(f"Rodada {numero}: saída não validada")
            if not np.isfinite(r["tempo_s"]) or r["tempo_s"] <= 0:
                raise ValueError(f"Rodada {numero}: duração inválida")
            registros.append(r)
    return plano, pd.DataFrame(registros)


def intervalos(razoes, tamanho, repeticoes, seed):
    """A mesma seleção de rodadas para todas as razões; 1 = bootstrap iid."""
    rng = np.random.default_rng(seed)
    # As chaves são contrastes; cada vetor contém uma observação por rodada.
    n = len(next(iter(razoes.values())))
    if n < tamanho or any(len(s) != n for s in razoes.values()):
        raise ValueError("Séries incompatíveis com o bloco ou com o pareamento")
    blocos = (n + tamanho - 1) // tamanho
    inicio = rng.integers(n, size=(repeticoes, blocos, 1))
    ids = ((inicio + np.arange(tamanho)) % n).reshape(repeticoes, -1)[:, :n]
    return {v: np.percentile(np.median(s[ids], axis=1), [2.5, 97.5]).tolist()
            for v, s in razoes.items()}


def resumir(df, plano):
    tempos = df.pivot(index="rodada", columns="variante", values="tempo_s")
    pos = df.pivot(index="rodada", columns="variante", values="posicao")
    razoes = {v: (tempos.P0 / tempos[v]).to_numpy() for v in VERSOES[1:]}
    ic = {k: intervalos(razoes, k, plano["bootstrap"], plano["seed_ic"]) for k in (1, 6, 12)}
    resultado = {}
    for v in VERSOES:
        grupo = df.loc[df.variante == v]
        resumo = {
            "n": len(grupo),
            "tempo_mediano_s": float(tempos[v].median()),
            "tempo_p05_p95_s": tempos[v].quantile([.05, .95]).tolist(),
            "rss_pico_mediano_mib": float(grupo.rss_pico_mib.median()),
            "cpu_mediana_pct": float(grupo.cpu_media_pct.median()),
        }
        resultado[v] = resumo
        if v == "P0":
            continue
        s = razoes[v]
        antes = (pos.P0 < pos[v]).to_numpy()
        if antes.sum() != 50:
            raise ValueError(f"Ordem não balanceada: P0 vs {v}")
        resumo.update(
            ganho_mediano=float(np.median(s)),
            reducao_mediana_pct=float(np.median(100 * (1 - 1 / s))),
            ic95=ic[6][v], ic95_iid=ic[1][v], ic95_bloco12=ic[12][v],
            mais_rapida=int((s > 1).sum()),
            ganho_p0_antes=float(np.median(s[antes])),
            ganho_p0_depois=float(np.median(s[~antes])),
            ganho_por_quarto=np.median(s.reshape(4, 25), axis=1).tolist(),
            autocorrelacao_lag1=float(np.corrcoef(s[:-1], s[1:])[0, 1])
            if s[:-1].std() > 0 and s[1:].std() > 0 else None,
        )
    return resultado


def analisar(base, destino):
    plano, df = ler(base)
    resumo = resumir(df, plano)
    destino.mkdir(parents=True, exist_ok=True)
    colunas = ["rodada", "posicao", "variante", "inicio", "tempo_s", "rss_pico_mib",
               "cpu_media_pct", "threads_por_processo", "intervalo_s", "saida_sha256"]
    df[colunas].to_csv(destino / "medicoes.csv", index=False)
    salvar(destino / "protocolo.json", plano)
    salvar(destino / "resumo.json", resumo)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=DESTINO)
    cli.add_argument("--destino", type=Path)
    args = cli.parse_args()
    analisar(args.base, args.destino or args.base / "resultados")
