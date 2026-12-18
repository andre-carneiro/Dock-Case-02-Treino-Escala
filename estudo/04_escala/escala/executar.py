"""Fatorial de CPU do R4. Na raiz: ./ativar.sh -m escala.executar [--retomar]."""
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
import caminho
caminho.ativar()

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
from datetime import datetime
import hashlib
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import platform
import random

import numpy as np
import torch

from ablacao.executar import hash_arquivos, salvar
from experimentos import RAIZ, executar
from revisao.dados import lotes

CONFIGS = {f"P{p}T{t}": (p, t) for p, t in product((1, 2, 4), repeat=2)}
SEED = 11
PASSOS = 300
ORDEM = 2026


def agenda():
    """90 ordens de Williams + 5 pares espelhados para as 10 rodadas finais."""
    rng = random.Random(ORDEM)
    nomes = list(CONFIGS)
    ordens = []
    for _ in range(5):
        rng.shuffle(nomes)
        ciclo = [[nomes[(j + k) % 9] for k in (0, 1, 8, 2, 7, 3, 6, 4, 5)]
                 for j in range(9)]
        ciclo += [linha[::-1] for linha in ciclo]
        rng.shuffle(ciclo)
        ordens.extend(ciclo)
    rng.shuffle(nomes)
    # O espelhamento mantém a posição central: cinco nomes aparecem nela duas vezes.
    extra = []
    for j in range(5):
        esquerda = [nomes[(j + k + 1) % 5] for k in range(4)]
        direita = [nomes[5 + (j + k) % 4] for k in range(4)]
        linha = esquerda + [nomes[j]] + direita[::-1]
        extra.extend([linha, linha[::-1]])
    rng.shuffle(extra)
    ordens.extend(extra)
    assert len(ordens) == 100 and all(sorted(r) == sorted(CONFIGS) for r in ordens)
    for pos, col in enumerate(zip(*ordens)):
        assert set(Counter(col).values()) == ({10, 12} if pos == 4 else {11, 12})
    assert all(sum(r.index(a) < r.index(b) for r in ordens) == 50
               for a, b in combinations(nomes, 2))
    return ordens


def percursos():
    """Reconstituir os lotes globais e as assinaturas gravadas por rank no R4."""
    esperado = {}
    referencia = None
    for p in (1, 2, 4):
        hashes = [b""] * p
        globais = []
        epoca = 0
        while len(globais) < PASSOS:
            ranks = [lotes(range(6000), r, p, SEED, epoca, 128 // p) for r in range(p)]
            for partes in zip(*ranks, strict=True):
                for r, ids in enumerate(partes):
                    hashes[r] = hashlib.sha256(hashes[r] + np.asarray(ids, dtype="<i8").tobytes()).digest()
                # DistributedSampler atribui ao rank r os índices r, r+p, r+2p, ...
                globais.append(np.asarray(partes).T.ravel().tolist())
                if len(globais) == PASSOS:
                    break
            epoca += 1
        if sum(map(len, globais)) != 38304 or (referencia is not None and referencia != globais):
            raise ValueError("Lotes globais divergentes entre topologias")
        referencia = globais
        esperado[str(p)] = [h.hex() for h in hashes]
    return esperado


def protocolo(base):
    if json.loads((base / "ambiente.json").read_text())["seed_dados"] != 0:
        raise ValueError("Usar a base oficial, semente 0")
    fontes = ["estudo/04_escala/escala/executar.py", "estudo/02_preparo/ablacao/executar.py",
              "estudo/01_revisao/experimentos.py", "case/treino.py",
              "estudo/01_revisao/revisao/treino.py", "estudo/01_revisao/revisao/dados.py",
              "estudo/01_revisao/revisao/checkpoint.py"]
    return dict(versao="R4", seed_treino=SEED, seed_ordem=ORDEM, seed_dados=0, passos=PASSOS,
                lote_global=128, ordens=agenda(), percursos=percursos(),
                sistema=platform.platform(), cpus=os.cpu_count(), python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__,
                dados_sha256=hash_arquivos(sorted((base / "blocos").iterdir())),
                codigo_sha256=hash_arquivos([RAIZ / f for f in fontes]))


def conferir(pasta, plano, rodada, pos, nome):
    m = json.loads((pasta / "medicao.json").read_text())
    p, t = CONFIGS[nome]
    esperado = dict(versao="R4", seed_treino=SEED, passos=PASSOS, nproc=p, lote_local=128 // p,
                    threads_por_processo=t, n_treino=6000, exemplos=38304,
                    epoca_0=dict(consumidos=6000, unicos=6000, repetidos=0))
    if any(m[k] != v for k, v in esperado.items()):
        raise ValueError(f"Configuração ou cobertura incorreta: {pasta}")
    if [r["percurso_sha256"] for r in m["ranks"]] != plano["percursos"][str(p)]:
        raise ValueError(f"Ordem dos exemplos divergente: {pasta}")
    if not (0 <= m["ap"] <= 1 and sum(c["n"] for c in m["cortes"].values()) == 4000
            and 0 < m["treino_s"] < m["tempo_s"] and math.isfinite(m["tempo_s"])
            and math.isclose(m["exemplos_s"], 38304 / m["treino_s"])):
        raise ValueError(f"Medições inconsistentes: {pasta}")
    campos = ("nproc", "threads_por_processo", "lote_local", "tempo_s", "treino_s", "exemplos",
              "exemplos_s", "avaliacao_s", "rss_pico_mib", "cpu_media_pct", "ap")
    return dict(rodada=rodada, posicao=pos, configuracao=nome, threads_totais=p*t,
                **{k: m[k] for k in campos},
                **{f"max_{k}": max(r[k] for r in m["ranks"]) for k in
                   ("leitura_s", "forward_s", "backward_ddp_s", "checkpoint_s", "barreira_final_s")})


def bateria(base, destino, retomar):
    plano = protocolo(base)
    arquivo = destino / "protocolo.json"
    if retomar:
        if json.loads(arquivo.read_text()) != plano:
            raise ValueError("Ambiente, dados, código ou agenda diferentes")
    else:
        destino.mkdir(parents=True, exist_ok=False)
        salvar(arquivo, plano)
    status = destino / "status.json"
    linhas = []
    for i, ordem in enumerate(plano["ordens"], 1):
        for pos, nome in enumerate(ordem, 1):
            pasta = destino / "execucoes" / f"{i:03d}" / nome
            if not (pasta / "medicao.json").exists():
                agora = datetime.now().astimezone()
                salvar(status, dict(estado="treinando", rodada=i, posicao=pos, atual=nome,
                                    concluidas=len(linhas), inicio=agora.isoformat()))
                if pasta.exists():
                    pasta.rename(pasta.with_name(f"{nome}_incompleta_{agora:%Y%m%d_%H%M%S}"))
                p, t = CONFIGS[nome]
                cmd = ["-m", "revisao.treino", "--dados", os.path.relpath(base / "blocos", pasta),
                       "--versao", "R4", "--seed", str(SEED), "--passos", str(PASSOS),
                       "--nproc", str(p), "--threads", str(t), "--lote", str(128 // p)]
                with (destino / "processos.log").open("a") as log, redirect_stdout(log):
                    print(agora.isoformat(), i, pos, flush=True)
                    executar(pasta, cmd, threads=t)
            linhas.append(conferir(pasta, plano, i, pos, nome))
        tmp = destino / "medicoes.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas[0]))
            writer.writeheader()
            writer.writerows(linhas)
        tmp.replace(destino / "medicoes.csv")
        print(f"Rodada {i}/100: {len(linhas)} medições verificadas", flush=True)
    if protocolo(base) != plano:
        raise ValueError("Dados ou código alterados durante a bateria")
    salvar(status, dict(estado="concluido", concluidas=len(linhas), rodadas=100))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/v1")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/escala_900")
    cli.add_argument("--retomar", action="store_true")
    args = cli.parse_args()
    bateria(args.base.resolve(), args.saida.resolve(), args.retomar)
