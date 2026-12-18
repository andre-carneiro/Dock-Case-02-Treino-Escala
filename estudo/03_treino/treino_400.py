"""100 sementes × R1–R4 em CPU. Só treino, conferência de igualdade e exportação bruta."""
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import caminho
caminho.ativar()

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random

from ablacao.executar import hash_arquivos, salvar
from experimentos import RAIZ, treino
from revisao.validar import validar_treinos

VERSOES = ("R1", "R2", "R3", "R4")


def agenda(seed_ordem=2026):
    """25 quadrados de Williams completos, com a ordem das sementes sorteada."""
    rng = random.Random(seed_ordem)
    sementes = list(range(1, 101))
    rng.shuffle(sementes)
    ordens = []
    for _ in range(25):
        nomes = list(VERSOES)
        rng.shuffle(nomes)
        ciclo = [[nomes[(j + k) % 4] for k in (0, 1, 3, 2)] for j in range(4)]
        rng.shuffle(ciclo)
        ordens.extend(ciclo)
    return [{"seed": s, "ordem": ordem} for s, ordem in zip(sementes, ordens, strict=True)]


def plano(base):
    arquivos = [base / "ambiente.json"]
    for pasta in ("shards", "blocos"):
        arquivos.extend(sorted((base / pasta).iterdir()))
    if json.loads(arquivos[0].read_text())["seed_dados"] != 0:
        raise ValueError("A bateria requer a base oficial gerada com seed 0")
    fontes = ["case/treino.py", "estudo/01_revisao/experimentos.py",
              "estudo/03_treino/treino_400.py", "estudo/01_revisao/revisao/dados.py",
              "estudo/01_revisao/revisao/treino.py", "estudo/01_revisao/revisao/checkpoint.py",
              "estudo/01_revisao/revisao/validar.py"]
    return {"seed_dados": 0, "seed_ordem": 2026, "rodadas": agenda(), "passos": 300,
            "nproc": 2, "lote_local": 64, "threads_por_processo": 1,
            "dados_sha256": hash_arquivos(arquivos),
            "codigo_sha256": hash_arquivos([RAIZ / f for f in fontes])}


def extrair(pasta, seed, versao, rodada, posicao):
    m = json.loads((pasta / "medicao.json").read_text())
    esperado = (seed, versao, 300, 2, 64, 6000, 38304)
    if tuple(m[k] for k in ("seed_treino", "versao", "passos", "nproc", "lote_local",
                            "n_treino", "exemplos")) != esperado:
        raise ValueError(f"Configuração ou contagem inesperada: {pasta}")
    campos = ("seed_treino", "versao", "tempo_s", "treino_s", "exemplos", "exemplos_s",
              "avaliacao_s", "rss_pico_mib", "cpu_media_pct", "ap")
    linha = {"rodada": rodada, "posicao": posicao, **{k: m[k] for k in campos}}
    linha.update({f"epoca0_{k}": v for k, v in m["epoca_0"].items()})
    for corte, info in m["cortes"].items():
        linha[f"ap_{corte}"] = info["ap"]
    for rank, r in enumerate(m["ranks"]):
        for campo in ("leitura_s", "leitura_p95_ms", "checkpoint_s", "backward_ddp_s"):
            linha[f"rank{rank}_{campo}"] = r[campo]
    return linha


def executar(base, saida, retomar=False):
    protocolo = plano(base)
    arquivo = saida / "protocolo.json"
    if retomar:
        if json.loads(arquivo.read_text()) != protocolo:
            raise ValueError("Dados, código ou ordem divergentes")
    else:
        saida.mkdir(parents=True, exist_ok=False)
        salvar(arquivo, protocolo)
    raizes = saida / "execucoes"
    status = saida / "status.json"
    linhas = []
    verificacoes = {}
    for i, bloco in enumerate(protocolo["rodadas"], 1):
        seed = bloco["seed"]
        sufixo = f"_{seed:03d}"
        for pos, v in enumerate(bloco["ordem"], 1):
            nome = v + sufixo
            pasta = raizes / nome
            if not (pasta / "medicao.json").exists():
                salvar(status, {"estado": "treinando", "rodada": i, "atual": nome,
                                "concluidas": len(linhas), "inicio": datetime.now().isoformat()})
                dados = base / ("shards" if v in ("R1", "R2") else "blocos")
                # experimentos.treino resolve "../dados" a partir da pasta do treino.
                treino(raizes, nome, v, seed=seed, dados=os.path.relpath(dados, raizes))
            linhas.append(extrair(pasta, seed, v, i, pos))
        verificacoes[str(seed)] = validar_treinos(raizes, sufixo)
        salvar(saida / "equivalencia.json", verificacoes)
        print(f"Rodada {i}/100: {len(linhas)} treinos, seed {seed} conferida", flush=True)
    if plano(base) != protocolo:
        raise ValueError("Base ou código alterado durante as execuções")
    with (saida / "medicoes.csv").open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    salvar(status, {"estado": "concluido", "concluidas": len(linhas),
                    "sementes_conferidas": len(verificacoes)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=RAIZ / "runs/v1")
    cli.add_argument("--saida", type=Path, default=RAIZ / "runs/treino_400")
    cli.add_argument("--retomar", action="store_true")
    args = cli.parse_args()
    executar(args.base.resolve(), args.saida.resolve(), args.retomar)
