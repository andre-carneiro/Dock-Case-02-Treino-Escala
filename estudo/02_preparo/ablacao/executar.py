"""Benchmark de preparo em rodadas pareadas. Na raiz: ./ativar.sh -m ablacao.executar."""
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
import caminho
caminho.ativar()

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import random
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experimentos import RAIZ, executar

VERSOES = ("P0", "PA", "PB", "PC", "PD", "PALL")
BASE = RAIZ / "runs/v1"
DESTINO = RAIZ / "runs/ablacao_600"


def ordens(seed=2026):
    """Quadrado de Williams: 16 ciclos completos, mais dois pares espelhados."""
    rng = random.Random(seed)
    resultado = []
    for ciclo in range(17):
        nomes = list(VERSOES)
        rng.shuffle(nomes)
        linhas = [[nomes[(k + j) % 6] for j in (0, 1, 5, 2, 4, 3)] for k in range(6)]
        if ciclo == 16:
            # As linhas k e k+3 são inversas. Cada posição recebe 16 ou 17 de cada versão.
            linhas = [linhas[k] for k in (0, 3, 1, 4)]
        rng.shuffle(linhas)
        resultado.extend(linhas)
    return resultado


def salvar(arquivo, dados):
    tmp = arquivo.with_suffix(".tmp")
    tmp.write_text(json.dumps(dados, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(arquivo)


def hash_arquivos(arquivos):
    h = hashlib.sha256()
    for p in arquivos:
        h.update(p.name.encode() + b"\0")
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def protocolo():
    codigo = ["case/prep_pipeline.py", "case/comum.py", "estudo/01_revisao/revisao/preparo.py",
              "estudo/01_revisao/experimentos.py", "estudo/02_preparo/ablacao/variantes.py",
              "estudo/02_preparo/ablacao/executar.py"]
    return {"seed_dados": 0, "seed_ordem": 2026, "ordens": ordens(),
            "dados_sha256": hash_arquivos([BASE / "dados" / nome for nome in
                                          ("eventos.csv", "rotulos_eventos.csv")]),
            "codigo_sha256": hash_arquivos([RAIZ / nome for nome in codigo]),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "maquina": platform.platform(), "threads": 1, "bootstrap": 10000, "seed_ic": 42,
            "estatistica": "mediana das razoes P0/Px por rodada",
            "ic95": "bootstrap circular de blocos de 6 rodadas; sensibilidade iid e 12 rodadas"}


def validar_piloto(pasta):
    """Igualdade sem tolerância com o bloco oficial já auditado da V1."""
    ref = BASE / "blocos"
    if json.loads((pasta / "preparo.json").read_text()) != json.loads((ref / "preparo.json").read_text()):
        raise ValueError("Metadados divergentes")
    ix = pd.read_csv(pasta / "indice.csv")
    pd.testing.assert_frame_equal(ix, pd.read_csv(ref / "indice.csv"), check_exact=True)
    x = np.load(ref / "X.npy", mmap_mode="r")
    n = np.load(ref / "lengths.npy")
    if (pasta / "X.npy").exists():
        np.testing.assert_array_equal(np.load(pasta / "X.npy"), x, strict=True)
        np.testing.assert_array_equal(np.load(pasta / "lengths.npy"), n, strict=True)
    else:
        for row in ix.itertuples(index=False):
            with np.load(pasta / f"s{row.i}.npz") as d:
                np.testing.assert_array_equal(d["X"], x[row.i], strict=True)
                np.testing.assert_equal(d["length"].item(), n[row.i])
                np.testing.assert_equal(d["y"].item(), row.y)
                np.testing.assert_array_equal(d["mask"], np.arange(x.shape[1]) < n[row.i])
    return len(ix)


def medir(destino, variante, rodada, posicao, referencia):
    cmd = ["-m", "ablacao.variantes", "--variante", variante]
    if variante in ("P0", "PALL"):
        cmd = ["-m", "prep_pipeline" if variante == "P0" else "revisao.preparo"]
    cmd.extend(["--dados", str(BASE / "dados"), "--saida", "saida"])
    inicio = datetime.now().astimezone().isoformat()
    with TemporaryDirectory(dir=destino / "temporario") as tmp:
        pasta = Path(tmp) / variante
        with (destino / "logs" / "processos.log").open("a") as log, redirect_stdout(log):
            print(inicio, rodada, posicao, variante)
            executar(pasta, cmd)
            print((pasta / "execucao.log").read_text())
        registro = json.loads((pasta / "medicao.json").read_text())
        saida = pasta / "saida"
        if rodada == 0:
            registro["amostras_validadas"] = validar_piloto(saida)
        assinatura = hash_arquivos(sorted(saida.iterdir()))
        if rodada and assinatura != referencia:
            raise ValueError(f"Saída diferente do piloto em {variante}, rodada {rodada}")
        registro.update(inicio=inicio, rodada=rodada, posicao=posicao, variante=variante,
                        saida_sha256=assinatura)
    return registro


def bateria(destino, retomar=False):
    plano = protocolo()
    if not retomar:
        destino.mkdir(parents=True, exist_ok=False)
        for nome in ("logs", "temporario", "resultados"):
            (destino / nome).mkdir()
        salvar(destino / "protocolo.json", plano)
    elif plano != json.loads((destino / "protocolo.json").read_text()):
        raise ValueError("Ambiente, código, dados ou ordem alterados")

    for rodada, ordem in enumerate([list(VERSOES), *plano["ordens"]]):
        if rodada == 1:
            aquecimento = json.loads((destino / "logs/piloto.json").read_text())
            piloto = {r["variante"]: r["saida_sha256"] for r in aquecimento}
        arquivo = destino / "logs" / ("piloto.json" if not rodada else f"rodada_{rodada:03d}.json")
        if arquivo.exists():
            continue
        registros = []
        for pos, variante in enumerate(ordem, 1):
            estado = {"rodada": rodada, "posicao": pos, "variante": variante,
                      "medicoes_concluidas": (rodada - 1) * 6 + pos - 1 if rodada else 0,
                      "estado": "medindo" if rodada else "piloto"}
            salvar(destino / "status.json", estado)
            registro = medir(destino, variante, rodada, pos, piloto[variante] if rodada else None)
            registros.append(registro)
            if not rodada:
                print(f"Piloto {variante}: {registro['tempo_s']:.2f}s, {registro['amostras_validadas']} amostras OK", flush=True)
        salvar(arquivo, registros)
        if rodada:
            print(f"Rodada {rodada}/100: {6*rodada} medições verificadas", flush=True)
    if protocolo() != plano:
        raise ValueError("Dados, código ou ambiente mudaram durante a bateria")
    salvar(destino / "status.json", {"estado": "concluido", "medicoes_concluidas": 600})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--saida", type=Path, default=DESTINO)
    cli.add_argument("--retomar", action="store_true")
    args = cli.parse_args()
    bateria(args.saida.resolve(), args.retomar)
