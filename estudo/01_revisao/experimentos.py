"""Orquestra o case em subprocessos isolados, inclusive a referência intacta."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
from time import perf_counter

import psutil

import caminho

RAIZ = caminho.ativar()
INTERVALO = 0.1  # segundos entre amostras de recursos


def recursos(processo, tempos):
    """Soma RSS instantâneo e registra a última leitura de CPU de cada PID."""
    memoria = 0
    try:
        processos = [processo, *processo.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    for p in processos:
        try:
            with p.oneshot():
                cpu = p.cpu_times()
                tempos[p.pid] = cpu.user + cpu.system
                memoria += p.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return memoria


def executar(pasta, comando, *, threads=1):
    """Cada medição tem diretório exclusivo; nunca reutilizar um resultado antigo."""
    pasta.mkdir(parents=True, exist_ok=False)
    ambiente = dict(os.environ, PYTHONPATH=caminho.pythonpath(), PYTHONUNBUFFERED="1")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        ambiente[var] = str(threads)
    print(f"{pasta.name}: {shlex.join(comando)}", flush=True)
    log = pasta / "execucao.log"
    tempos_cpu = {}
    pico = 0
    inicio = perf_counter()
    with log.open("w", encoding="utf-8") as saida:
        with subprocess.Popen([sys.executable, *comando], cwd=pasta, env=ambiente,
                              stdout=saida, stderr=subprocess.STDOUT) as p:
            processo = psutil.Process(p.pid)
            while p.poll() is None:
                pico = max(pico, recursos(processo, tempos_cpu))
                try:
                    p.wait(timeout=INTERVALO)
                except subprocess.TimeoutExpired:
                    pass
    duracao = perf_counter() - inicio
    if p.returncode:
        raise RuntimeError(f"Falha em {pasta}:\n{log.read_text()[-3000:]}")
    registro = {
        "comando": shlex.join(["python", *comando]),
        "tempo_s": duracao,
        "rss_pico_mib": pico / 2**20,
        "cpu_media_pct": 100 * sum(tempos_cpu.values()) / duracao,
        "intervalo_s": INTERVALO,
        "threads_por_processo": threads,
    }
    if pasta.name == "R0":
        ap = re.search(r"PR-AUC teste ([0-9.eE+-]+)", log.read_text())
        if not ap:
            raise ValueError(f"AP ausente em {log}")
        registro.update(ap=float(ap[1]), seed_treino=None, nproc=2, passos=300)
    metricas = pasta / "treino.json"
    if metricas.exists():
        registro.update(json.loads(metricas.read_text()))
    (pasta / "medicao.json").write_text(json.dumps(registro, indent=2))
    print(f"  {duracao:.2f} s | {pico / 2**20:.1f} MiB | AP {registro.get('ap', '—')}")


def original(base):
    base.mkdir(parents=True, exist_ok=False)
    versoes = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (base / "requirements.lock").write_text(versoes)
    ambiente = {"python": sys.version, "os": platform.platform(), "arch": platform.machine(),
                "cpus": os.cpu_count(), "ram_gib": psutil.virtual_memory().total / 2**30,
                "seed_dados": 0}
    (base / "ambiente.json").write_text(json.dumps(ambiente, indent=2))
    executar(base / "geracao", ["-m", "gerar_dados", "--seed", "0", "--saida", "../dados"])
    executar(base / "preparo_original", ["-m", "prep_pipeline", "--dados", "../dados",
                                         "--saida", "../shards"])
    executar(base / "R0", ["-m", "treino", "--dados", "../shards", "--nproc", "2",
                            "--passos", "300"])


def revisado(base):
    for nome, destino, extra in [("preparo", "blocos", []),
                                 ("preparo_150", "blocos_150", ["--dia", "150"])]:
        executar(base / nome, ["-m", "revisao.preparo", "--dados", "../dados",
                               "--saida", f"../{destino}", *extra])
    executar(base / "equivalencia", ["-m", "revisao.validar", "dados"])
    treino(base, "R4", "R4")


def treino(base, nome, versao, *, seed=11, dados="blocos", nproc=2, passos=300, retomar=None):
    threads = 2 // nproc
    comando = ["-m", "revisao.treino", "--dados", f"../{dados}", "--versao", versao,
               "--nproc", str(nproc), "--threads", str(threads), "--lote", str(128 // nproc),
               "--seed", str(seed), "--passos", str(passos)]
    if retomar:
        comando.extend(["--retomar", f"../{retomar}/ckpt.pt"])
    executar(base / nome, comando, threads=threads)


def comparar(base):
    treino(base, "R1", "R1", dados="shards")
    treino(base, "R2", "R2", dados="shards")
    treino(base, "R3", "R3")
    treino(base, "T150", "R4", dados="blocos_150")
    treino(base, "um_processo", "R4", nproc=1)
    treino(base, "interrompido", "R4", passos=150)
    treino(base, "retomado", "R4", retomar="interrompido")
    executar(base / "validacao", ["-m", "revisao.validar", "treinos"])


def repetir(base):
    # Alternar a ordem para reduzir a associação entre cache/temperatura e versão.
    for seed, ordem in [(22, ["R4", "R3", "R2", "R1"]), (33, ["R2", "R1", "R4", "R3"])]:
        for versao in ordem:
            dados = "shards" if versao in ("R1", "R2") else "blocos"
            treino(base, f"{versao}_{seed}", versao, seed=seed, dados=dados)
        executar(base / f"validacao_{seed}", ["-m", "revisao.validar", "treinos",
                                              "--sufixo", f"_{seed}"])


def consolidar(base):
    dados = {p.parent.name: json.loads(p.read_text()) for p in sorted(base.glob("*/medicao.json"))}
    (base / "metricas.json").write_text(json.dumps(dados, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    etapas = {"original": original, "revisado": revisado, "comparar": comparar, "repetir": repetir}
    cli.add_argument("etapa", choices=[*etapas, "consolidar", "tudo"])
    cli.add_argument("--saida", type=Path, default=Path("runs/v1"))
    args = cli.parse_args()
    if args.etapa == "consolidar":
        consolidar(args.saida)
    for nome, funcao in etapas.items():
        if args.etapa in (nome, "tudo"):
            funcao(args.saida)
            consolidar(args.saida)
