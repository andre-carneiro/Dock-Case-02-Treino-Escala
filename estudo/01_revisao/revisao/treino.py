"""Treino DDP em CPU. R1–R3 são controles; R4 é o caminho de produção do case."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from treino import Modelo
from revisao import checkpoint
from revisao.dados import Dados, lotes


@torch.inference_mode()
def avaliar(modelo, args):
    """Ordenação original, sem embaralhamento nem padding distribuído no teste."""
    from sklearn.metrics import average_precision_score

    modelo.eval()
    teste = Dados(args.dados, "teste", args.blocos)
    scores = []
    for ini in range(0, len(teste), 256):
        x, lengths, _ = teste.lote(range(ini, min(ini + 256, len(teste))))
        scores.append(modelo(x, lengths))
    pred = teste.ix.copy()
    pred["score"] = torch.cat(scores).numpy()
    pred.to_csv(args.saida / "previsoes.csv", index=False)
    cortes = {}
    for c, grupo in pred.groupby("corte"):
        cortes[int(c)] = {"n": len(grupo), "positivos": int(grupo.y.sum()),
                          "prevalencia": float(grupo.y.mean()),
                          "ap": float(average_precision_score(grupo.y, grupo.score))}
    return {"ap": float(average_precision_score(pred.y, pred.score)), "cortes": cortes}


def treinar(rank, args, modelo, opt, dados, contexto):
    """O número de passos determina univocamente a época e o próximo lote."""
    def amostrador(epoca):
        return lotes(dados, rank, args.nproc, args.seed, epoca, args.lote,
                     particionar=args.versao != "R1")

    passo, percurso = 0, b""
    if args.retomar:
        passo, percurso = checkpoint.restaurar(args.retomar, modelo.module, opt, contexto)
    if passo >= args.passos or not len(dados):
        raise ValueError("Sem passos restantes ou conjunto de treino vazio")
    inicio_passo = passo
    epoca, pular = divmod(passo, len(amostrador(0)))
    tempos = dict(leitura_s=0., forward_s=0., backward_ddp_s=0., adam_s=0., checkpoint_s=0.)
    esperas, primeira_epoca = [], []
    exemplos = 0
    dist.barrier()
    inicio = perf_counter()
    while passo < args.passos:
        for j, ids in enumerate(amostrador(epoca)):
            if j < pular:
                continue
            t0 = perf_counter()
            x, lengths, y = dados.lote(ids)
            t1 = perf_counter()
            logits = modelo(x, lengths)
            perda = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            t2 = perf_counter()
            perda.backward()
            t3 = perf_counter()
            opt.step()
            opt.zero_grad()
            t4 = perf_counter()
            tempos["leitura_s"] += t1 - t0
            tempos["forward_s"] += t2 - t1
            tempos["backward_ddp_s"] += t3 - t2
            tempos["adam_s"] += t4 - t3
            esperas.append((t1 - t0) * 1000)
            exemplos += len(ids)
            if epoca == 0:
                primeira_epoca.extend(ids)
            percurso = hashlib.sha256(percurso + np.asarray(ids, dtype="<i8").tobytes()).digest()
            passo += 1
            if passo % 50 == 0 or passo == args.passos:
                t = perf_counter()
                arquivo = args.saida / "ckpt.pt"
                if args.versao == "R4":
                    checkpoint.salvar(arquivo, modelo.module, opt, passo, contexto, percurso)
                elif rank == 0:
                    torch.save(modelo.module.state_dict(), arquivo)
                tempos["checkpoint_s"] += perf_counter() - t
                if rank == 0:
                    print(f"passo={passo} perda_local={perda.item():.6f}", flush=True)
            if passo == args.passos:
                break
        epoca += 1
        pular = 0

    fim = perf_counter()
    dist.barrier()
    tempos["barreira_final_s"] = perf_counter() - fim
    tempos.update(treino_s=fim - inicio, exemplos=exemplos, inicio_passo=inicio_passo,
                  leitura_p50_ms=float(np.median(esperas)), leitura_p95_ms=float(np.percentile(esperas, 95)),
                  percurso_sha256=percurso.hex(), primeira_epoca=primeira_epoca,
                  perda_final_local=perda.item())
    return tempos


def consolidar(ranks, args, n):
    """Tempo de parede do rank mais lento, nunca a soma de durações concorrentes."""
    indices = [r.pop("primeira_epoca") for r in ranks]
    observados = [i for ids in indices for i in ids]
    duracao = max(r["treino_s"] for r in ranks)
    exemplos = sum(r["exemplos"] for r in ranks)
    resultado = {"versao": args.versao, "seed_treino": args.seed, "nproc": args.nproc,
                 "lote_local": args.lote, "passos": args.passos, "n_treino": n,
                 "exemplos": exemplos, "treino_s": duracao, "exemplos_s": exemplos / duracao,
                 "ranks": ranks}
    if observados:
        resultado["epoca_0"] = {"consumidos": len(observados), "unicos": len(set(observados)),
                                "repetidos": len(observados) - len(set(observados))}
    return resultado


def worker(rank, args, url):
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=args.nproc)
    try:
        modelo = DistributedDataParallel(Modelo())
        opt = torch.optim.Adam(modelo.parameters(), lr=1e-2)
        t = perf_counter()
        dados = Dados(args.dados, "treino", args.blocos)
        contexto = checkpoint.identidade(args) if args.versao == "R4" else None
        carga = perf_counter() - t
        local = treinar(rank, args, modelo, opt, dados, contexto)
        local["carga_inicial_s"] = carga
        ranks = [None] * args.nproc if rank == 0 else None
        dist.gather_object(local, ranks, dst=0)
        if rank == 0:
            resultado = consolidar(ranks, args, len(dados))
            t = perf_counter()
            resultado.update(avaliar(modelo.module, args))
            resultado["avaliacao_s"] = perf_counter() - t
            (args.saida / "treino.json").write_text(json.dumps(resultado, indent=2))
            print("AP teste", resultado["ap"])
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dados", type=Path, required=True)
    cli.add_argument("--saida", type=Path, default=Path("."))
    cli.add_argument("--versao", choices=["R1", "R2", "R3", "R4"], default="R4")
    cli.add_argument("--seed", type=int, default=11)
    cli.add_argument("--nproc", type=int, default=2)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--lote", type=int, default=64)
    cli.add_argument("--passos", type=int, default=300)
    cli.add_argument("--retomar", type=Path)
    args = cli.parse_args()
    if min(args.nproc, args.threads, args.lote, args.passos) < 1:
        cli.error("nproc, threads, lote e passos devem ser positivos")
    if args.retomar and args.versao != "R4":
        cli.error("Apenas R4 tem checkpoint completo")
    args.blocos = args.versao in ("R3", "R4")
    args.saida.mkdir(exist_ok=True, parents=True)
    # FileStore local: cada treino tem seu próprio rendezvous, sem porta TCP fixa.
    with TemporaryDirectory() as tmp:
        url = (Path(tmp).resolve() / "gloo").as_uri()
        mp.spawn(worker, args=(args, url), nprocs=args.nproc)


if __name__ == "__main__":
    main()
