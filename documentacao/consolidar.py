"""Publica evidências compactas sem copiar bases, ambientes ou checkpoints."""
import argparse
import json
from pathlib import Path
import shutil

RAIZ = Path(__file__).resolve().parents[1]
ENTREGA = RAIZ / "entrega"


def copiar(origem, nome, arquivos):
    for arq in arquivos:
        destino = RAIZ / nome / arq
        destino.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(origem / arq, destino)


def ler(pasta, arquivo="resumo.json"):
    return json.loads((pasta / arquivo).read_text())


def fmt(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


def consolidar(treino, escala, challenger):
    if ler(treino, "status.json")["concluidas"] != 400 or ler(escala, "status.json")["concluidas"] != 900:
        raise ValueError("Bateria ainda não concluída")
    e, c = ler(escala), ler(challenger)
    oficial = c["oficial"]
    comp, bor = oficial["completo"], oficial["boruta"]
    modelos = []
    for k, rotulo in (("gru", "GRU R4"), ("completo", "LightGBM"), ("boruta", "Boruta")):
        m = oficial[k]
        modelos.append(dict(nome=rotulo, ap=m["ap"], d150=m["150"]["ap"], d180=m["180"]["ap"]))
    lideres = [max(m["shap"]["top"], key=m["shap"]["top"].get) for m in (comp, bor)]
    matriz = [[e["medianas_e_extremos_ap"][f"P{p}T{t}"]["treino_s"] for t in (1, 2, 4)]
              for p in (1, 2, 4)]
    a, b = [e[k]["pares"]["P2T1_para_P4T1"]["reducao_mediana_pct"] for k in ("treino_s", "tempo_s")]
    nota = f"P2T1 → P4T1: redução de {fmt(a)}% no laço e {fmt(b)}% no comando. O pico de RSS aumenta."
    oper = c["operacional150"]
    nota_ap = (f"Dia 150 sem rótulos futuros: AP {fmt(oper['dock12']['ap'], 4)} com 12 variáveis "
               f"e {fmt(oper['completo']['ap'], 4)} com {comp['n_atributos']}.")
    resultado = dict(
        escala=dict(treino=matriz, melhor=e["treino_s"]["menor_mediana"],
                    comando=e["tempo_s"]["menor_mediana"], nota=nota),
        challenger=dict(n=comp["n_atributos"], k=bor["n_atributos"], modelos=modelos,
                        shap=lideres, nota=nota_ap))
    comuns = ["medicoes.csv", "protocolo.json", "status.json"]
    copiar(treino, "estudo/03_treino/resultados", comuns + ["equivalencia.json"])
    copiar(escala, "estudo/04_escala/resultados", comuns + ["resumo.json"])
    copiar(challenger, "estudo/05_challenger/resultados", ["resumo.json", "ajuste.json", "optuna.csv",
        "oficial/boruta.csv", "operacional150/boruta.csv", "oficial/previsoes.csv",
        "operacional150/previsoes.csv", "oficial/shap_completo.csv", "oficial/shap_boruta.csv",
        "oficial/shap_local_completo.csv.gz", "oficial/shap_local_boruta.csv.gz"])
    (ENTREGA / "sintese.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k, nome in (("treino", "treino_400"), ("escala", "escala_900"), ("challenger", "challenger")):
        cli.add_argument("--" + k, type=Path, default=RAIZ / "runs" / nome)
    consolidar(**vars(cli.parse_args()))
