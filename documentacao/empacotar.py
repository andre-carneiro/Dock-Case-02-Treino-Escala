"""Reúne o case, as etapas e os resultados compactos, sem dados brutos nem checkpoints."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVOS = {
    ".": ["README.md", "caminho.py", "ativar.sh", ".gitignore"],
    "case": ["gerar_dados.py", "comum.py", "prep_pipeline.py", "treino.py",
             "features_tabulares.py", "requirements.txt"],
    "estudo/01_revisao": ["experimentos.py", "publicar.py"],
    "estudo/01_revisao/revisao": ["preparo.py", "dados.py", "treino.py", "checkpoint.py", "validar.py"],
    "estudo/01_revisao/resultados": ["metricas.json", "requirements.lock"],
    "estudo/02_preparo/ablacao": ["README.md", "variantes.py", "executar.py", "analisar.py"],
    "estudo/02_preparo/resultados": ["medicoes.csv", "protocolo.json", "resumo.json", "ic_tempos.json", "medianas.svg"],
    "estudo/03_treino": ["treino_400.py"],
    "estudo/03_treino/resultados": ["medicoes.csv", "protocolo.json", "equivalencia.json", "status.json", "ic.json"],
    "estudo/04_escala": ["GPU.md"],
    "estudo/04_escala/escala": ["README.md", "executar.py", "analisar.py"],
    "estudo/04_escala/resultados": ["medicoes.csv", "protocolo.json", "resumo.json", "status.json",
                                    "coeficientes.csv", "ajuste_por_celula.csv", "regressao_linear.json",
                                    "regressao_linear.svg", "medianas_laco.svg", "ic.json"],
    "estudo/05_challenger": ["README.md"],
    "estudo/05_challenger/challenger": ["README.md", "ATRIBUTOS.md", "atributos.py", "executar.py",
                                        "executar_ajustado.py", "executar_cenarios.py", "gru_congelada.py",
                                        "requirements.txt"],
    "estudo/05_challenger/resultados_cenarios": ["resumo.json", "ic.json"],
    **{f"estudo/05_challenger/resultados_cenarios/{c}": [
        "previsoes.csv", "boruta.csv", "optuna_dock12.csv", "optuna_completo.csv", "optuna_boruta.csv",
        "shap_completo.csv", "shap_boruta.csv"] for c in ("A", "B")},
    "estudo/05_challenger/resultados_cenarios/gru_B": ["resumo.json", "previsoes.csv"],
    "estudo/05_challenger/resultados": ["resumo.json", "ajuste.json", "optuna.csv"],
    "estudo/05_challenger/resultados/oficial": [
        "boruta.csv", "previsoes.csv", "shap_completo.csv", "shap_boruta.csv",
        "shap_local_completo.csv.gz", "shap_local_boruta.csv.gz"],
    "estudo/05_challenger/resultados/operacional150": ["boruta.csv", "previsoes.csv"],
    "tests": ["test_pipeline.py", "test_ablacao.py", "test_atributos.py"],
    "documentacao": ["BASE_APRESENTACAO.md", "METODO.md", "PREPARO.md", "PLANO_EXECUCAO.md",
                     "consolidar_cenarios.py", "ic_tempos_preparo.py", "ic_complementar.py",
                     "ic_challenger_cenarios.py", "empacotar.py", "relatorio.py", "requirements.txt"],
    "entrega": ["relatorio.pdf", "apresentacao.pdf", "apresentacao.pptx"],
}


if __name__ == "__main__":
    destino = RAIZ / "entrega" / "case-dock-completo.zip"
    with ZipFile(destino.with_suffix(".tmp"), "w", ZIP_DEFLATED) as pacote:
        for pasta, nomes in ARQUIVOS.items():
            for nome in nomes:
                caminho = RAIZ / pasta / nome
                pacote.write(caminho, caminho.relative_to(RAIZ))
    destino.with_suffix(".tmp").replace(destino)
    print(destino)
