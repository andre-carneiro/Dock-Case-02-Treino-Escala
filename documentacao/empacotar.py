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
    "estudo/02_preparo/resultados": ["medicoes.csv", "protocolo.json", "resumo.json", "medianas.svg"],
    "estudo/03_treino": ["treino_400.py"],
    "estudo/03_treino/resultados": ["medicoes.csv", "protocolo.json", "equivalencia.json", "status.json"],
    "estudo/04_escala": ["GPU.md"],
    "estudo/04_escala/escala": ["README.md", "executar.py", "analisar.py"],
    "estudo/04_escala/resultados": ["medicoes.csv", "protocolo.json", "resumo.json", "status.json",
                                    "coeficientes.csv", "ajuste_por_celula.csv", "regressao_linear.json",
                                    "regressao_linear.svg", "medianas_laco.svg"],
    "estudo/05_challenger/challenger": ["README.md", "ATRIBUTOS.md", "atributos.py", "executar.py",
                                        "requirements.txt"],
    "estudo/05_challenger/resultados": ["resumo.json", "ajuste.json", "optuna.csv"],
    "estudo/05_challenger/resultados/oficial": [
        "boruta.csv", "previsoes.csv", "shap_completo.csv", "shap_boruta.csv",
        "shap_local_completo.csv.gz", "shap_local_boruta.csv.gz"],
    "estudo/05_challenger/resultados/operacional150": ["boruta.csv", "previsoes.csv"],
    "tests": ["test_pipeline.py", "test_ablacao.py", "test_atributos.py"],
    "documentacao": ["BASE_APRESENTACAO.md", "METODO.md", "PREPARO.md", "PLANO_EXECUCAO.md",
                     "RETOMADA.md", "relatorio_final.py", "defesa.cjs", "consolidar.py",
                     "empacotar.py", "relatorio.py", "apresentacao.cjs",
                     "requirements.txt", "package.json", "package-lock.json"],
    "entrega": ["sintese.json", "relatorio.pdf", "apresentacao.pptx"],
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
