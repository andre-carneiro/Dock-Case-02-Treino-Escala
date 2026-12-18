# 05 · Challenger tabular

GRU contra três LightGBM (12 atributos da Dock, 231 atributos e Boruta), cada LightGBM com sua busca no Optuna, em dois cenários de treino com o mesmo teste (cortes 150 e 180). Cada busca ajusta nos cortes de treino anteriores e valida no último. No cenário oficial, que treina com o corte 120 cujo rótulo só fica completo no dia 171, os três LightGBM ficam acima da GRU (AP de 0,268 a 0,278 contra 0,252), mas sem confiança. Sem o corte 120, só o LightGBM de 12 atributos supera a GRU com confiança (**0,289** contra **0,253**).

- [challenger/](challenger/): atributos, treino, dicionário e protocolo. O desenho final está na seção "Desenho final" do [README](challenger/README.md).
- [resultados_cenarios/](resultados_cenarios/): desenho final, com previsões, Optuna, Boruta, SHAP e intervalos.
- [resultados/](resultados/): primeira rodada, mantida como registro.

Comandos: ver [challenger/README.md](challenger/README.md#desenho-final-dois-cenários-de-treino-o-mesmo-teste-18122026).
