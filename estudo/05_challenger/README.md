# 05 · Challenger tabular

GRU contra três LightGBM (12 atributos da Dock, 231 atributos e Boruta), cada LightGBM com sua busca no Optuna, em dois cenários de treino com o mesmo teste (cortes 150 e 180). No cenário oficial, que treina com o corte 120 cujo rótulo só fica completo no dia 171, o completo (AP **0,289**) e o Boruta superam a GRU (**0,252**). Sem o corte 120, só o LightGBM de 12 atributos supera a GRU (**0,289** contra **0,253**).

- [challenger/](challenger/): atributos, treino, dicionário e protocolo. O desenho final está na seção "Desenho final" do [README](challenger/README.md).
- [resultados_cenarios/](resultados_cenarios/): desenho final, com previsões, Optuna, Boruta, SHAP e intervalos.
- [resultados/](resultados/): primeira rodada, mantida como registro.

Comandos: ver [challenger/README.md](challenger/README.md#desenho-final-dois-cenários-de-treino-o-mesmo-teste-18122026).
