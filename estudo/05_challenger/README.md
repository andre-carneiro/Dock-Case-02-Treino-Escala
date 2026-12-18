# 05 · Challenger tabular

LightGBM com 231 atributos, busca no Optuna, seleção Boruta e SHAP. No teste oficial, a AP foi **0,2893**, contra **0,2519** da GRU. No dia 150 operacional, as 12 variáveis da Dock ficaram à frente.

- [challenger/](challenger/): atributos, treino e dicionário.
- [resultados/](resultados/): resumo, Optuna, Boruta, previsões e SHAP.

Comando: `./ativar.sh -m challenger.executar --base runs/v1 --saida runs/challenger_replica`.
