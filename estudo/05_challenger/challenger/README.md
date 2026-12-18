# Challenger tabular · risco de fraude por entidade em 30 dias

**Pergunta:** um conjunto de agregações do histórico ordena melhor o risco do que a sequência truncada da GRU? Comparamos soluções completas: o LightGBM recebe inclusive informações sobre estabelecimentos e históricos que a GRU não vê. Não é um teste isolado da arquitetura.

## Protocolo definido antes do teste

1. **Dados:** mesmos eventos, entidades e rótulos da base oficial (semente 0). Conferir a chave e o alvo contra as previsões gravadas da GRU R4, semente 11. Cada linha é uma entidade em um corte, não uma compra. Usar somente eventos e confirmações disponíveis no corte. Nada de perfil latente, identificador ou dia de corte como preditores. Ver [dicionário das variáveis](ATRIBUTOS.md).
2. **Referências:** GRU R4 e LightGBM com as 12 variáveis da Dock. **Alternativas principais:** LightGBM com o conjunto enriquecido e LightGBM com as variáveis confirmadas pelo Boruta. Manter a mesma configuração do LightGBM nessas duas alternativas para medir o efeito da seleção sem confundir com uma nova busca. Não presumir que a versão reduzida está otimizada individualmente.
3. **Ajuste:** 40 tentativas de Optuna, AP no dia 120, treinando só no dia 60 (rótulos maduros em 111). Excluir o dia 90 desse ajuste pois seus rótulos só amadurecem em 141. É uma única validação temporal, sujeita a sobreajuste. Congelar os parâmetros antes de calcular métricas de teste. Ajuste final oficial em 60/90/120, teste em 150/180. Os resultados da GRU nesses cortes já eram conhecidos: não tratar como validação externa cega.
4. **Seleção:** BorutaPy com floresta aleatória, comparando cada atributo com cópias embaralhadas. Imputar pela mediana do treino somente para o seletor. Manter só confirmadas; guardar também rejeitadas e tentativas. LightGBM aceita ausências nativamente. Ajustar o seletor após congelar hiperparâmetros e apenas no treino correspondente.
5. **Disponibilidade:** o teste oficial em 150 é retrospectivo. Para a simulação operacional em 150, usar só 60 e 90 e parâmetros pré-fixados independentes do ajuste no dia 120. Refazer Boruta nesses dados. No dia 180 os rótulos de 120 já estão maduros; a versão oficial é elegível. Não juntar escores de modelos ajustados em datas diferentes em uma AP operacional única.
6. **Interpretação:** AP conjunta, AP por corte e precisão e cobertura dos positivos ao priorizar 5% das entidades por dia (100 casos). Essa capacidade é ilustrativa, não um limite comercial. A AP conjunta reordena os 4.000 escores. Não usar 0,5 como regra de bloqueio nem interpretar AP como acurácia.
7. **SHAP:** `pred_contrib=True` do LightGBM calcula TreeSHAP. Validar em cada linha que o valor de base mais as contribuições coincide com o escore bruto (log-odds). Positivo aumenta o escore e negativo diminui. A importância global é a média absoluta sobre o teste, não o efeito de aumentar a variável. Variáveis correlacionadas podem dividir ou trocar importância. SHAP não identifica causas de fraude.

## Resultados publicados (17/12/2026)

| Modelo | Atributos | AP conjunta | AP 150 | AP 180 |
|--|--:|--:|--:|--:|
| GRU R4 | sequência | 0,2519 | 0,2765 | 0,2420 |
| LightGBM · 12 Dock | 12 | 0,2751 | 0,2702 | 0,2840 |
| LightGBM · completo | 231 | **0,2893** | **0,2970** | 0,2892 |
| LightGBM · Boruta | 35 | 0,2715 | 0,2528 | **0,2962** |

No dia 150 operacional (só 60/90): Dock-12 **0,2921**, completo **0,2642**, Boruta **0,2167**, GRU T150 **0,2750**.

**SHAP (média |φ| no teste oficial):** completo → `lv_med_tot`, `n_tot`, `v_p50_20`, `n_60`, `gap_med_30`. Boruta → `n_tot`, `v_p50_20`, `gap_med_50`, `lv_med_tot`, `gap_med_60`.

Artefatos: [resumo](../resultados/resumo.json) · [Optuna](../resultados/optuna.csv) · [Boruta](../resultados/oficial/boruta.csv) · [SHAP](../resultados/oficial/).

## Rodada com Optuna em todos os LightGBM (17/12/2026)

Mudança de protocolo pedida após a primeira rodada: os itens 2, 3 e 5 previam a mesma configuração para completo e Boruta e parâmetros fixos no dia 150. Nesta rodada, cada LightGBM (12 Dock, completo e Boruta) teve sua própria busca, nos dois cenários, com o mesmo código do Optuna (40 tentativas, mesmo espaço, semente 11, configuração fixa como primeira tentativa). No teste oficial, a busca treina no corte 60 e valida no 120. No dia 150, treina no 60 e valida no 90, cujos rótulos amadurecem em 141. No Boruta, a seleção vem antes e a busca usa só os atributos confirmados. A GRU fica como entregue. O completo oficial reproduz exatamente a rodada anterior (mesmos hiperparâmetros escolhidos).

| Modelo | AP oficial (IC 95%) | Δ vs GRU (IC 95%) | AP dia 150 (IC 95%) | Δ vs GRU (IC 95%) |
|--|--:|--:|--:|--:|
| GRU | 0,252 (0,219–0,292) | | 0,275 (0,222–0,346) | |
| LightGBM · 12 Dock | 0,268 (0,230–0,310) | +0,016 (−0,008 a 0,041) | 0,291 (0,236–0,363) | +0,016 (−0,030 a 0,064) |
| LightGBM · completo | 0,289 (0,248–0,338) | +0,037 (0,009 a 0,067) | 0,277 (0,223–0,346) | +0,002 (−0,051 a 0,053) |
| LightGBM · Boruta | 0,282 (0,241–0,329) | +0,030 (0,002 a 0,060) | 0,223 (0,180–0,280) | −0,052 (−0,107 a −0,003) |

IC por bootstrap de entidades (2.000 reamostragens, semente 2026). Comandos, em pastas novas: `./ativar.sh -m challenger.executar_ajustado --base runs/v1 --saida runs/challenger_ajustado` e `./ativar.sh documentacao/ic_challenger_ajustado.py`.

## Reprodução

Na raiz, instalar `pip install -r challenger/requirements.txt` após configurar o ambiente da V1. Com `runs/v1/dados`, `runs/v1/R4` e `runs/v1/T150` já produzidos, executar `python -m challenger.executar --base runs/v1 --saida runs/challenger_replica` em uma saída nova. Não rodar simultaneamente aos benchmarks de escala.
