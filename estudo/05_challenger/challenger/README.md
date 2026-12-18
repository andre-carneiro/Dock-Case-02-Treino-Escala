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

## Primeira rodada (17/12/2026), mantida como registro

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

## Desenho final: dois cenários de treino, o mesmo teste (18/12/2026)

Esta é a comparação usada na apresentação e no relatório. Substitui a "simulação do dia 150", que testava só o corte 150 e por isso não era comparável ao teste oficial.

| Cenário | Treino | Teste | GRU (M0) | LightGBM (M1 a M3) |
|--|--|--|--|--|
| A · oficial | 60, 90, 120 | 150 e 180, 4.000 pares | R4 | busca: ajuste em 60 e 90, validação no 120; modelo final em 60/90/120 |
| B · sem o 120 | 60, 90 | os mesmos 4.000 pares | T150 (normalização até 90), mantida até o 180 | busca: ajuste no 60, validação no 90; modelo final em 60/90, Boruta refeito |

O rótulo do corte 120 só fica completo no dia 171, dentro do período de teste; por isso A é retrospectivo. B usa só o que se sabia no dia 150 e não retreina até o 180. Como o teste é o mesmo, a comparação com a GRU é pareada dentro de cada cenário, e A − B mede o efeito de treinar com o corte 120. A GRU do cenário B não foi retreinada: os pesos publicados de T150 pontuam também o corte 180, e no 150 os escores reproduzem os publicados.

| Modelo | A: AP (IC 95%) | A: Δ vs GRU | B: AP (IC 95%) | B: Δ vs GRU | A − B |
|--|--:|--:|--:|--:|--:|
| M0 · GRU | 0,252 (0,219–0,292) | | 0,253 (0,221–0,294) | | −0,001 (−0,014 a 0,009) |
| M1 · 12 Dock | 0,268 (0,232–0,311) | +0,016 (−0,008 a 0,043) | 0,289 (0,248–0,337) | +0,035 (0,004 a 0,069) | −0,021 (−0,047 a 0,005) |
| M2 · completo | 0,271 (0,234–0,318) | +0,020 (−0,007 a 0,050) | 0,262 (0,226–0,307) | +0,008 (−0,020 a 0,037) | +0,010 (−0,013 a 0,036) |
| M3 · Boruta (35 · 20) | 0,278 (0,238–0,326) | +0,026 (−0,001 a 0,055) | 0,225 (0,197–0,259) | −0,029 (−0,061 a 0,001) | +0,053 (0,020 a 0,086) |

AP conjunta nos 4.000 pares; IC por bootstrap pareado de entidades (2.000 reamostragens, semente 2026), com AP por corte em `ic.json`. Leitura: no cenário A, os três LightGBM ficam acima da GRU, mas todos os intervalos incluem zero; no B, só o de 12 atributos supera a GRU com confiança. O Boruta é o que mais depende do corte 120. Uma explicação plausível, não testada: o gerador aumenta o risco de um perfil a partir do dia 120 e só o corte 120 tem alvo depois dessa mudança.

Busca do Optuna (protocolo final): ajusta nos cortes de treino anteriores e valida no último (A: 60 e 90 → 120; B: 60 → 90). Uma rodada anterior ajustava o A só no 60; nela, o completo (0,289) e o Boruta (0,282) superavam a GRU com IC acima de zero. Essa rodada está no histórico do git e em `runs/challenger_cenarios`.

Resultados em [resultados_cenarios/](../resultados_cenarios/). Comandos, em pastas novas:

```bash
./ativar.sh estudo/05_challenger/challenger/gru_congelada.py --saida runs/gru_t150_150_180
./ativar.sh estudo/05_challenger/challenger/executar_cenarios.py --saida runs/challenger_cenarios_ajuste
./ativar.sh documentacao/ic_challenger_cenarios.py
./ativar.sh documentacao/consolidar_cenarios.py
```

## Reprodução

Na raiz, instalar `pip install -r challenger/requirements.txt` após configurar o ambiente da V1. Com `runs/v1/dados`, `runs/v1/R4` e `runs/v1/T150` já produzidos, executar `python -m challenger.executar --base runs/v1 --saida runs/challenger_replica` em uma saída nova. Não rodar simultaneamente aos benchmarks de escala.
