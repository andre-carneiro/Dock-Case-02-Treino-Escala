# Atributos tabulares por entidade e corte

`challenger.atributos.construir(eventos, rotulos, amostras)` recebe os dois
DataFrames de `comum.carregar` e as linhas de `comum.amostras`. Devolve as
mesmas linhas, na mesma ordem e com o mesmo índice, inclusive se uma amostra
for repetida. As primeiras quatro colunas são **metadados**, não preditores:
`entity_id`, `corte`, `y`, `rotulo_disponivel_em`. Depois vêm 231 atributos
numéricos, começando pelas 12 colunas de `features_tabulares.FEATURE_COLS`.

```python
from challenger.atributos import METADADOS, construir

quadro = construir(eventos, rotulos, amostras)
X = quadro.drop(columns=list(METADADOS))
```

O processamento agrupa por corte e janela, sem laço por entidade ou amostra.
Usa `entity_id` para agrupar e `event_id` para juntar confirmações e desempatar
eventos de mesmo `ts`. Não inclui os identificadores, códigos de merchant ou
MCC, perfil do gerador, alvo ou datas de corte como preditores. Não ajusta
parâmetros globais. O chamador continua responsável pelo split temporal e pela
maturação do alvo de 30 dias em `c + 51`.

## Histórico e referência do case

Em cada corte `c`, entram apenas eventos com `ts <= c`. `lv` significa
`log(max(valor, 1e-8))`; `med` significa média, não mediana.

- Referência: `n`, `lv_med`, `lv_max` e `canal` em 30 e 90 dias; no histórico
  inteiro, `n_tot`, `mcc_distintos`, `lv_med_tot` e `fraudes_confirmadas`.
  `n_30` e `canal_30` são compartilhados com o bloco de 30 dias, sem duplicação.
- Complementos: `lv_dp_tot`, `canal_tot` e `rec_tot` são desvio do log do
  valor, fração de canal 1 e dias desde o último evento em todo o histórico.
- Primeiro se restringem os rótulos a `ts_confirmacao <= c`; só então se
  selecionam positivos e se juntam aos eventos observados por
  `(entity_id, event_id)`. `rec_conf` mede dias desde a última confirmação.
  `taxa_madura` divide fraudes já confirmadas de eventos com
  `ts <= c - comum.ATRASO_MAX` por **todos os eventos desse mesmo período**.
  Assim, os 21 dias recentes não diluem a taxa com casos ainda pendentes.

## Famílias com sufixo `_w`

Para `w` em 5, 10, 20, 30, 50 e 60 dias, a janela é **`(c-w, c]`**. Tempos
são dias fracionários; não se arredondam os limites. Exemplo: `v_p95_10`
é o percentil 95 do valor bruto nos últimos 10 dias.

- **Valor:** `v_min`, `v_p01`, `v_p05`, `v_p25`, `v_p50`, `v_p75`, `v_p95`,
  `v_p99`, `v_max`, `v_soma`, `v_media`, `v_dp`. Percentis por interpolação
  linear; todos os desvios são amostrais (`ddof=1`).
- **Atividade:** `n` conta eventos, `vel` é `n/w`, `rec` mede dias desde o
  último evento da janela. `dias` conta dias ativos distintos (`floor(ts)`)
  e `pico_dia` é o máximo de eventos em um desses dias.
- **Ritmo e canal:** `gap_min`, `gap_med`, `gap_max`, `gap_dp` resumem os
  intervalos entre eventos consecutivos **ambos na janela**. `canal` é a
  fração de eventos com canal 1; `canal_troca` é a fração de pares consecutivos
  internos que mudam de canal, considerando o canal binário do case.
- **Diversidade e concentração:** para `merchant` e `mcc`, `_n` conta
  categorias distintas, `_top` é a maior participação em número de eventos
  e `_hhi` soma os quadrados das participações. `novos` conta merchants
  distintos cuja primeira ocorrência na entidade está na janela, excluindo
  qualquer um já visto até `c-w`. `frac_novos` divide por `merchant_n`.
- **Confirmações:** `conf` conta fraudes pela **data de confirmação** na
  janela, mesmo que o evento seja anterior a ela.
- **Mudança:** compara a janela atual com `(c-2w, c-w]`, sem sobreposição.
  `r_n` e `r_soma` dividem contagem e soma atuais pelas anteriores; `d_lv`
  e `d_canal` subtraem as médias anteriores das atuais.

## Ausências e limitações

As 12 colunas de referência preservam o preenchimento com zero do case.
Nas demais, contagens, pico diário, velocidade e soma valem zero sem eventos.
Estatísticas sem observações suficientes e divisões por zero resultam em
`NaN`, não infinito. Uma janela com um evento não tem intervalo interno.

“Novo” significa novo **nos registros fornecidos**. No início da base, o
período anterior pode estar parcialmente observado; `vel` usa a largura
nominal, sem correção de exposição. Os percentis de janelas pequenas podem
ser instáveis. Há atributos correlacionados por construção (por exemplo,
`n` e `vel`); os contrastes são hipóteses, não evidência de ganho preditivo.

Teste local com exemplos artificiais, sem treino:

```bash
python -B -m unittest discover -s tests -p 'test_atributos.py' -v
```
