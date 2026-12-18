# Como acelerar o treino de uma GRU sem mudar o problema de fraude

> **Registro histórico.** Este documento guarda o planejamento e a primeira rodada, com a nomenclatura interna (R1 a R4, P2T1 etc.) e números antigos do challenger. Os resultados finais estão em [entrega/relatorio.pdf](../entrega/relatorio.pdf), na apresentação em `entrega/` e em [estudo/05_challenger/resultados_cenarios](../estudo/05_challenger/resultados_cenarios/).

**Dock · Case 02 · Documento de trabalho para apresentação, relatório e defesa técnica**

**Decisão:** adotar o preparo em blocos, a partição dos exemplos entre processos e o checkpoint completo. Manter uma avaliação separada para a previsão no dia 150. O resultado demonstrado é computacional; não há evidência suficiente de que a GRU detecte mais fraudes.

Este é o material de estudo, não o relatório de cinco páginas. O roteiro abaixo registra a V1 e as ablações. A apresentação atual está sendo montada à parte. A primeira versão permanece em [estudo/01_revisao/resultados/v1/apresentacao.pptx](../estudo/01_revisao/resultados/v1/apresentacao.pptx). Complementar com [escala e GPUs](../estudo/04_escala/escala/README.md) e [LightGBM e SHAP](../estudo/05_challenger/challenger/README.md). [Estado da entrega](RETOMADA.md).

**Três números para abrir a apresentação, cada um com seu denominador:**

- **15,09× no preparo:** mediana de 100 razões pareadas entre o preparo original e o revisado. IC 95%: 14,75–15,30×.
- **44,27% menos tempo no laço R1 → R4:** redução mediana pareada em 100 sementes. Só a leitura R2 → R3 reduziu o tempo em 43,67%, com pesos e previsões idênticos por semente.
- **48,42 s → 14,68 s de ponta a ponta:** 3,30× em uma comparação da V1, incluindo geração, preparo e comando de treino com avaliação. Não são 100 repetições do pipeline.

**Fontes:** [código recebido e enunciado](../README.md) · [600 tempos individuais](../estudo/02_preparo/resultados/medicoes.csv) · [síntese do preparo](../estudo/02_preparo/resultados/resumo.json) · [treinamentos e validações](../estudo/01_revisao/resultados/metricas.json). P identifica uma versão de **preparo**. R identifica uma versão de **treino**. Não se devem multiplicar os ganhos de etapas sequenciais nem substituir tempos de uma bateria pelos de outra.

## Peças para montar os slides

Cada tela abaixo aponta para o arquivo que entra no slide. Os gráficos têm o eixo começando em zero.

| Tela | O que mostrar | Arquivo |
|---|---|---|
| 1 · Entidade 52 | A linha da compra 6434 nos cortes 150 e 180 | Tabela da seção 1 |
| 3 · Ordem do preparo | As três primeiras rodadas, em colunas | Bloco de texto da seção 3 |
| 4 · Preparo | Barras das medianas, com PALL em destaque | [medianas.svg](../estudo/02_preparo/resultados/medianas.svg) |
| 4 · Preparo | Ganho e intervalo | [resumo.json](../estudo/02_preparo/resultados/resumo.json) |
| 7 · Leitura | Os 100 pares R2 → R3 e a mediana 1,775× | [medicoes.csv](../estudo/03_treino/resultados/medicoes.csv) e a seção 7 |
| 8 · AP | Médias por versão e por corte | Seção 8 e [equivalencia.json](../estudo/03_treino/resultados/equivalencia.json) |
| 9 · Escala | Barras da mediana do laço, com P4T1 em destaque | [medianas_laco.svg](../estudo/04_escala/resultados/medianas_laco.svg) |
| 9 · Regressão | Pontos da média e a reta de cada quantidade de processos | [regressao_linear.svg](../estudo/04_escala/resultados/regressao_linear.svg) |
| 9 · Coeficientes | Os quatro pesos e o ajuste por célula | [coeficientes.csv](../estudo/04_escala/resultados/coeficientes.csv) e [ajuste_por_celula.csv](../estudo/04_escala/resultados/ajuste_por_celula.csv) |
| 9 · LightGBM | AP conjunta, dia 150 e dia 180 | [resumo.json](../estudo/05_challenger/resultados/resumo.json) |
| 9 · GPU | Um processo por GPU, lote global 128, `S(p)` e `E(p)` | [GPU.md](../estudo/04_escala/GPU.md) |

## 1. Uma compra pode ser conhecida antes da fraude · 1 min 30

**Na tela:** uma linha do tempo da entidade 52. Marcar o corte 120, a compra 6434 no dia 149,73, o corte 150, a confirmação no dia 163,58 e a maturação no dia 171.

**Fala:** “No dia 150, eu conhecia o valor da compra. Ainda não sabia que era fraude. Esse único exemplo explica duas decisões: o que entra no histórico e quais respostas já podem ser usadas para treinar.”

O [gerador da Dock](../case/gerar_dados.py), com semente 0, simulou 252.831 eventos de 2.000 entidades em 240 dias. O [alvo](../case/comum.py) é `y=1` se a entidade tiver pelo menos uma fraude em `(c, c+30]`. A previsão é por **entidade e corte**, não por compra. São cinco cortes por entidade nesta base: 6.000 pares de treino e 4.000 de teste.

**Do CSV à GRU.** Até o dia 150, o cliente 52 acumulou 83 transações. Selecionamos as últimas 64. Cada linha contém o log do valor padronizado no treino, canal, MCC dividido por 60, `log1p` do intervalo em dias e fraude já confirmada. A compra 6434, de valor 68,42, aparece assim no tensor oficial:

```text
Corte   Posição em X      Valor z    Canal    MCC/60   Intervalo   Confirmada   y do par
 150    X[6052, 63, :]     0,65496     1      0,06667    0,13771        0           0
 180    X[8052, 44, :]     0,65496     1      0,06667    0,13771        1           0
```

No corte **120**, a compra não aparece na entrada, mas torna o alvo igual a 1. No dia 150, essa resposta ainda não estava disponível. O protocolo espera até `c + 30 + 21` para garantir que também os negativos estejam completos. O código original já respeitava a confirmação nas variáveis; a ressalva é sobre a disponibilidade dos **rótulos de treino**.

**Transição:** “Para acelerar esse processo, precisamos produzir as mesmas sequências. Como provar que economizamos tempo sem jogar fora informação?” [Exemplo completo e conferência dos vetores](PREPARO.md).

## 2. O que o código fazia 10.000 vezes? · 1 min 45

**Na tela:** comparar o filtro e a cópia de uma tabela por janela com a localização do corte em um vetor ordenado. Os trechos abaixo vêm de [prep_pipeline.py](../case/prep_pipeline.py) e [revisao/preparo.py](../estudo/01_revisao/revisao/preparo.py).

```python
# Original: o histórico da entidade já estava ordenado.
g = por_entidade[row.entity_id]
g = g.loc[g.ts <= row.corte].tail(L).copy()
```

```python
# Revisão: o histórico ocupa um intervalo contíguo no vetor de tempos.
primeiro, ultimo = limites[linha.entity_id]
fim = primeiro + ts[primeiro:ultimo].searchsorted(c, side="right")
ini = max(primeiro, fim - L)
```

**Cinco mudanças visíveis no código.** As quatro primeiras têm controles isolados. A quinta descreve a integração na versão completa; não existe uma medição isolada para ela.

1. **A · Transformações.** Antes, o mesmo evento podia ter seu valor padronizado e seu MCC reescalado a cada corte. Agora `np.column_stack` reúne os três atributos reutilizáveis após o ajuste no treino. O intervalo e a confirmação continuam dependentes da janela. O pré-cálculo percorre inclusive eventos que podem nunca ser selecionados.
2. **B · Seleção temporal.** Antes, `g.ts <= c` inspecionava todos os `n` eventos do cliente. Agora `searchsorted` localiza o limite em `O(log n)` após ordenação. `side="right"` inclui eventos exatamente no corte. Copiar os `k ≤ 64` eventos com cinco atributos ainda custa `O(k × 5)`. Só a busca deixou de ser linear.
3. **C · Alocação.** Antes, `np.zeros((L, 5))` criava uma matriz por amostra. Agora `np.zeros((len(indice), L, 5))` reserva a saída inteira. São `10.000 × 64 × 5 × 4 = 12,8 MB` de atributos em `float32`, sem contar tabelas auxiliares. A matriz completa passa a ficar em RAM.
4. **D · Escrita.** Antes, `np.savez` gravava 10.000 arquivos individuais, além do índice e dos metadados. Agora são quatro arquivos: `X.npy`, `lengths.npy`, `indice.csv` com `y` e `preparo.json`. A máscara é `posição < comprimento`. Menos aberturas de arquivo não eliminam o custo de escrever os valores.
5. **Integração · Caminho completo dos dados.** O original usava `iterrows`, cópias de DataFrames e conversões por janela. PALL percorre o índice com `itertuples`, usa fatias NumPy como `x[i, :n, :3] = atributos[ini:fim]` e grava o tensor pronto. A coluna dos intervalos começa na posição 1: o primeiro evento visível recebe intervalo zero mesmo após truncamento.

**Distinção para a banca:** há **cinco comparações contra P0** (PA, PB, PC, PD e PALL), não cinco fatores independentes. A regra `--dia 150` é uma mudança adicional de protocolo, fora do benchmark, pois altera a base elegível. Não alteramos o gerador, as cinco variáveis ou a GRU.

## 3. Como separamos as mudanças de uma execução favorável? · 1 min 15

**Na tela:** três rodadas reais, com as colunas representando a **ordem de execução**, não uma sequência cumulativa de melhorias.

```text
Rodada 1     PD    PA    P0    PC    PB    PALL
Rodada 2     PA    PC    PD    PALL  P0    PB
Rodada 3     PC    PALL  PA    PB    PD    P0
```

**Fala:** “Usamos os mesmos dois CSVs e seis implementações. Em cada rodada, todas foram executadas uma vez, em série. O original veio antes da revisão em 50 rodadas e depois nas outras 50. Assim, uma versão não ficou sempre com a primeira leitura ou com a máquina mais aquecida.”

- **Controle:** P0 e PALL são os programas reais. [PA a PD](../estudo/02_preparo/ablacao/variantes.py) partem da lógica original e mudam um mecanismo por vez. Por exemplo, PD escreve os blocos linha a linha por mapeamento de arquivo para não exigir a matriz inteira em memória como PC.
- **Aquecimento e integridade:** um piloto por versão, fora das 600 medições. Os seis pilotos reproduziram as 10.000 amostras oficiais. As assinaturas dos 600 resultados coincidiram com as dos respectivos pilotos.
- **Medição:** 100 rodadas × 6 versões, processos novos, uma thread de cálculo configurada, mesmo armazenamento e cache do sistema sem limpeza forçada. O cronômetro inclui importações, leitura, transformação, gravação e encerramento; exclui geração, verificação e remoção dos arquivos.
- **Resumo:** em cada rodada, dividir o tempo de P0 pelo tempo da variante. Reportar a mediana das 100 razões. O bootstrap estima a incerteza dessa mediana reamostrando grupos de rodadas vizinhas. A implementação estatística fica no anexo A.

## 4. O maior ganho isolado veio da escrita · 1 min 30

**Na tela:** barras de tempo mediano com eixo iniciado em zero. Apresentar os efeitos isolados em relação a **P0 = 11,657 s** e destacar PALL separadamente. No gráfico de intervalos, marcar 1× como referência sem ganho.

- **PA · pré-cálculo:** 9,807 s; **1,188×** (IC 95%: 1,181–1,201×); redução mediana de 15,79%.
- **PB · busca binária:** 10,042 s; **1,162×** (1,153–1,169×); redução de 13,98%.
- **PC · pré-alocação:** 11,651 s; **1,004×** (0,998–1,012×); redução de 0,39%. Venceu em 55 rodadas. O intervalo inclui 1 e o pico mediano de RSS passou de 163,7 para 174,7 MiB.
- **PD · blocos:** 7,851 s; **1,489×** (1,480–1,499×); redução de 32,85%.
- **PALL · revisão completa:** 0,775 s; **15,09×** (14,75–15,30×); redução de 93,37%. Mais rápida nas 100 rodadas.

**Fala:** “Pré-alocar e continuar gravando milhares de arquivos não trouxe vantagem clara. Isso não responde se a pré-alocação ajuda quando também mudamos a escrita. A revisão completa elimina operações que nenhum dos controles isolados elimina sozinho. Medimos o efeito do conjunto, mas não identificamos a origem de toda a diferença.”

A primeira comparação da V1 foi 11,60 s contra 0,84 s (13,85×). Ela continua válida como uma observação. O intervalo de 14,75–15,30× é para a **mediana** da nova bateria, não para todas as execuções possíveis.

**Transição:** “O preparo termina quando gravamos a base. Agora começa uma segunda oportunidade de ganho: quantas vezes precisamos abrir esses arquivos para treinar?”

## 5. Modelagem: siga uma amostra até a atualização dos pesos · 1 min 45

**Na tela:** `sequência → lote → GRU → escore → perda → gradientes sincronizados → Adam`. Começar em [treino.py, classe Modelo](../case/treino.py). A revisão importa a mesma classe. Não houve troca de arquitetura nem busca de hiperparâmetros.

### Passo 1 · Montar o lote

Uma amostra é `(X, length, y)`. Por exemplo, `X[4052]` corresponde ao cliente 52 no corte 120, com 64 eventos retidos e `y=1`. O evento que determina esse alvo é futuro e não entra na sequência. O par é elegível no treino oficial, mas não para decidir no dia 150.

Em um lote local cheio, `x` tem forma `(64, 64, 5)`, `lengths` tem 64 comprimentos e `y` tem 64 respostas. O primeiro 64 é o número de amostras do lote; o segundo é o máximo de eventos de cada histórico. A GRU também tem 64 unidades ocultas, uma terceira escolha independente. Dois processos com lotes locais cheios formam um lote global de 128 amostras.

### Passo 2 · Produzir um escore por cliente e corte

```python
packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
_, h = self.rnn(packed)
return self.out(h[-1]).squeeze(-1)
```

`pack_padded_sequence` informa onde termina cada histórico real. Para uma amostra com 25 eventos, os 39 preenchimentos não devem atualizar a memória. A GRU processa a sequência em ordem e resume o histórico no estado final. A camada linear transforma as 64 coordenadas desse estado em um único **logit**, um escore real. Para ordenar riscos, não precisamos aplicar a sigmoide. Um escore ordenável não garante probabilidade calibrada.

### Passo 3 · Aprender com o erro

`binary_cross_entropy_with_logits` compara o escore com o alvo binário e incorpora a sigmoide de forma numericamente estável. `backward()` calcula os gradientes. O DDP sincroniza os gradientes das réplicas durante essa etapa. `Adam.step()` atualiza os parâmetros com taxa 0,01; `zero_grad()` limpa os gradientes para o próximo passo. Mantivemos **300 atualizações**, e não 300 épocas.

**Teste de compreensão:** se o modelo e o otimizador são iguais, por que as previsões podem mudar? Porque a composição e a ordem dos lotes influenciam a trajetória das atualizações. A seguir, separamos essa mudança da troca do armazenamento.

## 6. DDP sincroniza gradientes; quem divide os exemplos? · 1 min 30

**Na tela:** mostrar dois processos. Antes, cada um percorria 6.000 pares. Depois, cada um percorre 3.000 pares diferentes.

### Passo 4 · Reconstruir a referência e corrigir a distribuição

**R0, recebido.** Em [treino.py](../case/treino.py), cada processo cria seu próprio carregador sobre o treino inteiro:

```python
dl = DataLoader(DS(args.dados, "treino"), batch_size=64, shuffle=True, num_workers=0)
```

`shuffle=True` troca a ordem dos exemplos. Não atribui subconjuntos aos processos. As permutações podem ser distintas e ainda percorrer exatamente o mesmo conjunto. A semente de treino de R0 não foi controlada.

**R1, controle.** Reproduz essa política com permutações independentes, sementes registradas e medição por processo. Usa o leitor original e `BatchSampler` com `default_collate`. Não reproduz a ordem aleatória desconhecida de R0. Na primeira época conjunta, os processos consumiram **12.000 registros para 6.000 pares únicos**.

**R2, correção.** [revisao/dados.py](../estudo/01_revisao/revisao/dados.py) usa `DistributedSampler` com a mesma semente global, o número de processos e o identificador de cada processo (*rank*). `set_epoch` renova a permutação a cada época. Na primeira época foram **6.000 registros para 6.000 pares únicos**. O último lote parcial é mantido; se o tamanho não for divisível pelo número de processos, pode haver preenchimento, explicitamente contado.

**Por que isso não cortou o treino pela metade?** Em R2, cada processo recebe `3.000 = 46 × 64 + 56` amostras, ou 47 passos por época. Em 300 passos são seis épocas completas e mais 18 lotes: `6 × 6.000 + 18 × 128 = 38.304` exemplos globais. R1 também consumiu 38.304 em 300 passos, com agrupamentos diferentes. A correção é de cobertura por época, não de quantidade total de trabalho.

## 7. A leitura ficou mais rápida sem mudar as previsões · 1 min 45

### Passo 5 · Trocar o leitor e medir com lotes iguais

**Antes, R2:** `DS.__getitem__` chama `np.load` por amostra. Para um lote cheio, cada processo abre 64 arquivos. **Depois, R3:** o leitor mapeia `X.npy` e `lengths.npy`, materializa a parte da base usada pelo processo e busca as linhas de um lote de uma vez:

```python
ids = torch.as_tensor(indices, dtype=torch.long)
return tuple(t.index_select(0, ids) for t in (self.x, self.lengths, self.y))
```

**Na tela:** 100 pares R2 → R3, tempos medianos de 11,088 s e 6,181 s e ganho pareado mediano de 1,775×. R3 foi mais rápido em 100/100. O tempo acumulado mediano de leitura no processo 0 caiu de 4,725 s para 0,013 s; o pico de RSS subiu 21,6 MiB na mediana pareada. [Protocolo completo](PLANO_EXECUCAO.md#etapa-7).

**Apenas para perguntas sobre a V1:** a inicialização e os índices são iguais dentro de cada um dos três pares exploratórios abaixo.

- Semente 11: 11,918 s → 6,881 s (**1,73×**).
- Semente 22: 14,123 s → 9,133 s (**1,55×**).
- Semente 33: 14,252 s → 6,729 s (**2,12×**).

Nas três sementes, as verificações encontraram os mesmos percursos de índices, pesos e previsões em R2, R3 e R4. No processo 0, semente 11, a leitura acumulada caiu de 5,170 s para 0,017 s; o percentil 95 por lote, de 26,763 ms para 0,099 ms. Em contrapartida, o pico mediano de RSS do comando passou de 819 para 896 MiB entre R2 e R3. Para grandes bases, limitar o tamanho dos blocos e a memória por processo.

**Histórico:** 2,05× era a razão entre as duas medianas da V1; 1,73× era a mediana de três razões pareadas. Nenhuma substitui os 1,775× das 100 sementes. Não aplicar ao treino o intervalo de confiança do preparo.

### Passo 6 · Salvar o suficiente para continuar

**R4** substitui o salvamento de pesos por um [checkpoint completo](../estudo/01_revisao/revisao/checkpoint.py) a cada 50 passos. Inclui modelo, estado do Adam, passo, configuração, assinatura dos dados, geradores aleatórios e resumo da sequência de índices por processo. O processo 0 grava em arquivo temporário e o substitui atomicamente.

Na semente 11, parar no passo 150 e retomar até o 300 reproduziu o treino contínuo, inclusive o estado do Adam. O custo acumulado dos checkpoints no processo 0 foi 0,026 s. A demonstração foi controlada, com a mesma topologia, e não simula falha de disco. A mediana de R4 abaixo da de R3 não prova que salvar mais estado acelera o treino.

## 8. O modelo passou a detectar melhor as fraudes? · 1 min 30

### Passo 7 · Separar a velocidade da qualidade preditiva

**Na tela:** em 100 sementes, a AP média oficial subiu de 0,25075 para 0,25187 (R4 melhor em 54, pior em 46). Não demonstramos superioridade. R2/R3/R4 coincidiram exatamente em cada semente. Sem novo bootstrap.

**Referências da V1:** três perguntas e três medições diferentes. Nunca comparar o comando inteiro de R0 com apenas o laço de R4.

1. **O programa terminou mais cedo?** Sim. Na V1, o comando de treino com inicialização, avaliação e encerramento caiu de 34,93 s (R0) para 11,95 s (R4, semente 11), razão de 2,92×. Com a geração compartilhada e o preparo daquela mesma rodada, os totais foram 48,42 e 14,68 s. R0 não mediu seu laço interno.
2. **O ranking melhorou?** Não demonstramos isso. O código imprime “PR-AUC”, mas usa `average_precision_score`. A Average Precision (AP) pondera a precisão pelo aumento de cobertura dos positivos à medida que descemos o ranking. AP não é acurácia nem percentual de fraudes detectadas. A AP oficial conjunta foi 0,2545 em R0 e 0,2519 em R4, com sementes não comparáveis. No contraste controlado R4 − R1, semente 11, a diferença foi −0,00076 (IC 95%: −0,02186 a +0,01896). O intervalo inclui zero; não demonstra equivalência.
3. **Poderíamos ter feito a previsão naquela data?** Para o dia 150, o protocolo oficial usa treino em 60/90/120 e resulta em AP 0,2765. Na simulação operacional T150, usamos apenas 60/90 e ajustamos novamente a normalização até 90: AP 0,2750 com os mesmos 184 positivos em 2.000 pares (9,20%). No dia 180, R4 já era elegível: AP 0,2420, 201 positivos (10,05%). O tamanho do treino e o normalizador mudam junto com a elegibilidade. A diferença não identifica o efeito puro do atraso.

**Fala:** “A troca de leitura preservou as previsões quando fixamos os lotes. A correção da amostragem mudou os lotes de propósito. A primeira afirmação foi verificada por igualdade numérica. Para a segunda, estimamos a incerteza da diferença de AP.”

O processo 0 avalia os exemplos sem embaralhamento e reúne os escores dos dois cortes para calcular a AP conjunta. Não se tira a média das APs. Os alvos dos dias 150 e 180 amadurecem em 201 e 231, dentro dos 240 dias simulados. Dois cortes com os mesmos clientes não demonstram estabilidade de longo prazo, desempenho em novos clientes ou retorno financeiro.

## 9. Decisão, escala e alternativa tabular · 2 min

**Na tela:** “Adotar blocos e partição. Em CPU, preferir mais processos com uma thread. O tabular enriquecido venceu no teste oficial; no dia 150 operacional, as 12 variáveis da Dock foram mais estáveis.”

1. **Escala medida.** No fatorial 3×3 com 900 treinos, **P4T1** venceu o laço em 100/100 rodadas (mediana 4,97 s). P1T1 → P4T1: 2,19×. Com o mesmo orçamento de threads, P1T2 → P2T1 reduziu 42% o laço. Mais threads com 4 processos pioraram o tempo. No slide, usar [medianas_laco.svg](../estudo/04_escala/resultados/medianas_laco.svg). Detalhe em [escala/README.md](../estudo/04_escala/escala/README.md).

### Regressão linear do laço · ilustração

A reta resume os 900 tempos em segundos. Os códigos dos níveis 1, 2 e 4 são −1, 0 e +1, para processos e para threads. O modelo é

`tempo = 7,962 − 1,940·processos + 0,099·threads + 1,164·processos×threads`.

O intercepto é a média dos 900 laços. Um degrau de processos, na média das threads, reduz o laço em 1,940 s. Um degrau de threads, na média dos processos, soma 0,099 s. A interação, 1,164 s, muda esse efeito: com 1 processo, um degrau de threads reduz o tempo em 1,065 s; com 4 processos, aumenta em 1,263 s. O R² é 0,779 e o desvio típico do resíduo é 0,94 s.

**Tabela para o slide** — [coeficientes.csv](../estudo/04_escala/resultados/coeficientes.csv). O erro-padrão usa a rodada como agrupamento e descreve a repetição nesta máquina.

| Termo | Coeficiente (s) | Erro-padrão por rodada (s) |
|---|---:|---:|
| Intercepto | 7,962 | 0,021 |
| Processos | −1,940 | 0,022 |
| Threads | 0,099 | 0,006 |
| Processos × threads | 1,164 | 0,007 |

**Gráfico para o slide** — [regressao_linear.svg](../estudo/04_escala/resultados/regressao_linear.svg): um ponto é a média da célula e a linha tracejada é a reta. A tabela de conferência é [ajuste_por_celula.csv](../estudo/04_escala/resultados/ajuste_por_celula.csv).

| Célula | Média (s) | Mediana (s) | Reta (s) | Média − reta (s) |
|---|---:|---:|---:|---:|
| P1T1 | 10,94 | 10,94 | 10,97 | −0,03 |
| P1T2 | 11,49 | 11,28 | 9,90 | 1,59 |
| P1T4 | 8,41 | 8,35 | 8,84 | −0,43 |
| P2T1 | 6,54 | 6,49 | 7,86 | −1,32 |
| P2T2 | 7,55 | 7,53 | 7,96 | −0,41 |
| P2T4 | 7,54 | 7,52 | 8,06 | −0,52 |
| P4T1 | 5,03 | 4,97 | 4,76 | 0,27 |
| P4T2 | 7,01 | 6,94 | 6,02 | 0,99 |
| P4T4 | 7,16 | 7,08 | 7,28 | −0,13 |

A maior distância está em P1T2 e P2T1: dois threads não ficam no meio do caminho entre um e quatro. A reta mostra a direção da interação. A decisão continua sendo a mediana de P4T1, 4,97 s, mais rápida nas 100 rodadas. Os coeficientes descrevem esta CPU, esta semente e estes três níveis.
2. **GPU e nós (proposta, não medida).** Um processo por GPU, NCCL, lote global 128 e lotes 128/64/32. `S(p)` e `E(p)` no processo mais lento. Desenho em [GPU.md](../estudo/04_escala/GPU.md). Não extrapolar os segundos de CPU.
3. **Challenger.** LightGBM com 231 atributos: AP 0,2893 vs 0,2519 da GRU. Boruta: 35 variáveis, AP 0,2715. SHAP destaca volume, valor típico e gaps. No dia 150 operacional, Dock-12 (0,2921) > completo (0,2642). [challenger/README.md](../estudo/05_challenger/challenger/README.md).
4. **Ainda aberto.** Fatorial das otimizações de preparo (anexo C); profiler para separar cálculo e `all-reduce`; estabilidade em novas datas.

**Fechamento:** “Aceleramos o preparo e o treino sem mudar o problema. A escala em CPU favoreceu mais processos. A alternativa tabular ganhou no protocolo retrospectivo, mas a validade temporal continua mandatória.”

## Como transformar o material em relatório

As nove telas somam **14 minutos**. Para ganhar tempo, mostrar apenas o exemplo 6434, o trecho de `searchsorted`, os três pares de treino e os resultados principais. Deixar fórmulas e detalhes de auditoria para perguntas.

**Texto de abertura reutilizável:**

> Mantivemos a GRU e as definições do problema de fraude, mas mudamos a construção, o armazenamento e a distribuição das sequências. Em 100 rodadas pareadas, a revisão acelerou o preparo em 15,09× (IC 95%: 14,75–15,30×), preservando as 10.000 amostras. No treino com partição corrigida, a leitura em blocos reduziu o tempo nas 100 sementes e produziu pesos e previsões idênticos aos da leitura individual em cada uma. Não demonstramos ganho preditivo entre versões da GRU. Para representar decisões no dia 150, excluímos do treino os rótulos ainda indisponíveis.

**Distribuição sugerida das cinco páginas:** 1. pergunta, decisão e entidade 52; 2. código antes/depois, complexidade e ablação; 3. protocolo, resultados e incerteza do preparo; 4. GRU, partição, leitura, retomada e AP; 5. limitações, escala e fatorial. Os anexos abaixo são apoio à autoria e à defesa, não páginas extras do relatório limitado pela Dock. Citar o gerador fornecido, o ambiente e a participação de IA conforme o [README](../README.md).

---

## Anexo A · Como reproduzir o ganho e seu intervalo

### A.1. Desenho e unidade de análise

Uma **execução** é um subprocesso. Uma **rodada** reúne os seis tratamentos, cada qual uma vez. Um **bloco do bootstrap** contém seis rodadas vizinhas, portanto 36 medições antes de eventuais repetições e do truncamento final. Não há 600 observações independentes do ganho global: há 100 pares P0/PALL.

Usamos um Apple M2 Pro, 16 GiB, macOS ARM64 e Python 3.12. A semente 0 fixa os dados. A semente 2026 controla as [ordens sorteadas](../estudo/02_preparo/resultados/protocolo.json). A semente 42 controla a reamostragem dos tempos. São finalidades diferentes.

O [executor](../estudo/02_preparo/ablacao/executar.py) usa a sequência-base `0, 1, 5, 2, 4, 3` e seus deslocamentos módulo 6. Em cada ciclo completo do quadrado de Williams, sorteia os nomes dos tratamentos e a ordem das seis sequências. Cada variante ocupa cada posição uma vez e antecede imediatamente cada outra uma vez **dentro das sequências**. São 16 ciclos completos (96 rodadas) e quatro ordens em dois pares invertidos. No total, cada versão ocupa cada posição 16 ou 17 vezes. Cada par tem 50 precedências em cada direção, não necessariamente adjacentes. Isso reduz confundimento com ordem, mas não elimina efeitos de cache ou temperatura.

### A.2. Estimando o ganho

Para a variante `v` na rodada `r`, calcular `S(r,v) = T(r,P0) / T(r,v)`. Valores acima de 1 favorecem a variante. Na rodada 1, o [CSV](../estudo/02_preparo/resultados/medicoes.csv) registra P0 na posição 3 com 11,378604 s e PALL na posição 6 com 0,741151 s. A razão é aproximadamente 15,35×.

Ordenar as 100 razões. A média da 50ª e da 51ª é **15,0912×** para PALL. Para a redução percentual, calcular `100 × (1 − T(r,v)/T(r,P0))` em cada rodada e tomar a mediana: **93,3736%**. Não arredondar antes de calcular. A razão das medianas dos tempos não preserva o pareamento. Nenhuma regressão logarítmica foi usada nesta análise.

### A.3. Bootstrap circular pareado

O estimador pontual vem das medições reais. A reamostragem estima sua incerteza, sem novos preparos. O [código de análise](../estudo/02_preparo/ablacao/analisar.py) aplica o mesmo sorteio às cinco séries de razões, pois todas compartilham P0.

1. Manter as 100 rodadas em ordem cronológica. Existem 100 inícios possíveis de bloco, não apenas grupos fixos `1–6`, `7–12` etc.
2. Sortear com reposição `ceil(100/6) = 17` inícios uniformes. Para cada início, tomar seis rodadas consecutivas. Exemplo em numeração humana: começar em 98 produz `98, 99, 100, 1, 2, 3`. Blocos podem se sobrepor ou repetir.
3. Concatenar as 102 posições e manter as primeiras 100. Selecionar as rodadas inteiras; não sortear P0 e PALL separadamente.
4. Recalcular as cinco medianas. Repetir 10.000 vezes com `np.random.default_rng(42)`.
5. Para cada contraste, usar os percentis 2,5 e 97,5 das **10.000 medianas**, não das 100 razões observadas. Os quatro contrastes individuais são exploratórios, sem ajuste por multiplicidade.

**Diagnóstico.** Seis corresponde ao ciclo do desenho, não a uma estimativa de comprimento ótimo. Para PALL, a autocorrelação de primeira ordem foi 0,24. Bloco de 1 rodada: IC 14,97–15,26×. Bloco de 6, principal: 14,75–15,30×. Bloco de 12: 14,75–15,33×. O ganho mediano foi 15,03× quando P0 veio antes de PALL e 15,13× quando veio depois. Nos quatro períodos consecutivos de 25 rodadas: 15,16×, 14,69×, 15,52× e 14,97×.

O intervalo pressupõe condições aproximadamente estáveis e dependência local adequadamente representada pelos blocos. Não prevê outra máquina, outra população, uma execução futura ou o ganho do treino. [Passos de reprodução e controles de integridade](../estudo/02_preparo/ablacao/README.md).

## Anexo B · Guia de leitura da modelagem e das métricas

**Ordem prática de estudo:** abra estes pontos em sequência. Ao fim de cada passo, tente responder à pergunta sem consultar os números.

1. [treino.py · `DS` e `Modelo`](../case/treino.py): como uma matriz `64 × 5` vira um escore, e o que impede o preenchimento de contaminar o estado final?
2. [treino.py · `worker`](../case/treino.py): o que sincroniza os gradientes? Qual linha deixa cada processo percorrer a base inteira?
3. [revisao/dados.py · `lotes` e `Dados.lote`](../estudo/01_revisao/revisao/dados.py): qual parte escolhe os índices e qual parte busca seus valores? Por que são problemas distintos?
4. [revisao/treino.py · `treinar` e `consolidar`](../estudo/01_revisao/revisao/treino.py): onde começa e termina o cronômetro? Por que somar os tempos dos dois processos contaria duas vezes o trabalho simultâneo?
5. [revisao/checkpoint.py](../estudo/01_revisao/revisao/checkpoint.py) e [revisao/validar.py](../estudo/01_revisao/revisao/validar.py): o que o Adam perderia se restaurássemos apenas os pesos? Como o hash dos índices distingue dois caminhos de treino?
6. [experimentos.py](../estudo/01_revisao/experimentos.py) e [publicar.py](../estudo/01_revisao/publicar.py): qual comparação mede leitura, qual mede a solução completa e qual mede o impacto da amostragem no ranking?

### B.1. Resultados comparáveis

Medianas das sementes 11, 22 e 33. A faixa entre parênteses é mínimo–máximo observado do laço, não IC. A vazão é `exemplos reais de todos os processos / tempo do processo mais lento`. O laço inclui leitura e checkpoints, não inclui inicialização nem avaliação.

```text
Versão   Mudança             Laço em s (mín–máx)   Exemplos/s   AP oficial   Comando em s
R1       Controle            15,36 (12,77–17,05)      2.494       0,2437         24,39
R2       Partição            14,12 (11,92–14,25)      2.712       0,2548         22,15
R3       Leitura por lote     6,88 ( 6,73– 9,13)      5.567       0,2548         13,10
R4       Retomada completa    6,63 ( 6,42– 7,63)      5.778       0,2548         12,88
```

R0 fica fora deste quadro: rodou uma vez, sem instrumentação interna nem semente de treino registrada. Também não confundir **12,88 s**, mediana de três comandos R4, com **11,95 s**, comando R4 da semente 11 usado na comparação de ponta a ponta. R1→R2 muda a exposição aos exemplos. R2→R3 mantém os lotes. R3→R4 testa recuperação.

### B.2. O outro bootstrap: diferença de AP

Para a semente 11, R1 obteve AP 0,252644 e R4, 0,251885. O [procedimento em publicar.py](../estudo/01_revisao/publicar.py) alinha as previsões por `(entity_id, corte)`, verifica os alvos e sorteia 2.000 entidades com reposição por repetição. A multiplicidade de uma entidade é o peso comum nos dois modelos e nos dois cortes. Calcula-se novamente a AP conjunta de cada modelo e então `AP(R4) − AP(R1)`.

Foram 2.000 sorteios válidos, semente 2026. A diferença observada foi −0,00076; IC percentil de 95% de −0,02186 a +0,01896. Esse intervalo trata da população de entidades, condicionado aos modelos e às datas observados. Não reamostra execuções, não cobre novas sementes de treino e não estabelece equivalência preditiva. A igualdade de R2/R3/R4 foi testada diretamente em cada semente.

## Anexo C · Fatorial proposto, não executado

**Pergunta prioritária:** pré-alocar a saída reduz mais tempo quando a gravação é em blocos? Essa é a interação C × D. Os controles atuais medem C com D desligado e D com C desligado. PALL muda também A, B e detalhes do código. Falta uma comparação limpa de C com D ligado.

Usar quatro fatores binários: A pré-cálculo, B busca, C pré-alocação, D escrita em blocos. Construir 16 combinações em um caminho de código comum. Fixar iteração, transformações auxiliares, precisão, verificações e política de escrita dentro de cada nível. Verificar equivalência de todos os tratamentos e manter os programas reais como referências externas se não coincidirem com os extremos controlados.

Sortear a ordem das 16 combinações em cada rodada, usar a rodada como bloco experimental e definir o número de repetições por precisão desejada após um piloto. Não confundir esse bloco experimental com os blocos de reamostragem do anexo A.

Para A e B fixos, chamar `Tcd` de tempo com os níveis de C e D indicados pelos dois dígitos. Escolher a escala antes de analisar:

- **Segundos poupados:** comparar `(T01 − T11) − (T00 − T10)`. Zero significa que ligar C poupa a mesma quantidade de segundos com e sem D.
- **Efeito proporcional:** comparar `(T01 / T11) / (T00 / T10)`. Um significa que o fator de aceleração de C não depende de D. Em `log(tempo)` esse contraste vira diferença de diferenças; a referência é zero.

Exemplo hipotético: 10 → 8 s sem D e 5 → 4 s com D. C economiza 2 s e 1 s, mas reduz ambos em 20%. Existe interação na escala aditiva, não na multiplicativa. Predefinir a pergunta principal, estimar os efeitos com incerteza e verificar resíduos, ordem e dependência temporal. A distância entre os ganhos individuais e o conjunto motiva a investigação; não comprova sinergia.
