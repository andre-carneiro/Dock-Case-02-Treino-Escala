# Dock | Plano de execução do case 02 — Treino em escala e dados

> **Registro histórico.** Este documento guarda o planejamento e a primeira rodada, com a nomenclatura interna (R1 a R4, P2T1 etc.) e números antigos do challenger. Os resultados finais estão em [entrega/relatorio.pdf](../entrega/relatorio.pdf), na apresentação em `entrega/` e em [estudo/05_challenger/resultados_cenarios](../estudo/05_challenger/resultados_cenarios/).

> **Fechamento experimental · 17/12/2026.** Etapas 7–9 concluídas. Estado curto e comandos: [RETOMADA.md](RETOMADA.md). [Etapa 7](#etapa-7): 400 treinos. [Etapa 8](#etapa-8): 900 medições de escala e proposta de GPU. [Etapa 9](#etapa-9): LightGBM, Boruta e SHAP. As caixas de seleção preservam o planejamento inicial, não o status da entrega.

**Pergunta central:** conseguimos treinar a mesma GRU de forma mais eficiente, com distribuição correta dos dados e resultados que possam ser reproduzidos? E quais conclusões sobre fraude seriam válidas no dia em que a previsão teria de ser feita?

A referência para a entrega é o [enunciado](../README.md). O [documento-base da defesa](BASE_APRESENTACAO.md) detalha a V1, as 600 execuções de preparo e o fatorial proposto, ainda não executado. A [vaga de Research Scientist – Statistical Machine Learning](https://integritygroup.inhire.app/vagas/526d0c9e-a1da-48cf-9fd7-f5ef9b8defef/research-scientist-statistical-machine-learning) orienta os diferenciais: hipóteses testáveis, avaliação temporal, comparações justas e quantificação da incerteza.

## 1. O que é obrigatório, o que exige computador e o que é opcional

**Obrigatório e computacional**

- [ ] Executar a versão recebida sem alterações e guardar o resultado de referência (*baseline*).
- [ ] Implementar e entregar melhorias relevantes em código executável. Não é preciso corrigir tudo.
- [ ] Comparar original e revisado quantitativamente. Salvar as métricas em CSV ou JSON, não apenas no console.
- [ ] Registrar dados utilizados, sementes, versões, parâmetros e comandos. Usar o gerador fornecido, sem substituir a base por dados externos.

**Obrigatório de análise e comunicação**

- [ ] Diagnosticar e priorizar problemas; justificar escolhas, custos, limitações e o que ficou de fora. Cobrir carregamento, distribuição, escala, reprodutibilidade, recuperação e validade temporal.
- [ ] Explicar a adaptação a várias GPUs e, se aplicável, vários nós, incluindo como medir eficiência. **CPU basta**; não precisamos contratar infraestrutura.
- [ ] Entregar, além do código e das métricas, um README curto, relatório de **até 5 páginas** e apresentação de **até 15 minutos**. Declarar ferramentas, inclusive IA, e o que foi gerado ou adaptado.

**Nossa implementação recomendada:** corrigir a amostragem distribuída, testar uma forma de leitura em bloco e demonstrar recuperação de falha. Manter uma comparação oficial e uma análise temporal separada. São escolhas técnicas, não uma lista de implementações impostas pela banca.

**Diferenciais se sobrar tempo:** intervalo de confiança por entidade, referência tabular com LightGBM e perfil mais detalhado do preparo. Não há exigência de maximizar AP, trocar a GRU, usar Spark, treinar um Transformer ou executar em GPU.

## 2. Entenda o problema antes de otimizar

A unidade de previsão é o par **(entidade, dia de corte)**, não uma transação. Para uma entidade ativa no dia `c`, queremos saber se ocorrerá pelo menos uma fraude em `(c, c + 30]`. Como a confirmação pode levar até 21 dias, o rótulo completo só é considerado disponível em `c + 51`.

- `gerar_dados.py` simula 2.000 entidades por padrão, durante 240 dias. A partir do dia 120 muda o risco de um dos perfis. Investigar estabilidade por corte sem usar o perfil latente como feature.
- `comum.py` cria as amostras, os alvos e a data de maturação. `prep_pipeline.py` usa até 64 eventos por entidade, cinco atributos por evento e preenchimento com zeros. A normalização global usa eventos até o último corte de treino.
- `treino.py` lê as sequências, treina uma GRU com Adam e perda binária, em CPU com PyTorch DDP/Gloo. O processo 0 avalia o teste. `features_tabulares.py` fornece uma alternativa opcional para comparação.

**Distinção essencial:** uma feature pode ser perfeitamente válida no dia `c` e ainda assim o treinamento usar um rótulo que não estaria disponível na data da previsão. Vamos testar as duas coisas separadamente.

## 3. Passo a passo

### Etapa 0 — Preservar o original e preparar o ambiente

**Computacional · antes de editar qualquer script.** Preservar os sete arquivos recebidos em uma cópia de referência ou em uma primeira versão local. Separar saídas por execução: `runs/<versao>/<id>/`. O original grava `ckpt.pt` no diretório atual e usa uma porta fixa; arquivar o checkpoint e executar um treino de cada vez.

Na máquina inspecionada há um M2 Pro, 10 núcleos e 16 GiB de memória. O `python3` padrão é 3.14 e não listou PyTorch instalado. Há Python 3.12 disponível. Proposta para o macOS, a partir da raiz:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install psutil
python -c "import torch; print(torch.__version__); assert torch.distributed.is_gloo_available()"
python -m pip freeze > ambiente.txt
```

`psutil` será usado para medir recursos. O `requirements.txt` inclui LightGBM, embora o enunciado o trate como opcional. Se houver problema só nessa dependência, instalar o núcleo (`numpy`, `pandas`, `scikit-learn`, `torch` nas versões permitidas) e documentar a separação.

**Pronto quando:** original preservado, Gloo disponível, versões registradas e diretório de resultados definido.

### Etapa 1 — Executar a referência oficial

**Computacional · obrigatório.** Rodar os três comandos do README, com cronômetro externo. No macOS, `/usr/bin/time -l` também registra informações de recursos; capturar a saída normal e a de erro nos logs da execução.

```bash
/usr/bin/time -l python gerar_dados.py --seed 0 --saida dados
/usr/bin/time -l python prep_pipeline.py --dados dados --saida shards
/usr/bin/time -l python treino.py --dados shards --nproc 2 --passos 300
```

1. Arquivar os logs, o `preparo.json`, as contagens do `indice.csv`, as perdas, o checkpoint e a métrica final. Registrar tamanho e quantidade de arquivos.
2. Por corte, contar entidades, amostras, positivos e prevalência. Verificar unicidade de `(entity_id, corte)`, comprimentos de 1 a 64 e ausência de valores não finitos em `X`.
3. Distinguir a semente 0 **dos dados** das sementes **do treino**. O original não fixa estas últimas. Marcá-las como não controladas, sem atribuir retroativamente uma semente ao resultado.

**Pronto quando:** existir uma execução completa e rastreável do original, mesmo que seu desempenho seja ruim. O número impresso como `PR-AUC` vem de `average_precision_score`: reportar como **Average Precision (AP)**, não como área trapezoidal.

### Etapa 2 — Auditar a validade temporal

**Análise prioritária + testes computacionais recomendados.** Antes de escolher otimizações, fixar dois protocolos:

1. **Oficial, para comparar o sistema:** treinar nos cortes 60, 90 e 120; testar em 150 e 180. Preservá-lo no antes/depois. É uma avaliação retrospectiva; o resultado do corte 150 não representa uma implantação naquele dia.
2. **Operacional, para avaliar a decisão real:** para cada dia de previsão `t`, usar apenas cortes de treino com `rotulo_disponivel_em <= t`. No dia 150 entram 60 e 90 (maduros em 111 e 141); o corte 120 só amadurece em 171. No dia 180 entram 60, 90 e 120. Reajustar a normalização até 90 e 120, respectivamente, seguindo a convenção do código. Reutilizar o modelo oficial para 180 se treino, parâmetros e semente coincidirem.

Exemplo para a entrevista: no dia 150, preveremos eventos em `(150, 180]`, avaliáveis no dia 201. O problema não é sobreposição dessas janelas: é que ainda podem chegar confirmações da janela anterior. O teste de 180 amadurece em 231, dentro dos 240 dias simulados.

**Como testar:** criar casos mínimos para evento em `c`, em `c + 30` e após a janela; confirmação no corte e logo depois; truncamento em 64 eventos. Com o normalizador congelado, alterar o futuro e verificar que `X` anterior não muda. Separadamente, modificar eventos pós-treino e verificar que não afetam os parâmetros globais. No protocolo operacional, rejeitar qualquer treino com rótulo imaturo.

**Pronto quando:** os dois protocolos tiverem nomes e resultados separados, com AP, positivos e prevalência por corte. Não usar o teste para escolher hiperparâmetros, sementes ou a versão vencedora.

### Etapa 3 — Medir antes de priorizar

**Computacional + diagnóstico obrigatório.** Criar uma cópia instrumentada que preserve o algoritmo original. Usar `time.perf_counter()` por processo e um monitor externo da árvore de processos. Comparar o tempo da cópia com o original para detectar custo da instrumentação.

- **Distribuição — prioridade alta por correção.** Cada processo hoje embaralha o conjunto inteiro. DDP sincroniza gradientes, mas não divide os dados. Registrar os índices consumidos por processo, interseção e união na mesma época completa. Contar por amostra, não só por entidade. Não presumir que os lotes sejam idênticos.
- **Leitura — hipótese de custo.** Um `.npz` é aberto por amostra, inclusive na avaliação. Medir espera por `next(iterator)`, p50/p95 por lote e tempo de avaliação. Com pré-carregamento, espera observada não equivale ao custo total de leitura.
- **Cálculo e comunicação.** Medir forward, backward, passo do otimizador, gravação e esperas finais por processo. Usar `torch.profiler` em uma janela curta separada para inspecionar coletivas se visíveis. Backward inclui comunicação sobreposta; a barreira final também inclui espera pela avaliação no processo 0. Não chamar tudo de comunicação.
- **Preparo e recursos.** Cronometrar geração, construção das sequências e gravação. Amostrar CPU e memória residente dos processos; indicar intervalo, unidade e possível dupla contagem de memória compartilhada. Registrar threads por processo para detectar concorrência excessiva.

**Pronto quando:** cada problema tiver evidência, impacto, custo estimado de correção e uma decisão. Priorizar erros de validade mesmo que não tenham custo em segundos. Se a leitura não for relevante, direcionar o esforço ao gargalo medido.

### Etapa 4 — Corrigir a distribuição e tornar o treino repetível

**Computacional · primeira melhoria proposta em `treino.py`.**

1. Controlar Python, NumPy e PyTorch. Usar a mesma inicialização do modelo e a mesma semente de permutação global entre processos. Separar os geradores do carregador e das demais operações aleatórias.
2. Usar `DistributedSampler` com `num_replicas`, `rank` e `seed`; remover `shuffle=True` do `DataLoader` e chamar `sampler.set_epoch(epoca)` antes de criar cada iterador.
3. Definir a política do último lote. Começar mantendo lotes parciais e medir eventual repetição de índices para igualar os processos. Se houver descarte ou preenchimento, contabilizar e explicar.
4. Testar que todos fazem o mesmo número de atualizações, que a união cobre a época esperada e que não há interseção além do preenchimento declarado. Verificar nova permutação na época seguinte e repetição com a mesma semente.

**Pronto quando:** os testes passarem. Manter GRU, perda, Adam, taxa `0,01`, 300 passos e lote local 64 em dois processos. O lote global nominal é 128; contar os exemplos reais. A correção muda a exposição aos dados e pode alterar a AP. Não vendê-la como otimização puramente computacional.

### Etapa 5 — Reduzir o custo de leitura sem mudar as amostras

**Computacional · segunda melhoria, condicionada ao perfil.** O limite de 10.000 amostras × 64 × 5 × 4 bytes é cerca de 12,8 MB só para `X`. É razoável testar uma representação em memória neste case.

1. Em `prep_pipeline.py`, gravar blocos contíguos de `X`, comprimentos e `y`, indexados pelo mesmo `i`. Preservar a máscara ou provar que `posição < length` a reconstrói. Não alterar ordem dos eventos, normalização, deltas ou corte.
2. Em `treino.py`, começar com leitura única por processo e acessar por índice no treino e na avaliação. Comparar com memória mapeada se o volume justificar. Avaliar `num_workers=0` primeiro e depois 1 ou 2; no macOS, iniciar processos pode custar mais que a leitura.
3. Comparar todos os registros antigos e novos por chave. Exigir igualdade de rótulos, comprimentos e índices; testar `X` com tolerância definida antes da comparação. Com pesos e lotes fixos, comparar logits e perda. Contar o custo inicial de carregar os blocos.

**Pronto quando:** houver teste de equivalência, tempo de preparo, espera por lote, memória e tempo total antes/depois. Se o ganho não compensar, manter a opção simples e registrar o resultado negativo.

### Etapa 6 — Demonstrar recuperação após falha

**Computacional recomendado · análise obrigatória no diagnóstico.** O original salva apenas pesos a cada 50 passos. Isso não restaura o estado do Adam nem a posição na época.

- Salvar modelo, otimizador, passo, época, próximo lote, configuração, identidade dos dados e estados aleatórios por processo. Registrar a semente do amostrador e o número de processos. Escrever em arquivo temporário e renomear atomicamente no mesmo volume.
- Restaurar em todos os processos com a mesma topologia. Recriar a permutação e retomar pelo próximo lote, sem consumir aleatoriedade do modelo para saltar lotes. Começar com `num_workers=0` para tornar o teste auditável.
- Comparar 300 passos contínuos com parada após o checkpoint 150 e retomada até 300. Conferir sequência de índices, estado do otimizador, pesos, perdas e AP. Registrar tolerâncias e tempo de escrita/retomada. Se só for possível recuperar por época, declarar a perda máxima de trabalho.

**Pronto quando:** a retomada for demonstrada, ou a limitação e o plano de correção estiverem explícitos. Não prometer equivalência bit a bit entre plataformas.

<a id="etapa-7"></a>

### Etapa 7 — Comparar as versões do treinamento · concluída em 15/12/2026

**Resultado principal:** a versão final (R4) terminou antes do controle (R1) em todas as 100 sementes. A redução mediana foi de **44,27% no laço de treino** e **34,09% no comando completo**. Quase todo o ganho veio da leitura em blocos. Não demonstramos melhora consistente na ordenação de risco de fraude.

#### Como construímos as 400 execuções

1. **Fixamos os dados.** Reutilizamos a base sintética da V1 (semente 0): 6.000 pares entidade–corte para treino nos dias 60, 90 e 120 e 4.000 para teste nos dias 150 e 180. O teste é o oficial, retrospectivo. Não repetimos a simulação operacional T150, a referência original R0 (sem semente de treino registrada), a interrupção controlada nem a comparação de escala.
2. **Variamos a semente do treino.** Cada uma das sementes de 1 a 100 definiu uma rodada com quatro treinos iniciados do zero. Dentro da rodada, usamos a mesma semente nas quatro versões. As mudanças são cumulativas: R1 controla a política original; R2 corrige a partição; R3 muda a leitura; R4 amplia o checkpoint. Cada contraste adjacente mede a mudança sobre a versão anterior, não seu efeito isolado em qualquer combinação.
3. **Sorteamos e balanceamos a ordem.** A semente 2026 determinou a ordem das sementes e das versões em 25 ciclos de Williams de quatro rodadas. Cada versão ocupou cada posição 25 vezes. Executamos um treino após o outro: na primeira rodada, semente 39, R3 → R4 → R1 → R2; na segunda, semente 7, R4 → R2 → R3 → R1. Isso distribui possíveis efeitos de cache e temperatura, sem eliminá-los.
4. **Mantivemos o trabalho comparável.** GRU de 64 unidades, BCE com logits, Adam a 0,01, 300 atualizações, dois processos DDP/Gloo em CPU, uma thread de cálculo por processo e lote local 64. Os dois processos cooperaram dentro de cada treino. Com os lotes parciais, cada execução consumiu 38.304 exemplos, não `300 × 128`.

#### O que medimos e como calculamos o ganho

- **Laço (`treino_s`):** da barreira inicial até terminar o passo 300, incluindo leitura dos lotes e checkpoints a cada 50 passos. Medimos leitura, cálculo, sincronização dos gradientes junto com o cálculo retroativo e atualização do Adam a cada passo. Usamos o maior tempo dos dois processos, não a soma. A vazão é `38.304 / treino_s`.
- **Comando (`tempo_s`):** inclui também inicialização, carga inicial, avaliação e encerramento. Não inclui geração nem preparo. Amostramos CPU e memória residente (RSS) da árvore de processos a cada ~100 ms; a soma do RSS pode contar páginas compartilhadas mais de uma vez.
- **Comparação pareada:** para cada semente, calculamos `tempo_antes / tempo_depois` e `100 × (1 − tempo_depois / tempo_antes)`. Reportamos a mediana de cada uma das duas séries de 100 valores. Os tempos por versão são medianas descritivas; dividir essas medianas não reproduz necessariamente o ganho pareado. A faixa central vai do percentil 25 ao 75. Não fizemos bootstrap nem calculamos intervalos de confiança nesta bateria.

#### O que cada mudança entregou

**R1 → R2 · Partição das amostras.** O tempo mediano passou de 11,118 s para 11,088 s (ganho pareado de **1,002×**, redução de 0,19%; R2 mais rápido em 53/100). Em R1, cada processo embaralhava os 6.000 exemplos por conta própria. Na primeira época conjunta, eram 12.000 consumos para 6.000 pares únicos. Com `DistributedSampler` e `set_epoch`, cada processo recebeu 3.000 pares distintos: 6.000 consumos, nenhuma repetição. A cobertura mudou, mas o total de atualizações continuou igual. Adotamos R2 pela correção da distribuição.

**R2 → R3 · Leitura em blocos.** Substituímos a abertura de um `.npz` por exemplo pela seleção de lotes em memória com `index_select`. O treino passou de 11,088 s para 6,181 s (**1,775×**, redução de **43,67%**; R3 mais rápido em 100/100). Os ganhos variaram de 1,61× a 1,92×. No processo 0, a leitura acumulada mediana caiu de 4,725 s para 0,013 s, cerca de 360× na comparação pareada. O pico de RSS do comando aumentou 21,6 MiB na mediana das diferenças pareadas. A leitura acelerou muito mais que o treino porque a GRU ainda precisa calcular e sincronizar gradientes.

**R3 → R4 · Checkpoint completo.** O treino passou de 6,181 s para 6,194 s (**1,000×** arredondado, aumento mediano pareado de 0,016%; R4 mais rápido em 49/100). Salvar também Adam, passo, configuração, identidade dos dados e estados aleatórios acrescentou 17,1 ms ao tempo acumulado de gravação no processo 0, na mediana pareada. Mantivemos R4 pela capacidade de retomada. A recuperação do passo 150 ao 300 foi verificada separadamente na V1, não 100 vezes.

#### Resultado conjunto e decisão

- **Laço R1 → R4:** 11,118 s → 6,194 s; ganho pareado mediano de **1,794×** (50% centrais: 1,742×–1,820×). A vazão mediana subiu de 3.445 para 6.184 exemplos/s.
- **Comando R1 → R4:** 17,565 s → 11,632 s; **1,517×** (50% centrais: 1,492×–1,536×). O ganho é menor porque nem todas as etapas do comando aceleraram na mesma proporção. R4 venceu em 100/100 nos dois relógios. Esses tempos não devem ser somados aos ganhos relativos das 600 execuções de preparo.
- **Qualidade preditiva:** calculamos `average_precision_score` sobre os 4.000 escores reunidos por execução e depois a média entre sementes. A AP média foi **0,25075 em R1 e 0,25187 em R2, R3 e R4**. A diferença média R4 − R1 foi +0,00112, com 54 aumentos e 46 quedas. Por corte, as médias de R1 → R4 foram 0,26944 → 0,27150 no dia 150 e 0,24411 → 0,24467 no dia 180. A AP conjunta não é a média desses cortes.
- **Equivalência:** em cada uma das 100 sementes, R2, R3 e R4 produziram os mesmos percursos de índices por processo, pesos finais e previsões, com comparação exata. Isso não vale para R1: a partição em R2 muda a composição dos lotes. Variar sementes na mesma base não mede a incerteza sobre novos clientes ou períodos.

**Conclusão para a defesa:** adotamos R4. A partição corrige a cobertura, a leitura em blocos reduz o tempo sem alterar previsões e o checkpoint permite retomar o treino com baixo custo. O ganho demonstrado é computacional. A pequena diferença média de AP não sustenta a afirmação de que o modelo detecta melhor as fraudes.

**Rastreabilidade:** [orquestrador](../estudo/03_treino/treino_400.py) · [agenda e hashes](runs/treino_400/protocolo.json) · [400 medições](runs/treino_400/medicoes.csv) · [100 verificações de equivalência](runs/treino_400/equivalencia.json). Para reproduzir com `runs/v1` já preparado, usar o ambiente do README e uma saída nova: `python treino_400.py --base runs/v1 --saida runs/treino_400_replica`. As saídas em `runs/` são locais.

<a id="etapa-8"></a>

### Etapa 8 — Medir escala em CPU e explicar a migração para GPU

**Pergunta:** mantendo R4 e o mesmo volume de trabalho, o que muda se dividirmos cada lote entre dois processos? Na etapa 7 fixamos dois processos e mudamos o código. Aqui fixamos o código e mudamos a distribuição do trabalho.

**Evidência disponível na V1:** uma execução por configuração, com DDP/Gloo nos dois casos, semente 11, lote global nominal 128, 300 passos, 38.304 exemplos e duas threads de cálculo no total.

- [Um processo](runs/v1/um_processo/medicao.json) com duas threads e lote 128: laço de 13,12 s, 2.920 exemplos/s, comando de 21,54 s e pico de RSS de 532 MiB.
- [Dois processos](runs/v1/R4/medicao.json) com uma thread e lote 64 cada: laço de 6,42 s, 5.963 exemplos/s, comando de 11,95 s e pico de RSS de 1.039 MiB.

**Leitura inicial:** observamos **2,04× no laço e 1,80× no comando**, com quase o dobro do RSS somado. Não houve duplicação do orçamento de threads nem comparação com um treino sem DDP. Uma medição por configuração não demonstra escala superlinear. Não usar a mediana de R4 das 100 sementes como denominador para a execução única de um processo.

#### Fatorial 3 × 3 · concluído em 17/12/2026

Cruzamos 1/2/4 processos com 1/2/4 threads por processo no R4, semente 11, 100 rodadas sequenciais e 900 treinos. Ordem balanceada (semente 2026). Cada configuração precede qualquer outra em 50 rodadas. Os lotes globais foram reconstruídos e conferidos: 38.304 exemplos em todas as topologias. Sem bootstrap. [Protocolo](../estudo/04_escala/escala/README.md) · [medições](../estudo/04_escala/resultados/medicoes.csv) · [resumo](../estudo/04_escala/resultados/resumo.json).

Tempos medianos do laço (`treino_s`), em segundos:

|  | 1 thread | 2 threads | 4 threads |
|--|--:|--:|--:|
| **1 processo** | 10,945 | 11,278 | 8,348 |
| **2 processos** | 6,488 | 7,533 | 7,524 |
| **4 processos** | **4,969** | 6,943 | 7,083 |

- **Melhor configuração:** P4T1 (4×1). Venceu o laço em **100/100** rodadas e o comando em **97/100**.
- **P1T1 → P4T1:** ganho pareado mediano **2,19×** no laço (−54,32%) e **1,46×** no comando (−31,37%).
- **P2T1 → P4T1:** −23,45% no laço e −7,71% no comando; RSS mediano sobe de 1.120 para 1.580 MiB.
- **P1T2 → P2T1** (mesmo orçamento de 2 threads): −42,18% no laço. Distribuir exemplos entre processos foi melhor do que dar duas threads a um processo.
- **Interação:** com 4 processos, passar de 1 para 4 threads **piora** o laço (ganho 0,70×). A diferença de diferenças P1→P4 com T1→T4 teve mediana +4,70 s (positivas em 100/100): o benefício de mais threads no processo único não se transferiu para a topologia com quatro processos.
- A AP ficou estável dentro de cada topologia (≈0,2519). Diferenças mínimas entre 1/2/4 processos vêm da aritmética paralela, não de lotes diferentes.

**Conclusão:** para esta GRU em CPU, escalar processos com uma thread cada foi a melhor organização. Mais threads por processo ajudaram só no caso de um processo; com 4 processos, aumentaram contenção. A proposta de GPU usa a mesma lógica de trabalho fixo, sem extrapolar estes segundos.

**Proposta para NVIDIA e vários nós (não medida):** [documentacao/GPU.md](../estudo/04_escala/GPU.md). Um processo por GPU, NCCL, lote global 128 e lotes locais 128/64/32. Eficiência `E(p) = S(p) / p`, com `S(p) = T(1) / T(p)` medido no processo mais lento depois da sincronização CUDA. Em vários nós, rank global, cache local e checkpoint comum; a retomada exige a mesma topologia. Os segundos de CPU não estimam o tempo em GPU.

<a id="etapa-9"></a>

### Etapa 9 — LightGBM como alternativa à GRU · concluída em 17/12/2026

**Pergunta:** agregações point-in-time do histórico ordenam o risco melhor do que a sequência truncada da GRU? Comparamos soluções completas, não só algoritmos: o tabular vê merchants, MCC e janelas além dos 64 eventos da GRU.

#### O que construímos

- **231 atributos** por entidade e corte: 12 da Dock + janelas de 5, 10, 20, 30, 50 e 60 dias com min/percentis 1–99/max/soma/média/desvio do valor, contagens, velocidade, gaps, canal, diversidade e concentração de merchant/MCC, merchants novos, confirmações e razões frente à janela anterior. [Dicionário](../estudo/05_challenger/challenger/ATRIBUTOS.md).
- **Optuna:** 40 tentativas, AP no corte 120 treinando só no 60 (rótulo maduro em 111). Parâmetros congelados antes do teste. Melhor tentativa: nº 13, AP de validação 0,2298.
- **Boruta:** 35 atributos confirmados no protocolo oficial; 20 na simulação operacional do dia 150.
- **SHAP:** TreeSHAP (`pred_contrib`) no teste oficial, com verificação de que base + contribuições = log-odds.

#### Resultados oficiais (treino 60/90/120 → teste 150/180)

| Modelo | Atributos | AP conjunta | AP 150 | AP 180 |
|--|--:|--:|--:|--:|
| GRU R4 (semente 11) | sequência | 0,2519 | 0,2765 | 0,2420 |
| LightGBM · 12 da Dock | 12 | 0,2751 | 0,2702 | 0,2840 |
| LightGBM · completo | 231 | **0,2893** | **0,2970** | 0,2892 |
| LightGBM · Boruta | 35 | 0,2715 | 0,2528 | **0,2962** |

No top 5% das entidades (100 casos/dia), o completo acertou 40 positivos no dia 150 (precisão 0,40; recall 0,22) frente a 36 da GRU.

**SHAP (média absoluta no teste):** no completo, lideram `lv_med_tot`, `n_tot`, `v_p50_20`, `n_60` e `gap_med_30`. No Boruta, `n_tot`, `v_p50_20`, `gap_med_50`, `lv_med_tot` e `gap_med_60`. Volume, valor típico e ritmo entre compras dominam; SHAP não prova causalidade.

#### Simulação operacional no dia 150 (só 60/90)

Sem usar rótulos do corte 120: Dock-12 chegou a AP **0,2921**; o completo caiu para **0,2642** e o Boruta para **0,2167**. Ou seja, o ganho do conjunto enriquecido no protocolo retrospectivo **não se manteve** quando removemos o treino ainda imaturo. A GRU T150 ficou em 0,2750.

**Conclusão:** o tabular enriquecido venceu a GRU no teste oficial retrospectivo, mas a vantagem depende do protocolo temporal. Preferir o completo quando 60/90/120 estão elegíveis; no dia 150 operacional, as 12 variáveis da Dock foram mais estáveis. Rastreabilidade: [challenger/](../estudo/05_challenger/challenger/) · [entrega/challenger/](../estudo/05_challenger/resultados/).

## 4. Diferenciais ligados à vaga

Fazer somente depois de garantir código executável, referência, comparação e tempo para comunicar.

1. **Incerteza:** no mesmo corte, comparar duas versões com as mesmas entidades. Reamostrar entidades com reposição, aplicar cada sorteio aos dois modelos e calcular a diferença de AP. Usar, por exemplo, 2.000 reamostragens e percentis 2,5 e 97,5. Se combinar cortes, manter todas as observações de cada entidade juntas. Registrar sorteios sem positivos. Isso mede variação entre entidades, não incerteza sobre novos períodos ou seeds de treino.
2. **Referência tabular:** incorporada à etapa 9. Não usar o teste para escolher hiperparâmetros nem para selecionar variáveis.
3. **Estabilidade:** confrontar prevalência e AP em 150 e 180. Verificar se há entidades realmente novas antes de propor uma análise desse grupo. Dois cortes não bastam para concluir robustez temporal.

## 5. Roteiro de trabalho e entrega

Estimativa de esforço humano para planejamento, sem contar espera de processamento. Reavaliar após a primeira execução.

- **Bloco A · 2–3 h:** ambiente, original, auditoria temporal e desenho das medições (0–3).
- **Bloco B · 3–5 h:** amostragem, leitura, testes de equivalência e recuperação (4–6).
- **Bloco C · 2–3 h:** comparações, escala, revisão das métricas e decisão (7–8).
- **Bloco D · 2–3 h:** reprodução limpa, relatório e ensaio. Reservar esse bloco antes dos diferenciais.

**Se o prazo apertar:** cortar primeiro LightGBM, bootstrap e varredura de workers. Preservar referência intacta, diagnóstico temporal, correção distribuída, comparação mensurável, discussão de recuperação e escala e os cinco entregáveis.

### Checklist final · revisão de 17/12/2026

- [x] **Código:** os 19 testes de contrato (`tests/`) passaram no ambiente do projeto. Os comandos de reprodução usam caminhos relativos à raiz. Não reinstalamos o ambiente do zero nesta revisão.
- [x] **README curto:** instalação, V1, treino rápido, complementos (400, 600, 900 e challenger), sementes, GPU e declaração de IA. [README.md](../README.md).
- [x] **Métricas:** `entrega/metricas.json` (V1), `ablacao/`, `treino_400/`, `escala_900/` e `challenger/`. Protocolos separados; os números do plano e do relatório foram lidos desses arquivos.
- [x] **Relatório de 5 páginas:** [entrega/relatorio.pdf](../entrega/relatorio.pdf), regenerado com a proposta de GPU.
- [ ] **Apresentação:** a versão em `entrega/` foi retirada porque não é a atual. A primeira versão está em [estudo/01_revisao/resultados/v1/apresentacao.pptx](../estudo/01_revisao/resultados/v1/apresentacao.pptx).
- [x] **Pacote:** [entrega/case-dock-completo.zip](entrega/case-dock-completo.zip), sem dados brutos nem checkpoints. Inclui código, testes, documentos e métricas.

## 6. O que estudar, em ordem

1. **Validação temporal:** explicar sem slides por que o treino de 120 é elegível em 180, mas não em 150. Revisar `comum.py` e `prep_pipeline.py`.
2. **PyTorch distribuído:** distinguir sincronização de gradientes e particionamento de amostras. Ler [DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) e [DistributedSampler](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler).
3. **Medição de desempenho:** praticar decomposição de latência, vazão, efeito de cache e sobreposição de comunicação com [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html).
4. **Reprodutibilidade:** revisar [aleatoriedade em PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) e [checkpoint para retomada](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). Saber explicar por que pesos não bastam.
5. **Estatística aplicada:** [Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), prevalência, comparação pareada e bootstrap por entidade. Distinguir variação de hardware, de treinamento e de população.
