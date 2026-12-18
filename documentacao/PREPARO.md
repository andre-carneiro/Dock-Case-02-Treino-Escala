# Da transação à entrada da GRU

**Case 02 · Preparo dos dados na V1**  
[Enunciado](../README.md) · [Método geral](METODO.md) · [Original](../case/prep_pipeline.py) · [Revisão](../estudo/01_revisao/revisao/preparo.py) · [Métricas](../estudo/01_revisao/resultados/metricas.json)

**Para a nova defesa:** o [documento-base](BASE_APRESENTACAO.md) conecta a entidade 52 ao treino da GRU. Esta nota cobre a preparação sequencial. O [challenger tabular](../estudo/05_challenger/challenger/README.md) usa os mesmos pares e alvos, mas agrega janelas de tempo em vez de limitar cada histórico a 64 eventos. O custo desses atributos não integra as 600 medições.

Mudamos a forma de localizar, transformar e gravar o histórico de cada cliente. A Dock já fornecia o gerador, as cinco variáveis, o alvo e o limite de 64 eventos. Na [bateria de 600 execuções](../estudo/02_preparo/ablacao/README.md), o ganho mediano do preparo foi de **15,09× (IC 95%: 14,75–15,30×)**. A comparação inicial da V1 havia registrado 13,85× em uma única rodada. A seção 5 explica a diferença.

## 1. Como fica a base depois do tratamento?

O [gerador](../case/gerar_dados.py), com semente **0**, produziu 252.831 eventos de 2.000 entidades em 240 dias. Uma linha de `eventos.csv` descreve uma transação. Uma linha de `rotulos_eventos.csv` registra se ela foi fraudulenta e, se foi, quando houve confirmação. Os dois arquivos são unidos por `entity_id` e `event_id`.

A unidade de previsão muda no preparo: **um cliente em um dia de corte**. Para cada cliente com histórico até `c`, [comum.amostras](../case/comum.py) pergunta se ocorreu ao menos uma fraude em `(c, c + 30]`. A data da ocorrência define o alvo `y`; a data de confirmação determina quando a fraude passa a ser informação histórica disponível.

Na V1, todos os clientes estavam ativos nos cinco cortes. São 6.000 amostras de treino (60, 90, 120) e 4.000 de teste (150, 180). O limite de 64 vale para os **eventos dentro de cada amostra**, não para o número de clientes, cortes ou dias.

### Entidade 52: dos CSVs ao tensor

Dois eventos consecutivos da V1, após juntar os arquivos. Os números estão arredondados para leitura; o preparo usa os valores originais.

```csv
entity_id,event_id,ts,valor,canal,mcc,merchant,is_fraud,ts_confirmacao
52,6433,149.579745,148.3642,1,18,1033,0,
52,6434,149.727390,68.4209,1,4,2850,1,163.580176
```

Estas são as cinco linhas da entidade no `blocos/indice.csv` oficial:

```csv
i,entity_id,corte,y,rotulo_disponivel_em,split
52,52,60,0,111,treino
2052,52,90,0,141,treino
4052,52,120,1,171,treino
6052,52,150,0,201,teste
8052,52,180,0,231,teste
```

`i` é o índice global, começando em zero. No corte 150, `X[6052]` guarda a sequência, `lengths[6052]` informa quantos eventos são reais e a linha `i=6052` fornece `y=0`. Os identificadores não entram na rede.

O cliente teve 122 transações em 240 dias. Nos cortes 60, 90, 120, 150 e 180, havia respectivamente **25, 48, 71, 83 e 102** eventos acumulados. A GRU recebe **25, 48, 64, 64 e 64** eventos válidos:

- **Dia 60:** 25 eventos, depois 39 linhas de zeros. O comprimento permite à GRU ignorar o preenchimento.
- **Dia 150:** dos 83 eventos, descartamos os 19 mais antigos. Restam os eventos 6371 a 6434 em ordem cronológica. O primeiro intervalo é zero, pois o evento anterior ficou fora da janela.

### As cinco colunas de `X`, na ordem do código

1. **Valor:** `(log(max(valor, 1e-8)) - média) / desvio`. O ajuste oficial usa o log do valor dos eventos até o dia 120, uma vez por evento. Média ≈ 3,674260 e desvio amostral ≈ 0,841914. Se o desvio for inválido ou não positivo, usa-se 1.
2. **Canal:** indicador 0 ou 1. O gerador não dá nomes comerciais aos canais.
3. **Categoria:** `mcc / 60`. Preservamos essa codificação da Dock; a distância numérica não implica semelhança entre categorias.
4. **Intervalo:** `log1p(ts_atual - ts_anterior)`, com os tempos em dias e zero para o primeiro evento visível.
5. **Fraude conhecida:** 1 apenas se houve fraude **e** a confirmação chegou até `c`. Zero inclui eventos legítimos e fraudes ainda não confirmadas.

`merchant`, perfil latente do simulador e alvo futuro não são entradas da GRU. Horário e confirmação servem para construir as variáveis, não entram como colunas adicionais.

Para o mesmo evento **6434**, o tensor oficial contém estas duas linhas, com posições a partir de zero:

```text
                         valor z   canal   mcc/60   log1p(Δt)   conhecida
X[6052, 63, :]  dia 150   0.65496    1     0.06667    0.13771       0
X[8052, 44, :]  dia 180   0.65496    1     0.06667    0.13771       1
```

Por que a mesma transação tem três papéis diferentes?

- **Corte 120:** ela ainda não ocorreu. Não entra em `X`, mas torna `y=1`, pois `120 < 149,73 ≤ 150`.
- **Corte 150:** a compra já ocorreu, mas a confirmação só vem no dia 163,58. A quinta coluna vale 0. O alvo agora olha para `(150, 180]`, sem fraude para essa entidade, portanto `y=0`.
- **Corte 180:** a confirmação já chegou. A quinta coluna vale 1; o alvo continua sendo sobre o futuro, não sobre essa compra.

O protocolo oficial é retrospectivo. No dia 150, o rótulo completo do corte 120 ainda não está garantido: `120 + 30 + 21 = 171`. Para simular uma decisão real, `--dia 150` usa treino em 60/90, normalização até 90 e teste em 150. Esse preparo gera **outra base** e fica fora da comparação de velocidade. Os vetores acima usam o normalizador oficial.

## 2. O que mudou no código?

### Calcular uma vez o que não depende da janela

O [original](../case/prep_pipeline.py) já calcula média e desvio uma vez e ordena o histórico de cada entidade. Entretanto, recalcula o log padronizado, extrai o canal e divide o MCC dentro de cada janela. O mesmo evento pode aparecer em vários cortes.

Na [revisão](../estudo/01_revisao/revisao/preparo.py), aplicamos o normalizador ajustado no treino sem reajustá-lo e calculamos os atributos reutilizáveis antes do laço:

```python
ev["lv"] = (lv - media) / desvio
ev = ev.sort_values(["entity_id", "ts"])
ts = ev.ts.to_numpy()
atributos = np.column_stack((ev.lv, ev.canal, ev.mcc / 60)).astype(np.float32)
confirmacao = np.where(ev.is_fraud == 1, ev.ts_confirmacao, np.inf)
```

Para eventos legítimos, `+∞` nunca será menor ou igual a um corte finito. Para fraudes, guardamos a data de confirmação. **Não** guardamos uma classificação definitiva de “fraude conhecida”: o exemplo 6434 mostra por que a comparação precisa ocorrer a cada corte.

### Localizar o fim do histórico sem filtrar a entidade inteira

Antes, para cada par:

```python
g = por_entidade[row.entity_id]
g = g.loc[g.ts <= row.corte].tail(L).copy()
```

O filtro percorre o histórico da entidade, materializa as linhas elegíveis e só então retém as últimas 64. A revisão organiza cada entidade em um trecho contíguo do vetor ordenado de tempos e registra seus limites uma vez. No laço, `itertuples` substitui `iterrows`, e a seleção fica assim:

```python
primeiro, ultimo = limites[linha.entity_id]
fim = primeiro + ts[primeiro:ultimo].searchsorted(c, side="right")
ini = max(primeiro, fim - L)
n = fim - ini
```

`side="right"` inclui eventos exatamente em `c`. `fim` aponta para a primeira posição fora da janela. `max` impede que uma entidade com poucos eventos receba dados da anterior. Para a entidade 52 no dia 150, em posições locais, `fim=83`, `ini=19`: o intervalo `[19:83]` tem 64 eventos.

### Preencher o tensor em memória

O original cria uma matriz `64 × 5` e uma máscara de 64 posições por amostra. Na revisão, reservamos a saída completa antes do laço:

```python
x = np.zeros((len(indice), L, 5), dtype=np.float32)
lengths = np.empty(len(indice), dtype=np.int64)
```

Dentro do laço, escrevemos só nas posições válidas:

```python
lengths[i] = n
x[i, :n, :3] = atributos[ini:fim]
x[i, 1:n, 3] = np.log1p(np.diff(ts[ini:fim]))
x[i, :n, 4] = confirmacao[ini:fim] <= c
```

O intervalo começa na posição 1: a posição 0 permanece zero. As linhas após `n` também permanecem zeradas. A máscara pode ser reconstruída por `np.arange(64) < lengths[i]`. Não se deve inferir o comprimento contando zeros, pois zero também é um valor válido de uma variável.

### Gravar em blocos e ler por lote

O original grava `s0.npz` até `s9999.npz`, cada um com `X`, `mask`, `length` e `y`, mais índice e metadados. A revisão grava quatro arquivos:

- `X.npy`: tensor `float32` com forma `(10000, 64, 5)`.
- `lengths.npy`: vetor `int64` com 10.000 comprimentos.
- `indice.csv`: chaves, rótulo, maturação e divisão treino/teste.
- `preparo.json`: cortes e parâmetros da normalização.

Passamos de **10.002 para 4 arquivos**. Isso reduz aberturas e fechamentos sem reduzir o número de valores do tensor. Na etapa seguinte, [revisao/dados.py](../estudo/01_revisao/revisao/dados.py) mapeia os `.npy`, materializa uma cópia do conjunto de treino ou teste por processo e usa `index_select` para formar lotes. Essa leitura durante o treinamento não entra no tempo de preparo.

## 3. Quanto trabalho e memória isso custa?

Considere `N` eventos brutos, `n_e` eventos da entidade `e`, `M` pares entidade-corte, `L=64` posições, `F=5` colunas e `k ≤ L` eventos retidos por par.

**Por amostra, com os tempos já ordenados:** a máscara booleana original examina `n_e` tempos, custo `O(n_e)`. A busca binária usa `O(log(n_e + 1))` comparações. Copiar e transformar os eventos selecionados ainda custa `O(k × F)`. Inicializar e gravar uma saída densa requer considerar também as posições de preenchimento.

**No conjunto:** o custo de localizar janelas passa de `O(Σ n_e)` para `O(Σ log(n_e + 1))`, somando sobre os `M` pares. Isso não transforma todo o preparo em um algoritmo logarítmico:

- A construção de alvos em `comum.py` ainda percorre os eventos por corte. Ambos os caminhos leem os CSVs, juntam as tabelas e ordenam o índice.
- Em um modelo de ordenação por comparações, ordenar os históricos por entidade custa `O(Σ_e n_e log n_e)` no original; uma ordenação global por entidade e tempo tem limite usual `O(N log N)` na revisão. A biblioteca pode explorar as chaves e a ordem dos dados.
- O pré-cálculo vetorizado percorre os `N` eventos, inclusive alguns que nunca entrarão em uma janela. O tensor denso ocupa `O(M × L × F)` nas duas representações. Reduzir os arquivos de `O(M)` para um número fixo não torna a escrita dos dados `O(1)`.

**Memória:** a matriz de saída da V1 ocupa `10.000 × 64 × 5 × 4 = 12.800.000 bytes` (12,8 MB, cerca de 12,21 MiB), e os comprimentos ocupam 80.000 bytes. Esses valores não são o pico de RAM do processo. O original pode liberar cada matriz após gravá-la; a revisão mantém a saída completa junto com tabelas e vetores auxiliares. Com dez milhões de amostras, só `X` exigiria 12,8 GB. Nesse cenário, escreveríamos blocos menores com o mesmo índice lógico e limitaríamos a memória usada na leitura.

## 4. Como conferir a V1

Na raiz, com o ambiente do [README](../README.md) ativo e a rodada `runs/v1` disponível:

```bash
python -m unittest discover -s tests -v
python -m revisao.validar dados --base runs/v1
```

[Os testes](../tests/test_pipeline.py) cobrem limites temporais, confirmação, truncamento e preenchimento, entre outros contratos. [A validação de integração](../estudo/01_revisao/revisao/validar.py) compara o índice, cada tensor, o comprimento, o alvo e a máscara reconstruída contra os `.npz`. Resultado da V1: **10.000 amostras idênticas**. Para eventos com horários empatados, seria necessário definir e testar um desempate antes de generalizar esse resultado.

Para inspecionar o exemplo sem regenerar os arquivos, execute na raiz:

```python
from pathlib import Path
import numpy as np
import pandas as pd

base = Path("runs/v1/blocos")
ix = pd.read_csv(base / "indice.csv")
x = np.load(base / "X.npy", mmap_mode="r")
lengths = np.load(base / "lengths.npy")
cliente = ix.loc[ix.entity_id == 52]
print(cliente.assign(length=lengths[cliente.i.to_numpy()]))
print(x[6052, 63], x[8052, 44])  # Evento 6434 na V1, seed 0
```

**O que foi cronometrado:** [experimentos.py](../estudo/01_revisao/experimentos.py) mede o tempo de parede do subprocesso inteiro, incluindo inicialização, importações, leitura, transformação, gravação e encerramento. Em `entrega/metricas.json`, use `execucoes.preparo_original.tempo_s` e `execucoes.preparo.tempo_s`. A razão com os tempos sem arredondamento é `11,600907… / 0,837840… = 13,8462…`. Geração, validação e treino ficam fora. Os 3,30× de ponta a ponta e a comparação R2/R3 do treino respondem a perguntas diferentes.

Não há intervalo de confiança do preparo na rodada inicial. As três sementes de treino não repetiram o preparo; o bootstrap de entidades mede incerteza da diferença de AP, não de segundos.

## 5. Resultado da ablação: 100 rodadas, 600 medições

[Protocolo e reprodução](../estudo/02_preparo/ablacao/README.md) · [CSV individual](../estudo/02_preparo/resultados/medicoes.csv) · [Resumo e diagnósticos](../estudo/02_preparo/resultados/resumo.json) · [Ordem e ambiente](../estudo/02_preparo/resultados/protocolo.json)

**A revisão completa foi mais rápida em 100 de 100 rodadas.** Os tempos medianos foram 11,657 s no original (P0) e 0,775 s na revisão (PALL). A redução mediana pareada foi de 93,37%. São tempos do preparo oficial, não do treino nem do pipeline completo.

Reutilizamos os CSVs da V1 (semente 0). Após um piloto por versão, fora das estatísticas, executamos seis preparos por rodada em ordem sorteada e balanceada (semente 2026). Cada versão ocupou cada posição 16 ou 17 vezes; P0 precedeu cada concorrente 50 vezes. No piloto, as seis versões coincidiram com as 10.000 amostras oficiais. Nas medições, as 600 assinaturas de saída corresponderam às de seus respectivos pilotos. A verificação e a remoção dos arquivos temporários ficaram fora do cronômetro.

### Quanto cada mudança ajudou sozinha?

Cada controle abaixo parte do original. Os tempos são medianas de 100 execuções. As razões e os ICs são calculados dentro de rodadas pareadas, sempre em relação a P0. Os quatro contrastes individuais são exploratórios.

- **PD · gravação em blocos:** 7,851 s; **1,489×** (IC 95%: 1,480–1,499×). Maior ganho isolado: 32,85% menos tempo. O controle escreve linha a linha em arquivos mapeados, mantendo o cálculo original das sequências.
- **PA · pré-cálculo vetorizado:** 9,807 s; **1,188×** (1,181–1,201×). Redução de 15,79% ao evitar transformações repetidas em janelas sobrepostas.
- **PB · busca binária:** 10,042 s; **1,162×** (1,153–1,169×). Redução de 13,98%, mesmo conservando os grupos Pandas e os arquivos individuais.
- **PC · pré-alocação:** 11,651 s; **1,004×** (0,998–1,012×). Venceu 55 vezes e o intervalo inclui 1. A redução observada de 0,39% é inconclusiva. O pico mediano de RSS foi de 174,7 MiB, contra 163,7 MiB de P0. Não recomendamos pré-alocar apenas para acelerar a gravação de arquivos individuais.

**Por que o ganho conjunto é muito maior?** PALL também evita criar pequenos DataFrames a cada janela, usa fatias de arrays contíguos, itera com `itertuples` e grava a matriz de uma vez. Nenhum controle isolado reproduz todo esse caminho. O ensaio não separa esses efeitos das possíveis interações. Não somamos percentuais nem atribuímos o ganho restante a uma única mudança.

### Como interpretar os intervalos

Em cada rodada, calculamos `S = tempo(P0) / tempo(variante)`. Na primeira, por exemplo, `11,378604 / 0,741151 ≈ 15,35×` para PALL. Ordenando as 100 razões e tirando a média da 50ª e da 51ª, obtemos **15,09×**. Dividir os dois tempos medianos é outra operação: ela ignora os pares originais. Para a redução de tempo, calculamos `100 × (1 − 1/S)` em cada rodada e depois a mediana, **93,37%**.

O [bootstrap](../estudo/02_preparo/ablacao/analisar.py) estima a incerteza dessa mediana sem repetir o preparo. Cada sorteio mantém juntas as seis medições da mesma rodada. Para preservar parte da dependência temporal, sorteamos com reposição 17 inícios de blocos de seis rodadas consecutivas, com retorno circular (por exemplo, 98, 99, 100, 1, 2, 3). Concatenamos os blocos, mantemos as primeiras 100 rodadas e recalculamos a mediana. Repetimos 10.000 vezes com semente 42. Os percentis 2,5 e 97,5 das **10.000 medianas** dão o IC de 95%: **14,75–15,30×**. Não são os percentis das 100 razões brutas.

Para PALL, a autocorrelação de primeira ordem dos ganhos foi 0,24. Com blocos de 12, o IC foi 14,75–15,33×; com rodadas independentes, 14,97–15,26×. A mediana foi 15,03× quando P0 veio antes e 15,13× quando veio depois. Em quatro períodos sucessivos de 25 rodadas, foi 15,16×, 14,69×, 15,52× e 14,97×.

Os **13,85× da V1** são uma razão individual, não uma estimativa da mediana de 100 rodadas. Uma observação isolada pode cair fora do intervalo de confiança da mediana. O intervalo não prevê a próxima execução. As conclusões se restringem à máquina, ao volume e aos dados medidos, com cache não esvaziado.

### Próximo passo proposto — delineamento fatorial, não executado

**A pré-alocação ajuda mais quando a escrita é em blocos?** PC mede a pré-alocação mantendo arquivos individuais. Seu resultado inconclusivo não responde à mesma pergunta com outro formato de saída. PALL também altera a estrutura dos dados e a iteração, portanto o ganho conjunto não demonstra, sozinho, uma interação.

Para investigar, propomos um fatorial completo `2⁴`: ativar ou desativar pré-cálculo (A), busca binária (B), pré-alocação (C) e escrita em blocos (D), formando 16 combinações. Usar uma implementação comum, com a mesma lógica auxiliar e saídas equivalentes; manter P0 e PALL como referências externas caso não coincidam com os extremos controlados. Usar os mesmos dados, sortear a ordem das combinações dentro de cada rodada e tratar a rodada como bloco experimental.

Analisar o logaritmo do tempo para comparar efeitos proporcionais. Para C × D, comparar a aceleração de ligar C com D ativo à de ligar C com D inativo, mantendo A e B fixos. Uma razão entre essas acelerações igual a 1 representa ausência de interação nessa escala. Estimar a incerteza dos contrastes e examinar se mudam com A e B. Esta é uma hipótese para trabalho futuro, não uma conclusão das 600 medições.

## 6. Material para a banca

### Texto para o relatório

> Preservamos as cinco variáveis e a janela de 64 eventos da GRU. A busca do corte em tempos ordenados passou de linear a logarítmica no histórico do cliente; a cópia e a gravação continuam proporcionais ao volume de saída. Em 100 rodadas com seis versões sobre os mesmos dados, o preparo passou de 11,657 s para 0,775 s em tempo mediano. A aceleração mediana pareada foi de 15,09× (IC 95%: 14,75–15,30×; bootstrap em blocos). A gravação em blocos teve o maior ganho isolado (1,49×). Pré-alocar sem alterar a escrita não mostrou ganho conclusivo. As seis versões preservaram as 10.000 amostras oficiais.

### Slide sugerido: “Como 83 transações viram uma amostra”

**Na tela:** entidade 52, dia 150 → 83 eventos disponíveis → últimos 64 × 5 atributos → `y=0`. Destacar o evento 6434: compra no dia 149,73, confirmação no dia 163,58. Exibir a quinta coluna nos cortes 150 e 180: **0 → 1**.

**Fala, cerca de 45 segundos:** “Esta compra já existia no dia 150, mas a fraude ainda não tinha sido confirmada. Por isso posso calcular o valor padronizado uma vez, mas preciso reavaliar a confirmação em cada corte. Localizo os últimos 64 eventos por busca binária e gravo as sequências em blocos. Verificamos as 10.000 amostras contra o original. Em 100 rodadas, o preparo completo foi cerca de 15 vezes mais rápido. O maior ganho isolado veio da gravação em blocos. Já reservar a memória antes, mantendo os arquivos individuais, não mostrou vantagem clara.”
