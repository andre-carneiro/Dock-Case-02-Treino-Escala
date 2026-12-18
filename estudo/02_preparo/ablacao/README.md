# Ablação do preparo · 100 rodadas × 6 versões

O objetivo é medir a aceleração típica da revisão completa e verificar o que acontece ao aplicar **uma alteração por vez ao original**, sobre os mesmos CSVs. Esta bateria não gera novos clientes, não treina a GRU e não mede AP.

Não confundir o fatorial proposto para o preparo (ainda não executado) com o [fatorial de escala da GRU](../../04_escala/escala/README.md), que varia processos e threads. [Mapa das baterias](../../../documentacao/RETOMADA.md).

## Onde está cada coisa

- `ablacao/variantes.py`: controles isolados derivados de `prep_pipeline.py`.
- `ablacao/executar.py`: sorteio das ordens, piloto, cronômetro, validação e retomada.
- `ablacao/analisar.py`: controle de integridade, razões pareadas e intervalos de confiança.
- `tests/test_ablacao.py`: testes do balanceamento, dos pares e da análise.
- `runs/v1/dados/` e `runs/v1/blocos/`: entradas e referência oficial, somente leitura.
- `runs/ablacao_600/`: protocolo, `status.json`, `logs/piloto.json`, `logs/rodada_001.json` até `rodada_100.json` e `logs/processos.log`. `temporario/` mantém somente a saída em processamento durante a execução normal.
- `entrega/ablacao/`: publicação compacta. `medicoes.csv` registra cada execução; `protocolo.json` guarda ordens, sementes, ambiente e hashes; `resumo.json` contém estimativas e diagnósticos.

## Intervenções

- **P0:** `python -m prep_pipeline`. Programa original intacto.
- **PA:** calcula log padronizado, canal e MCC reescalado uma vez, antes de agrupar. Reutiliza as colunas da tabela em `float32`. Mantém filtragem, intervalo e confirmação por janela, alocação local e `.npz`.
- **PB:** conserva os grupos ordenados do original e usa `searchsorted(side="right")` e `iloc` em vez de máscara booleana. Mantém `iterrows`, transformação local e `.npz`.
- **PC:** reserva o conjunto de matrizes e máscaras em RAM e preenche uma fatia por amostra. Mantém os cálculos e a gravação de arquivos individuais.
- **PD:** mantém o cálculo e os buffers locais, mas grava cada linha em dois `.npy` mapeados em disco. Não pré-aloca o tensor inteiro no heap como PC. O SO pode manter páginas do mapeamento em memória. A máscara é recuperável pelo comprimento; `y` já está no índice.
- **PALL:** `python -m revisao.preparo`, versão final da V1, sem `--dia`. Usa os quatro princípios em conjunto e também muda a organização das tabelas, a iteração, verificações e a implementação da escrita. Não é uma simples soma dos controles.

Os quatro controles compartilham um módulo com desvios condicionais. O custo desses desvios e das diferenças de representação está incluído. Medimos **implementações**, não o custo abstrato de uma única instrução. Não somar percentuais, multiplicar as medianas ou atribuir a diferença restante a uma interação específica. O desenho não é fatorial completo.

## Protocolo

1. Reutilizar os dois CSVs da V1 (`seed=0`). Conferir hashes dos dados e do código ao iniciar e ao terminar. Registrar o protocolo antes da primeira medição.
2. Aquecer cada variante uma vez. Fora do cronômetro, verificar as 10.000 amostras contra os blocos oficiais, incluindo índice, normalização, sequências, tamanhos, alvos e máscaras explícitas quando presentes. A equivalência destes blocos com o original é verificada por `revisao.validar dados`. O piloto não integra as 600 observações.
3. Executar em série com uma thread configurada por biblioteca, em processos novos e pastas exclusivas. O plano usa semente 2026 e 16 ciclos completos de um quadrado de Williams de seis ordens mais quatro ordens em pares invertidos. Cada variante ocupa cada posição 16 ou 17 vezes. Em cada par, uma precede a outra exatamente 50 vezes.
4. Medir o subprocesso inteiro com `experimentos.executar`: inicialização, importações, leitura, transformação, escrita e encerramento. CPU e soma de RSS são amostradas a cada ~100 ms; podem perder picos. Não há limpeza do cache do SO nem sincronização forçada do disco. Fora do tempo medido, comparar o SHA-256 de nomes e conteúdos com o piloto da própria variante e remover sua saída temporária. Essa leitura pode aquecer o cache para a próxima execução.
5. Por rodada e variante, calcular `S = tempo(P0) / tempo(variante)`. Reportar a mediana das 100 razões, não a razão das medianas. A redução percentual é a mediana de `100 × (1 − 1/S)`. `S > 1` favorece a variante. O contraste principal é P0/PALL. Os quatro contrastes isolados são exploratórios, sem ajuste por multiplicidade.
6. IC percentil de 95% com 10.000 reamostragens, semente 42. Sortear inícios uniformes de blocos de seis rodadas consecutivas, com reposição e retorno circular ao início; concatenar e reter 100 rodadas. Seis corresponde ao ciclo do desenho. Preservar as seis medições de cada rodada no mesmo sorteio. Verificar sensibilidade a blocos de 1 e 12, autocorrelação de primeira ordem, ordem relativa ao original e quatro períodos de 25 rodadas. Os ICs estimam incerteza da mediana sob condições locais aproximadamente estáveis, não a faixa de tempos de uma execução futura.

## Como reproduzir

Ativar o ambiente conforme o [README](../../../README.md). O executor usa a base oficial em `runs/v1`. Somente se a base não existir, produzir os insumos na raiz:

```bash
python gerar_dados.py --seed 0 --saida runs/v1/dados
python -m revisao.preparo --dados runs/v1/dados --saida runs/v1/blocos
```

Escolher uma pasta **nova**. A primeira linha inicia a bateria completa; a segunda analisa somente após as 600 verificações:

```bash
python -m ablacao.executar --saida runs/replica
python -m ablacao.analisar --base runs/replica
```

No macOS, pode-se prefixar o primeiro comando com `caffeinate -i` para evitar repouso por inatividade durante a execução. Não iniciar duas baterias simultaneamente. Para retomar após uma interrupção, com o processo anterior encerrado e o mesmo ambiente, repetir o primeiro comando acrescentando `--retomar`: apenas rodadas completas são reaproveitadas. Uma rodada incompleta é refeita inteira. Conferir `logs/processos.log` para diagnosticar interrupções; `status.json` indica a última posição registrada, não garante que o processo esteja ativo.

Por padrão, a análise escreve em `resultados/` dentro da bateria. A publicação desta rodada usa `python -m ablacao.analisar --base runs/ablacao_600 --destino entrega/ablacao`. A análise não executa novos preparos.
