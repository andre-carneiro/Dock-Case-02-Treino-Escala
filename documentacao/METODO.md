# Guia para auditar e iterar a primeira versão

**Atualização:** [estado e próximos passos](RETOMADA.md) · [roteiro e anexos técnicos](BASE_APRESENTACAO.md). O comando `experimentos.py tudo` reproduz a V1, não as baterias posteriores.

- Os [400 treinos](PLANO_EXECUCAO.md#etapa-7) substituem os três pares exploratórios na comparação R1–R4: `python treino_400.py --base runs/v1 --saida runs/treino_replica`. A leitura R2 → R3 teve ganho mediano pareado de 1,775× em 100 sementes. Nenhum novo bootstrap de AP.
- O [fatorial de CPU](../estudo/04_escala/escala/README.md) (900 treinos) fixou a semente 11 e variou processos × threads. Melhor: **P4T1**. Resultados em `estudo/04_escala/resultados/`. A migração para GPU e vários nós está em [GPU.md](../estudo/04_escala/GPU.md) e não foi medida.
- O [challenger](../estudo/05_challenger/challenger/README.md) muda o modelo e os atributos (não mede ganho do pipeline). Resultados em `estudo/05_challenger/resultados/`. Relatório atual: `relatorio.py`, que segue a apresentação; os geradores antigos estão no histórico do git.

Para estudar o preparo em detalhe, consulte [Da transação à entrada da GRU](PREPARO.md). A nota acompanha a entidade 52, compara o código e a complexidade, sugere um slide e separa a V1 da ablação concluída.

**Complemento após a V1:** a [bateria de preparo](../estudo/02_preparo/ablacao/README.md) repetiu seis versões em 100 rodadas. O ganho mediano pareado foi de 15,09× (IC 95%: 14,75–15,30×). Os [resultados](../estudo/02_preparo/resultados/resumo.json) são independentes do fluxo `experimentos.py tudo` descrito abaixo. O bootstrap de tempos reamostra rodadas; o da AP reamostra entidades.

## Onde mexer

- **Raiz:** os cinco módulos Python recebidos e `requirements.txt` são a referência. O `README.md` conserva o enunciado. `experimentos.py` orquestra os processos; `publicar.py` agrega as métricas e faz o bootstrap.
- **`revisao/preparo.py`:** escolhe cortes, ajusta o normalizador e grava os blocos. `indice.csv` associa `i` à linha de `X.npy` e `lengths.npy`; `y` fica no índice. `preparo.json` registra cortes e parâmetros.
- **`revisao/dados.py`:** interface de leitura por lote e amostrador. `revisao/treino.py`: treino, avaliação e medição por processo. `revisao/checkpoint.py`: salvamento e retomada.
- **`tests/`:** contratos com dados mínimos. `revisao/validar.py`: comparação exata sobre os arquivos e modelos reais.
- **`runs/`:** saídas locais, não versionar. A rodada usada na entrega é `runs/v1`. Em cada subpasta, `execucao.log` contém a saída do subprocesso e `medicao.json` combina métricas internas e externas. Não é necessário enviar essa pasta.
- **`entrega/`:** arquivos compactos para discussão. Enviar também os fontes, testes e README para que a banca possa reproduzir a entrega.

## Como reproduzir por partes

Com o ambiente do README ativo, na raiz, escolha um nome novo e execute na ordem. As pastas de medição preexistentes provocam erro de propósito. Se uma tentativa falhar, preserve o log e prefira outra pasta, sem misturar dados ou versões. A bateria completa usa o mesmo conjunto sintético em todas as execuções.

```bash
python experimentos.py original --saida runs/rodada2
python experimentos.py revisado --saida runs/rodada2
python experimentos.py comparar --saida runs/rodada2
python experimentos.py repetir --saida runs/rodada2
python publicar.py --base runs/rodada2 --destino runs/entrega2
```

1. **original:** gera os eventos (seed 0), prepara os arquivos individuais e roda R0 sem alterar o código. `python -m treino` equivale à execução do script na raiz. Cada comando do JSON é relativo à sua subpasta de medição; o orquestrador configura o `PYTHONPATH`. A semente de treino de R0 é desconhecida: reproduzir o protocolo não garante o mesmo número.
2. **revisado:** prepara blocos oficiais e operacionais do dia 150. Confere todos os exemplos oficiais contra os arquivos originais antes de treinar R4, seed 11. Não compara a normalização do dia 150 com a oficial: elas devem ser diferentes.
3. **comparar:** executa R1, R2, R3, T150, DDP de um processo e a recuperação de checkpoint. Verifica o caminho dos índices, parâmetros, previsões e estado do Adam após a retomada.
4. **repetir:** executa os quatro controles com seeds 22 e 33, variando a ordem. Valida a igualdade R2/R3/R4 para cada seed. Não confundir essa variação com repetição cronometrada de uma única seed. R0, preparação, T150, escala e retomada foram projetados como verificações únicas.
5. **publicar:** exige as validações bem-sucedidas. Consolida estatísticas descritivas, ambiente, versões, evidências e amostragens pareadas no pacote final. Durante o desenvolvimento, `python experimentos.py consolidar --saida runs/rodada2` basta para atualizar o JSON parcial.

## O que muda entre os controles

Todos mantêm GRU de 64 unidades, cinco atributos, até 64 eventos, BCE com logits, Adam a 0,01, 300 atualizações e lote global nominal 128. O número real de exemplos é contabilizado, não estimado por multiplicação. Não há seleção de modelos pelo teste.

- **R0:** original, incluindo `DataLoader` com `shuffle=True`, sem instrumentação interna. Serve de referência externa, não de comparação causal.
- **R1:** controle instrumentado com duas permutações independentes do conjunto inteiro. Reconstrói a política de exposição do original, não a ordem aleatória de R0. Usa `DS` original, `default_collate` e iteração direta sobre `BatchSampler` para cronometrar a leitura.
- **R2:** particiona uma permutação global com `DistributedSampler` por rank e `set_epoch`. Não elimina o último lote parcial. Com tamanho ímpar, o sampler repete o mínimo necessário para igualar os ranks; `epoca_0` explicita a repetição. DDP sincroniza gradientes, não distribui índices.
- **R3:** troca a representação e a leitura de dados já preparados. Ordenação e busca binária ocorreram antes do treino e não entram em `treino_s`. Mapeamos os arquivos `.npy` e materializamos somente o split usado por processo. `index_select` busca um lote sem subprocessos de leitura. Isso troca I/O por RAM; para grandes volumes, usar blocos particionados com cache limitado.
- **R4:** adiciona checkpoint completo a R3, com o mesmo intervalo de 50 passos. R1–R3 gravam só pesos. O último passo também é salvo em treinos curtos. `percurso_sha256` encadeia os índices de cada lote, por rank, para detectar mudanças de ordem.

**Duas formas de resumir R2/R3:** a razão entre as medianas de `treino_s` é 14,12 / 6,88 ≈ 2,05× (V1). As razões dentro das sementes 11, 22 e 33 são 1,73×, 1,55× e 2,12×; sua mediana é 1,73×. Para apresentar a comparação pareada, exibir os três pares. Não inferir um IC de treino a partir das 100 rodadas de preparo.

No conjunto fornecido, as datas por entidade são contínuas. Se a fonte mudar para eventos empatados no tempo, definir e testar um desempate explícito antes de generalizar a equivalência observada.

## Como inspecionar a retomada

Exemplo independente usando os blocos já preparados em `runs/v1`:

```bash
python -m revisao.treino --dados runs/v1/blocos --saida runs/teste_150 --passos 150
python -m revisao.treino --dados runs/v1/blocos --saida runs/teste_300 \
  --retomar runs/teste_150/ckpt.pt --passos 300
python -m revisao.validar dados --base runs/v1
python -m revisao.validar treinos --base runs/v1
```

`--passos` é o **total alvo**, não o número de passos adicionais. Os dois últimos comandos auditam a bateria, não as pastas avulsas. Na execução direta, sempre escolha uma saída nova: o treino atualiza `ckpt.pt` nessa pasta. A recuperação lê apenas o checkpoint completo, confere hash dos blocos, índice, normalizador, seed, lote, threads e topologia. O estado inclui pesos, Adam, passo, percurso e geradores aleatórios por rank. A posição é `divmod(passo, lotes_por_epoca)`. Não há transformações estocásticas no carregamento. 

O processo 0 grava um temporário e substitui o último checkpoint atomicamente. Uma interrupção durante a escrita deve deixar o anterior disponível; a demonstração é uma parada controlada, não um teste de falha de disco ou de rede. A recuperação atual requer reiniciar o grupo inteiro e preservar a topologia. Não é elástica.

## Como interpretar o JSON

- `tempo_s` mede o subprocesso inteiro, incluindo importações, criação e encerramento de workers, avaliação e gravações. O total do pipeline soma geração, preparo e comando de treino. A geração é compartilhada. Validações, análises extras e montagem dos documentos não entram no total.
- `treino_s` é o máximo dos tempos dos ranks após a barreira de início e antes da barreira final. Inclui leitura e checkpoints. `exemplos_s` divide exemplos globais por esse tempo. Na retomada conta só o trecho executado. `ranks` separa carga inicial, leitura por lote, forward, backward com DDP, Adam, checkpoint e sincronização final. A avaliação serial inclui a importação da métrica.
- `backward_ddp_s` inclui cálculo e comunicação sobreposta. `barreira_final_s` mede apenas a espera final anterior à avaliação; não estima o all-reduce. A instrumentação não separa a comunicação da computação. Tempos p50/p95 de leitura em milissegundos, demais tempos em segundos.
- `cpu_media_pct` estima a CPU da árvore de processos, com 100% por núcleo; `rss_pico_mib` é o maior somatório observado de RSS. A amostragem a cada ~100 ms pode perder picos ou o fim de processos curtos e contar páginas compartilhadas mais de uma vez. `threads_por_processo` registra o limite configurado, não uma contagem de threads auxiliares.
- `resumo` contém medianas e extremos por versão. R0 e R4 da seed 11 ancoram os tempos de ponta a ponta. Comparar R2 com R3 para isolar a leitura em blocos. A comparação de escala usa DDP em ambos os lados e orçamento de duas threads de cálculo: 1 × lote 128 versus 2 × 64. Os tempos variam com cache, carga de fundo e temperatura; não houve limpeza do cache do sistema.
- `ap` usa `average_precision_score` nos logits, não área trapezoidal. A AP oficial conjunta reordena os dois cortes juntos. `cortes` informa prevalência e positivos. T150 usa só 60/90 no treino e estatísticas até 90; no dia 180 o próprio R4 já usa só rótulos maduros. Não misturar T150 com o benchmark de velocidade.
- `bootstrap` compara R4 e R1 da seed 11 na mesma população oficial, com 2.000 reamostragens e seed 2026. Cada entidade recebe um peso de multiplicidade comum aos dois cortes e modelos. O intervalo percentil é condicional aos modelos e às datas observados. Incluir zero não é demonstrar equivalência. A igualdade numérica da troca de armazenamento é verificada separadamente.

## Documentos da defesa

O relatório atual é produzido por `python documentacao/relatorio.py`, a partir dos resultados publicados em `estudo/*/resultados` por `consolidar_cenarios.py`. Manter os arquivos originais em `estudo/01_revisao/resultados/v1/`.

### Geradores históricos da V1

**Atenção:** os comandos históricos abaixo gravam nos mesmos caminhos dos documentos atuais. Usar somente em cópia separada do projeto.

Os artefatos usam `entrega/metricas.json` como entrada. Para atualizar a versão publicada, indique `--destino entrega` em `publicar.py` após revisar a rodada. Os textos interpretativos devem ser relidos se os resultados mudarem.

```bash
python -m pip install -r documentacao/requirements.txt
# geradores da V1 (relatorio.py e apresentacao.cjs antigos): recuperar do histórico do git
npm ci --prefix documentacao
node documentacao/apresentacao.cjs
```

ReportLab gera o PDF; PptxGenJS e JSZip geram o PowerPoint. Esses pacotes são dispensáveis para o treino. As ferramentas de IA ajudaram no planejamento, código, testes, análise e redação dos arquivos novos; os números são lidos das execuções locais, não simulados pela IA. O ambiente da rodada é registrado antes da instalação de dependências de documentação.
