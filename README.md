# Treino em escala e dados | Case 02

Previsão de fraude por entidade com GRU em CPU. Leia as pastas nesta ordem. O enunciado original está no fim desta página.

| Pasta | O que é |
|---|---|
| [case/](case/) | Código recebido da Dock, sem alteração |
| [estudo/01_revisao/](estudo/01_revisao/) | Revisão do pipeline e a bateria única da V1 |
| [estudo/02_preparo/](estudo/02_preparo/) | 600 execuções do preparo. Ganho mediano **15,09×** |
| [estudo/03_treino/](estudo/03_treino/) | 400 treinos. T1 → T4: **1,79×** no laço (IC 95%: 1,76–1,80) |
| [estudo/04_escala/](estudo/04_escala/) | 900 treinos. Melhor configuração **4×1**, **2,19×** contra 1×1. Proposta de GPU |
| [estudo/05_challenger/](estudo/05_challenger/) | GRU contra LightGBM em dois cenários de treino com o mesmo teste. Sem o corte 120, só o LightGBM de 12 atributos supera a GRU |
| [documentacao/](documentacao/) | Plano, roteiro da apresentação e geradores |
| [entrega/](entrega/) | Relatório (5 páginas) e apresentação, em PDF e PowerPoint |
**Comece aqui:** [plano](documentacao/PLANO_EXECUCAO.md) · [roteiro dos slides](documentacao/BASE_APRESENTACAO.md) · [método](documentacao/METODO.md).

Os números publicados estão em `estudo/*/resultados/`. A pasta `runs/` é local: dados gerados, checkpoints e logs não entram no repositório. Também ficam de fora ambientes virtuais, `node_modules`, arquivos zip, notas internas de sessão e os testes de contrato.

## Nomenclatura da apresentação

A apresentação usa nomes padronizados por etapa. Código, pastas de `runs/`, medições e protocolos mantêm os nomes originais, para preservar a reprodutibilidade.

| Etapa | Apresentação | Código e arquivos | O que é |
|---|---|---|---|
| Preparo | P0 | P0 | Preparo original, como recebido |
| Preparo | PA | PA | Transformações calculadas uma vez por transação |
| Preparo | PB | PB | Busca binária do fim do histórico no corte |
| Preparo | PC | PC | Tensor reservado na memória antes do laço |
| Preparo | PD | PD | Gravação em blocos |
| Preparo | P-todas | PALL | Revisão completa do preparo |
| Treino | T0 | R0 | Treino original, sem instrumentação |
| Treino | T1 | R1 | Controle instrumentado |
| Treino | T2 | R2 | Partição com `DistributedSampler` |
| Treino | T3 | R3 | Leitura dos blocos em memória |
| Treino | T4 | R4 | Checkpoint completo |
| Escala | p×t, de 1×1 a 4×4 | PpTt, de P1T1 a P4T4 | p processos com t threads cada |
| Modelo | M0 | GRU R4 | GRU, a referência |
| Modelo | M1 | `dock12` | LightGBM com as 12 variáveis de referência |
| Modelo | M2 | `completo` | LightGBM com 231 atributos |
| Modelo | M3 | `boruta` | LightGBM com os atributos confirmados pelo Boruta |

No preparo, PA a PD aplicam uma única mudança sobre P0 e não são cumulativas. No treino, cada versão acrescenta uma mudança à anterior.

## Reproduzir a referência e a revisão (V1)

Na raiz, com Python 3.12 e PyTorch com Gloo (validado em macOS ARM64):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r estudo/01_revisao/resultados/requirements.lock
chmod +x ativar.sh
./ativar.sh estudo/01_revisao/experimentos.py tudo --saida runs/minha_execucao
./ativar.sh estudo/01_revisao/publicar.py --base runs/minha_execucao --destino runs/minha_entrega
```

Use uma pasta **nova** por bateria. `tudo` executa `original`, `revisado`, `comparar` e
`repetir` em série. Cada etapa também aceita `--saida` com o mesmo diretório da bateria.
Para uma primeira conferência, basta rodar as duas primeiras, nessa ordem. Não execute duas
referências simultâneas: `treino.py` usa uma porta fixa.

Para treinar **só a versão revisada**, sem os controles nem os 10 mil arquivos individuais:

```bash
./ativar.sh case/gerar_dados.py --seed 0 --saida runs/rapido/dados
./ativar.sh -m revisao.preparo --dados runs/rapido/dados --saida runs/rapido/blocos
./ativar.sh -m revisao.treino --dados runs/rapido/blocos --saida runs/rapido/modelo --seed 11
```

`treino.json` contém tempos internos e AP; `previsoes.csv` guarda os scores e `ckpt.pt`
permite retomada. A bateria completa também registra tempo externo, CPU, RSS e logs.
O teste oficial de 150 é retrospectivo: o rótulo do corte 120 só amadurece em 171.
Use `--dia 150` no preparo em uma nova pasta para simular a operação nessa data.

## Ler os resultados sem executar de novo

| Pergunta | Arquivo | Número |
|---|---|---|
| Preparo, 100 razões pareadas | `estudo/02_preparo/resultados/resumo.json` | 15,09× (IC 95%: 14,75–15,30×) |
| Treino, 100 sementes | `estudo/03_treino/resultados/medicoes.csv` | R1 → R4: −44,27% no laço |
| Escala, 900 treinos | `estudo/04_escala/resultados/resumo.json` | P4T1, 2,19× contra P1T1 |
| LightGBM, dois cenários | `estudo/05_challenger/resultados_cenarios/ic.json` | sem o corte 120, M1 0,289 contra 0,253 da GRU (IC da diferença: 0,004 a 0,069) |
| Primeira bateria | `estudo/01_revisao/resultados/metricas.json` | Uma execução por configuração |

Semente dos dados: 0. Semente de ordem das baterias: 2026. Treino único da revisão e do challenger: 11. Treino pareado: sementes 1 a 100.

## Reproduzir os complementos

Rode antes a bateria da primeira versão: ela cria `runs/v1`, inclusive os blocos e a simulação do dia 150. Cada comando abaixo usa uma pasta de saída nova. Os tempos variam com a máquina; os arquivos da tabela acima são a referência publicada.

```bash
python -m pip install -r estudo/01_revisao/resultados/requirements.lock
python -m pip install -r estudo/05_challenger/challenger/requirements.txt
./ativar.sh estudo/03_treino/treino_400.py --base runs/v1 --saida runs/treino_replica
./ativar.sh -m ablacao.executar --saida runs/ablacao_replica
./ativar.sh -m escala.executar --base runs/v1 --saida runs/escala_replica
./ativar.sh -m escala.analisar --base runs/escala_replica
./ativar.sh -m challenger.executar --base runs/v1 --saida runs/challenger_replica
```

Sementes: dados 0; treino pareado de 1 a 100; ordem das baterias 2026; treino único do R4 e do challenger 11. Os resultados publicados ficam em `estudo/*/resultados/`. O pacote sem dados brutos nem checkpoints é `entrega/case-dock-completo.zip`.

**Ferramentas e autoria:** scripts originais fornecidos no case. Assistentes de IA (Grok Build,
no IDE, e Claude) usados para planejar, escrever e executar o código da revisão, testes, análise,
documentação e geradores de relatório e slides. Dados exclusivamente do gerador recebido.
Bibliotecas e comandos de geração dos materiais em [METODO.md](documentacao/METODO.md).

<details>
<summary>Enunciado original e critérios da banca</summary>

# Case tecnico 02 - Treino em escala e dados

## Contexto
Voce recebeu um pipeline para preparar sequencias de eventos e treinar um modelo de classificacao sobre dados sinteticos.

Em cada data de corte `c`, o objetivo e prever se a entidade tera alguma fraude nos 30 dias seguintes, no intervalo `(c, c + 30]`. Como a confirmacao pode atrasar ate 21 dias, o rotulo e considerado maduro em `c + 51`.

As features de cada amostra utilizam somente eventos e confirmacoes disponiveis ate seu proprio corte. Parametros globais de preprocessing, como a normalizacao, sao ajustados exclusivamente no periodo de treinamento. O split e temporal: cortes 60, 90 e 120 compoem treino; cortes 150 e 180 compoem teste.

## Objetivo do desafio
Diagnosticar o pipeline de treinamento fornecido e propor ou implementar melhorias considerando:

- eficiencia do carregamento e processamento dos dados;
- uso correto de treinamento distribuido;
- escalabilidade e medicao de desempenho;
- reprodutibilidade;
- checkpoint e recuperacao de falhas;
- validade da avaliacao.

Nao existe uma unica solucao correta. Avaliaremos principalmente a qualidade do diagnostico, as evidencias apresentadas e a justificativa das decisoes.

## Ambiente
- Python 3.10+
- numpy
- pandas
- scikit-learn
- torch
- lightgbm (opcional, para baseline tabular)

CPU e suficiente. GPU nao e obrigatoria.

## Execucao inicial
```bash
python gerar_dados.py --seed 0 --saida dados
python prep_pipeline.py --dados dados --saida shards
python treino.py --dados shards --nproc 2 --passos 300
```

## Sua tarefa
1. Execute a versao recebida e estabeleca um baseline.
2. Identifique e priorize os principais problemas ou gargalos.
3. Implemente as correcoes ou melhorias que considerar mais relevantes.
4. Compare a versao inicial e a revisada com evidencias quantitativas.
5. Explique como adaptaria a solucao para multiplas GPUs e, se aplicavel, multiplos nos.

Nao e necessario corrigir todas as oportunidades encontradas. Priorize e justifique.

## Medicoes esperadas
Inclua, quando aplicavel:

- tempo total e tempo por etapa;
- exemplos por segundo;
- tempo de carregamento dos dados;
- uso de CPU e memoria;
- custo de comunicacao ou sincronizacao;
- metrica preditiva no conjunto temporal de teste.

Se nao houver GPU disponivel, descreva quais medicoes adicionais faria em GPU e como avaliaria a eficiencia ao passar de uma para multiplas GPUs.

## Entregaveis
1. Codigo alterado e executavel.
2. README curto com instrucoes de reproducao.
3. Relatorio de ate 5 paginas com diagnostico, hipoteses, evidencias, resultados, trade-offs, limitacoes e proximos passos priorizados.
4. CSV ou JSON com as principais metricas das execucoes.
5. Apresentacao de ate 15 minutos para discussao tecnica.

## Regras
- Bibliotecas, documentacao, artigos e ferramentas de IA podem ser utilizados.
- Declare as ferramentas utilizadas e quais partes foram geradas ou adaptadas.
- Nao use dados externos para substituir o conjunto fornecido.
- Registre seeds, dependencias e comandos necessarios para reproducao.
- Nao e necessario maximizar a metrica preditiva. Uma melhoria de performance do sistema nao deve alterar silenciosamente a semantica do treinamento.

## Estrutura dos arquivos
- `gerar_dados.py`: gera o conjunto sintetico.
- `comum.py`: define cortes, horizonte e maturacao dos rotulos.
- `prep_pipeline.py`: cria sequencias point-in-time e o split temporal.
- `features_tabulares.py`: oferece features point-in-time para um baseline opcional.
- `treino.py`: implementacao inicial do treinamento distribuido em CPU.

</details>
