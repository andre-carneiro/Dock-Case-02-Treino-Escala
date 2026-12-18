# Escala do R4 em CPU e proposta para GPU

**Pergunta:** distribuir os mesmos 128 exemplos por passo entre mais processos é melhor do que dar mais threads a cada processo? O fatorial não altera a GRU nem mede a preparação. O orçamento nominal de threads é o produto dos dois fatores; não é um terceiro fator independente.

## Protocolo

No Apple M2 Pro, 10 núcleos e 16 GiB, cruzamos 1, 2 e 4 processos com 1, 2 e 4 threads de cálculo por processo. `P4T1` significa quatro processos com uma thread cada. `P4T4` permite até 16 threads de cálculo, além das auxiliares. Não há afinidade a núcleos nem garantia de ocupação integral.

- R4, DDP/Gloo inclusive com um processo, semente 11, dados oficiais da V1 (semente 0), 300 passos, lote local 128, 64 ou 32, sem descartar o último lote parcial. O script reconstrói a permutação global e verifica os hashes por processo contra os 38.304 exemplos realmente consumidos. Aritmética paralela pode alterar escores mesmo com índices idênticos.
- 100 rodadas sequenciais com as nove configurações, incluindo a primeira. Semente de ordem 2026. Cinco ciclos de Williams de 18 ordens e cinco pares espelhados adicionais. Cada configuração precede qualquer outra em 50 rodadas e ocupa cada posição de 10 a 12 vezes. O balanceamento reduz, mas não remove, efeitos de temperatura, cache e carga concorrente. Houve atividade de documentação no computador durante a bateria.
- `treino_s` é o tempo do processo mais lento nos 300 passos. `tempo_s` inclui inicialização, avaliação e encerramento. A soma de memória residente amostrada a cada 100 ms pode contar páginas compartilhadas mais de uma vez. `max_backward_ddp_s` combina cálculo e comunicação sobreposta; não mede apenas a rede.
- Resumir por mediana. Comparar configurações na mesma rodada: ganho = tempo anterior / tempo novo e economia = tempo anterior − tempo novo. Para medir a interação em segundos, comparar o efeito de passar de uma para quatro threads com quatro processos contra o efeito da mesma troca com um processo. É uma diferença de diferenças por rodada. Repetições da mesma semente não representam novos clientes. Sem intervalos de confiança.

## Resultados publicados (17/12/2026)

Tempos medianos do laço (`treino_s`), 100 rodadas, R4, semente 11:

|  | 1 thread | 2 threads | 4 threads |
|--|--:|--:|--:|
| **1 processo** | 10,945 | 11,278 | 8,348 |
| **2 processos** | 6,488 | 7,533 | 7,524 |
| **4 processos** | **4,969** | 6,943 | 7,083 |

**P4T1** venceu o laço em 100/100 e o comando em 97/100. P1T1 → P4T1: **2,19×** no laço (−54,3%) e **1,46×** no comando. Com orçamento fixo de 2 threads, P1T2 → P2T1: −42,2% no laço. Com 4 processos, passar de 1 para 4 threads piorou o tempo (ganho 0,70×). RSS mediano de P4T1: 1.580 MiB. Artefatos: [resumo](../resultados/resumo.json) · [CSV](../resultados/medicoes.csv) · [barras](../resultados/medianas_laco.svg).

### Regressão linear ilustrativa

Sobre os 900 tempos do laço, com níveis 1, 2 e 4 codificados como −1, 0 e +1:

`tempo = 7,962 − 1,940·processos + 0,099·threads + 1,164·processos×threads`.

R² = 0,779. O intercepto é a média dos 900 laços. A interação muda o efeito de um degrau de threads de −1,065 s, com um processo, para +1,263 s, com quatro. P1T2 e P2T1 ficam a 1,59 s e 1,32 s da reta: a resposta às threads não é uma linha. Pesos, erros-padrão por rodada e médias ajustadas: [coeficientes.csv](../resultados/coeficientes.csv), [ajuste_por_celula.csv](../resultados/ajuste_por_celula.csv) e [regressao_linear.svg](../resultados/regressao_linear.svg).

## Reprodução

Na raiz, após gerar os blocos e o ambiente da V1, usando o ambiente do README:

```bash
python -m escala.executar --base runs/v1 --saida runs/escala_replica
python -m escala.analisar --base runs/escala_replica
```

Só use `--retomar` no primeiro comando se a bateria tiver parado. Não iniciar duas vezes. Conferir `status.json`, `protocolo.json`, `medicoes.csv` e `resumo.json`. As medições individuais e os checkpoints permanecem em `execucoes/`. Uma análise incompleta não produz resumo final.

## Migração proposta, não medida

O desenho operacional, as fórmulas e o que muda no código estão em [Como levar o R4 a várias GPUs e a vários nós](../GPU.md). Resumo:

1. **Uma máquina com GPUs NVIDIA:** iniciar com `torchrun`, um processo por GPU. Associar `LOCAL_RANK` ao dispositivo CUDA, usar `env://` e NCCL no lugar do `FileStore` local e Gloo. Mover modelo, lotes e alvos ao dispositivo; manter os comprimentos na CPU para `pack_padded_sequence`. Usar o rank global no amostrador e renovar `set_epoch`. Testar memória fixada e transferências assíncronas. O equipamento local não foi usado como benchmark CUDA.
2. **Escala forte:** comparar 1, 2 e 4 GPUs com lote global 128, lotes locais 128/64/32, mesmo número de atualizações e mesmos índices. Após aquecimento, sincronizar CUDA nas fronteiras, registrar tempo de parede do processo mais lento e eventos CUDA. Medir exemplos/s, utilização, VRAM, espera pelos dados, cópia CPU–GPU, tempo exposto de `all-reduce` com profiler, AP e custo por milhão de exemplos. Para dispositivos equivalentes: `S(p)=T(1)/T(p)` e `E(p)=S(p)/p`. Uma GRU pequena pode não compensar a comunicação.
3. **Escala fraca em teste separado:** manter lote local, aumentar lote global e medir vazão e tempo até qualidade-alvo em validação. Avaliar precisão mista separadamente. Não presumir o mesmo aprendizado ao mudar lote ou precisão.
4. **Múltiplos nós:** configurar rendezvous compartilhado, rede e ranks globais únicos. Particionar blocos com cache local, medir assimetria entre nós e banda. Gravar checkpoint atômico em armazenamento comum, incluir RNG CUDA por rank e estado de precisão mista. Testar falha e retomada primeiro na mesma topologia; trocar o número de processos exige reconstruir o percurso. Validar que não há duplicação de amostras na avaliação.
