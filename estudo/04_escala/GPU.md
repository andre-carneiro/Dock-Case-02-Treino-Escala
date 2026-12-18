# Como levar o R4 a várias GPUs e a vários nós

**Status:** proposta de adaptação e de medição. Não há execução em GPU nem em mais de uma máquina. Os tempos de CPU não estimam o tempo em GPU.

A Dock pede explicar a adaptação e, na ausência de GPU, quais medições faríamos e como avaliaríamos a eficiência de uma para várias GPUs. O código atual já separa as duas peças que essa migração reutiliza: o DDP sincroniza gradientes e o `DistributedSampler` divide os exemplos.

## O que permanece

- GRU de 5 entradas e 64 unidades, BCE com logits, Adam a 0,01 e 300 atualizações.
- Blocos `X.npy`, `lengths.npy` e `indice.csv`. A leitura por `index_select` continua válida; o que muda é o dispositivo do tensor depois da leitura.
- Partição com a mesma semente global, `set_epoch` e último lote parcial. No R4, 1, 2 e 4 processos já produziram os mesmos 300 lotes globais de 128 exemplos.
- Checkpoint completo: modelo, Adam, passo, configuração, hash dos blocos e geradores por processo. A retomada exige a mesma topologia.
- Avaliação só no processo 0, sem embaralhar o teste e sem repetir exemplos entre processos.
- Protocolo temporal: treino oficial em 60/90/120; para decidir no dia 150, excluir o corte 120.

## O que muda em uma máquina com GPUs NVIDIA

Hoje, [revisao/treino.py](../01_revisao/revisao/treino.py) inicia os processos com `mp.spawn`, grupo Gloo e um `FileStore` local. O modelo fica na CPU. `Modelo.forward` já envia os comprimentos para a CPU porque `pack_padded_sequence` exige isso.

A adaptação proposta, ainda não implementada:

1. **Um processo por GPU**, iniciado por `torchrun --standalone --nproc_per_node=N`. O rank local escolhe `cuda:LOCAL_RANK`. O rank global entra no `DistributedSampler`.
2. **Backend NCCL** e rendezvous `env://`, no lugar de Gloo e do arquivo temporário. NCCL é o caminho de coletivas entre GPUs NVIDIA; Gloo permanece adequado à CPU.
3. **Dados.** Modelo, lote e alvo vão para a GPU. Os comprimentos permanecem na CPU na chamada de `pack_padded_sequence`. Testar `pin_memory` e cópia `non_blocking`, e sincronizar o fluxo CUDA antes de cronometrar.
4. **Threads.** Em GPU o paralelismo principal é entre processos, não entre threads de BLAS. Fixar uma thread de CPU por processo, como em P4T1, para não disputar núcleos na preparação do lote.
5. **Medição.** Chamar `torch.cuda.synchronize()` nas fronteiras. Registrar o tempo de parede do processo mais lento, exemplos por segundo, utilização, pico de VRAM, cópia CPU–GPU e o tempo de `all-reduce` exposto no profiler. O cronômetro atual `backward_ddp_s` mistura cálculo e comunicação; a barreira final não mede a coletiva.

Comando ilustrativo, depois dessa adaptação:

```bash
torchrun --standalone --nproc_per_node=4 -m revisao.treino \
  --dados runs/v1/blocos --versao R4 --seed 11 --passos 300 \
  --nproc 4 --threads 1 --lote 32
```

## Escala forte: o mesmo trabalho em mais GPUs

Este é o experimento que responde ao enunciado. Manter o lote global nominal em 128 e os mesmos índices conferidos na CPU.

| GPUs | Processo | Lote local | Lote global |
|--:|--|--:|--:|
| 1 | 1 | 128 | 128 |
| 2 | 2 | 64 | 128 |
| 4 | 4 | 32 | 128 |

Para dispositivos equivalentes, aceleração `S(p) = T(1) / T(p)` e eficiência `E(p) = S(p) / p`. `T` é o tempo de parede do processo mais lento, depois do aquecimento e da sincronização. `S(4) = 3,2` significa eficiência de 80%: o restante é comunicação, cópia, avaliação serial e espera pelo processo mais lento.

Critério antes de adotar `p` GPUs: `S(p)` estável em repetições pareadas, eficiência que compense o custo, VRAM dentro do dispositivo e AP conferida. Uma GRU deste tamanho pode ficar limitada pela comunicação. No fatorial de CPU, passar de uma para quatro threads em quatro processos piorou o laço; o análogo em GPU seria a coletiva custar mais do que o cálculo do lote local de 32. Por isso o primeiro teste é 1 contra 2, e 4 só entra se 2 ainda mostrar folga.

Precisão mista fica em um experimento separado: muda o aprendizado e não pode ser misturada com a contagem de GPUs.

## Escala fraca, só como teste adicional

Manter o lote local e deixar o lote global crescer com o número de GPUs. A pergunta deixa de ser “o mesmo treino termina antes?” e passa a ser “quanto volume extra cabe no mesmo tempo?”. Vazão e tempo até uma AP-alvo em validação são as métricas. Não comparar essa AP com a da escala forte.

## Vários nós

Faz sentido quando uma máquina não comporta os processos ou os dados. A unidade continua sendo o rank global: `rank = índice_do_nó × processos_no_nó + rank_local`.

- Rendezvous compartilhado (`MASTER_ADDR`, porta e número total de processos), interface de rede explícita e NCCL entre nós.
- Blocos copiados para disco local de cada nó, ou leitura com cache limitado. Evitar que todos os processos abram os mesmos arquivos remotos a cada lote. Foi esse padrão, em outra escala, que o preparo em arquivos individuais tornou caro.
- Checkpoint atômico em armazenamento visível por todos os nós. Incluir o estado CUDA de cada rank. A retomada atual exige o mesmo número de processos, o mesmo lote e a mesma semente; mudar a topologia exige um treino novo.
- Medir banda, assimetria entre nós e o tempo do processo mais lento. Um nó mais lento define o passo inteiro, porque o DDP espera a coletiva.
- A avaliação permanece no rank 0. Conferir que o teste não foi particionado por engano.

Não há suporte elástico: perder um processo interrompe o grupo, e a recuperação recomeça o grupo inteiro a partir do último checkpoint íntegro.

## O que registrar em cada execução

Versão do R4, semente 11, semente dos dados 0, número de GPUs e de nós, lote local e global, exemplos reais, tempo sincronizado do laço e do comando, exemplos/s, utilização, VRAM, tempo de cópia, tempo de coletiva, AP conjunta e AP por corte. Publicar `S(p)` e `E(p)` só para dispositivos iguais e trabalho global igual. Uma medição por configuração não basta: na CPU foram necessárias 100 rodadas para separar configuração e ordem de execução.
