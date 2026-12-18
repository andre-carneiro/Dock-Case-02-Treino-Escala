# 04 · Escala, 900 execuções

Fatorial 3×3 de processos e threads no R4, semente 11. A mediana mais rápida é **P4T1**, **2,19×** contra um processo com uma thread. A regressão linear está em [resultados/](resultados/) e é ilustrativa.

- [escala/](escala/): execução e análise.
- [GPU.md](GPU.md): proposta para várias GPUs e vários nós, sem medição.
- [resultados/](resultados/): medições, coeficientes e gráficos.

Comando: `./ativar.sh -m escala.executar --base runs/v1 --saida runs/escala_replica`.
