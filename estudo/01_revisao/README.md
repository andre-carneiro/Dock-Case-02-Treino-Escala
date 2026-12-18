# 01 · Revisão do pipeline

Código novo da V1 e a execução única que serviu de referência.

- [revisao/](revisao/): preparo em blocos, partição dos exemplos, leitura e checkpoint.
- [experimentos.py](experimentos.py): gera a base, roda o original e a revisão.
- [publicar.py](publicar.py): consolida as métricas da V1.
- [resultados/](resultados/): `metricas.json` e os PDF e slides da primeira versão.

A bateria pesada continua em `runs/v1`, fora do GitHub. Comando, a partir da raiz: `./ativar.sh estudo/01_revisao/experimentos.py tudo --saida runs/minha_execucao`.
