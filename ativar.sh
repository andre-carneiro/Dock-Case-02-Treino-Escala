#!/bin/sh
# Uso, a partir da raiz: ./ativar.sh -m unittest discover -s tests -v
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
export PYTHONPATH="$ROOT/case:$ROOT/estudo/01_revisao:$ROOT/estudo/02_preparo:$ROOT/estudo/03_treino:$ROOT/estudo/04_escala:$ROOT/estudo/05_challenger:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" "$@"
