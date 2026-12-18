"""Inclui o case original e as cinco etapas no caminho de importação."""
import os
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parent
PASTAS = [
    RAIZ / "case",
    RAIZ / "estudo" / "01_revisao",
    RAIZ / "estudo" / "02_preparo",
    RAIZ / "estudo" / "03_treino",
    RAIZ / "estudo" / "04_escala",
    RAIZ / "estudo" / "05_challenger",
]


def ativar():
    for pasta in reversed([*PASTAS, RAIZ]):
        texto = str(pasta)
        if texto not in sys.path:
            sys.path.insert(0, texto)
    return RAIZ


def pythonpath():
    return os.pathsep.join(str(pasta) for pasta in [*PASTAS, RAIZ])
