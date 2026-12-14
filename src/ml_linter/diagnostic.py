from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Optional

NIVEAUX = ("basse", "moyenne", "haute")


@dataclass
class Diagnostic:
    fichier: str
    ligne: int
    colonne: int
    regle: str
    gravite: str
    confiance: str
    message: str
    pourquoi: str
    correction: str
    cellule: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)