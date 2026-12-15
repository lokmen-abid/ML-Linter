from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Optional

NIVEAUX = ("basse", "moyenne", "haute")


@dataclass
class Diagnostic:
    file: str
    line: int
    column: int
    rule: str
    severity: str
    confidence: str
    message: str
    why: str
    fix: str
    cell: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)

NIVEAUX_CONFIANCE = ("haute", "moyenne", "basse")


def abaisser(confiance):
    """Baisse la confiance d'un cran : haute -> moyenne -> basse."""
    i = NIVEAUX_CONFIANCE.index(confiance)
    return NIVEAUX_CONFIANCE[min(i + 1, len(NIVEAUX_CONFIANCE) - 1)]