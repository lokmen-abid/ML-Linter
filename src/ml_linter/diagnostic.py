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